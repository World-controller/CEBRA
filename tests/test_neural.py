from copy import deepcopy
from itertools import combinations
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cebra_neural import NeuralCAES, NeuralCAESRuntime, MODEL_CONFIG, geometric_inputs, save_checkpoint, load_checkpoint
from cebra_vectors import BGE_PREFIX, EMBED_DIM, HIDDEN_DIM


def vectors(seed=1, n=7):
    rng = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(EMBED_DIM, generator=rng), dim=-1)
    c = F.normalize(torch.randn(n, EMBED_DIM, generator=rng), dim=-1)
    sub = F.normalize(torch.randn(n, EMBED_DIM, generator=rng), dim=-1)
    return q, c, sub, torch.zeros((n, 4), dtype=torch.float32)


def test_exact_geometry_and_parameter_count():
    q, c, sub, scalars = vectors()
    x = geometric_inputs(q, c, sub)
    expanded = q.expand_as(c)
    expected = torch.cat([expanded, c, sub, math.sqrt(768) * expanded * c,
                          (expanded-c).abs(), math.sqrt(768)*sub*c, (sub-c).abs(),
                          F.cosine_similarity(expanded,c).unsqueeze(-1),
                          F.cosine_similarity(sub,c).unsqueeze(-1)], -1)
    assert x.shape == (7, 5378) and torch.equal(x, expected)
    model = NeuralCAES()
    assert MODEL_CONFIG['input_dim'] == 5382
    assert model.coverage_mlp[0].in_features == 5382
    assert sum(p.numel() for p in model.parameters()) == 2_214_912
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2_214_912
    assert not any("question_weights" in name for name, _ in model.named_parameters())
    p, w = model.representations(q,c,sub,scalars)
    assert torch.equal(w, torch.full((384,),1/384))
    assert ((p >= 0) & (p <= 1)).all()


@pytest.mark.parametrize("seed", range(5))
def test_proposition_one_monotonicity_submodularity_and_readdition(seed):
    torch.manual_seed(seed)
    model = NeuralCAES()
    with torch.no_grad():
        p, w = model.representations(*vectors(seed))
    zero = torch.zeros(HIDDEN_DIM)
    assert model.set_coverage(p[:0]) == 0
    for size in range(4):
        for subset in combinations(range(6), size):
            a = list(subset)
            b = sorted(set(a) | {4,5})
            ma = p[a].amax(0) if a else zero
            mb = p[b].amax(0)
            ga, gb = model.gains(p[6:7],w,ma), model.gains(p[6:7],w,mb)
            assert ga.item() >= gb.item() - 1e-6
            assert 0 <= gb.item() <= ga.item() <= 1
            assert model.set_coverage(p[a]) <= model.set_coverage(p[b]) + 1e-6
            assert torch.allclose(ga,model.set_coverage(p[a+[6]])-model.set_coverage(p[a]),atol=1e-6)
            assert model.gains(p[6:7],w,torch.maximum(ma,p[6])).item() <= 1e-6


def test_checkpoint_roundtrip_bitwise(tmp_path):
    torch.manual_seed(42)
    model = NeuralCAES().eval()
    inputs = vectors()
    before = model.representations(*inputs)
    path = tmp_path / "model.pt"
    save_checkpoint(path,model,epoch=2,training={"oracle_update":"round","orth_lambda":0.})
    loaded, checkpoint = load_checkpoint(path)
    assert checkpoint["model_config"] == MODEL_CONFIG
    after = loaded.representations(*inputs)
    assert all(torch.equal(a,b) for a,b in zip(before,after))
    assert torch.equal(model.gains(*before, before[0][:2].amax(0)), loaded.gains(*after,after[0][:2].amax(0)))


def test_wrong_model_contract_rejected(tmp_path):
    path = tmp_path / "bad.pt"
    save_checkpoint(path,NeuralCAES())
    value = torch.load(path,weights_only=True)
    value['model_config']['uniform_weights'] = False
    torch.save(value,path)
    with pytest.raises(ValueError,match="trajectory-aware"):
        load_checkpoint(path)


class Store:
    def lookup(self, ids):
        values = vectors(n=3)[1].numpy()
        return values[[{"a":0,"b":1,"c":2}[key] for key in ids]]


class Encoder:
    def __init__(self):
        self.calls = []
    def encode(self, texts):
        self.calls.extend(texts)
        assert all(t.startswith(BGE_PREFIX) for t in texts)
        return np.stack([vectors(seed=len(t))[0].numpy() for t in texts]) if texts else np.empty((0,768),np.float32)


def sample():
    return {"id":"sample", "query":"question", "oracle":["a"],
            "0":{"docs":[{"id":"a","label":"<FINISH>","info":"metadata"},{"id":"b"}]},
            "1":{"query":"", "docs":[{"id":"a"},{"id":"c"}]}}


def test_exact_online_trajectory_scalars():
    from cebra_neural import structural_features, SCALAR_NAMES
    row={"query":"q", "0":{"docs":[
        {"id":"a","title":"A","text":"one two"},
        {"id":"b","text":"three"},
        {"id":"a","text":"four five six"},
        {"id":"stop","label":"<TERMINATE>","text":"ignored words"}]},
        "1":{"docs":[{"id":"c","text":"seven eight"}]}}
    values=structural_features(row)
    assert SCALAR_NAMES==['round_norm','inv_round_rank','inv_global_pos','log_words']
    assert np.allclose(values,[[0.,1.,1.,math.log1p(3)/6],
                               [0.,.5,.5,math.log1p(1)/6],
                               [0.,1/3,1.,math.log1p(3)/6],
                               [0.,0.,0.,0.],
                               [.25,1.,1/3,math.log1p(2)/6]])


def test_instance_mask_persists_with_changed_subquery_and_state():
    runtime = NeuralCAESRuntime(NeuralCAES(),Store(),Encoder())
    prepared = runtime.prepare_question(sample())
    state = runtime.update_state(prepared,runtime.initial_state(),[("0",0)])
    # Even an artificially higher later representation is zero for the same ID.
    prepared[1][("1",0)] = torch.ones(384)
    assert runtime.round_scores(prepared,[("1",0)],state) == [0.]
    assert state.ids == frozenset({"a"})
    assert (state.m >= 0).all()


def test_no_oracle_or_upstream_metadata_inputs_and_query_prefix():
    encoder = Encoder()
    runtime = NeuralCAESRuntime(NeuralCAES(),Store(),encoder,cache_size=0)
    row = sample()
    a = runtime.prepare_question(row)
    row['oracle']=['wrong']
    for t in ['0','1']:
        for doc in row[t]['docs']:
            doc.update(label="<CONTINUE>",info="unrelated",rank=999)
    b = runtime.prepare_question(row)
    assert torch.equal(a[0],b[0])
    assert all(torch.equal(a[1][key],b[1][key]) for key in a[1])
    assert BGE_PREFIX + "question" in encoder.calls
    assert BGE_PREFIX in encoder.calls  # explicit empty subquery preserved


def test_runtime_cache_reuses_p_not_state():
    encoder = Encoder()
    runtime = NeuralCAESRuntime(NeuralCAES(),Store(),encoder)
    prepared = runtime.prepare_question(sample())
    calls = list(encoder.calls)
    assert runtime.prepare_question(deepcopy(sample())) is prepared
    assert calls == encoder.calls
    state = runtime.initial_state()
    altered = runtime.update_state(prepared,state,[("0",0)])
    assert not state.ids and altered.ids
    assert runtime.initial_state().ids == frozenset()


def test_empty_candidates_supported():
    runtime = NeuralCAESRuntime(NeuralCAES(),Store(),Encoder())
    prepared = runtime.prepare_question({"query":"empty","0":{"docs":[]}})
    assert runtime.round_scores(prepared,[],runtime.initial_state()) == []
    assert runtime.instance_keys(prepared,"0") == []
