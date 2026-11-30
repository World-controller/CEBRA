import json
import sys
import types

import numpy as np
import pytest
import torch

from cebra_vectors import (EmbeddingStore, QueryCache, FrozenBGEEncoder, BGE_PREFIX,
                           ENCODER_NAME, ENCODER_REVISION, save_chunk_store, save_query_cache,
                           chunk_input)


def matrix(n=3):
    return np.random.default_rng(2).normal(size=(n,768)).astype(np.float32)


def test_fp16_readonly_store_and_opaque_compound_id(tmp_path):
    x=matrix()
    save_chunk_store(tmp_path/'chunks',['a','a//b','c'],x,synthetic=True)
    store=EmbeddingStore(tmp_path/'chunks')
    assert not store.vectors.flags.writeable and store.vectors.dtype==np.float16
    assert np.array_equal(store.lookup(['a//b','a']),x[[1,0]].astype(np.float16).astype(np.float32))
    assert store.lookup([]).shape==(0,768)
    with pytest.raises(ValueError,match='Missing chunk vectors'):store.lookup(['b'])
    with pytest.raises(FileExistsError):save_chunk_store(tmp_path/'chunks',['x'],x[:1])


def test_query_cache_prefix_and_empty_query(tmp_path):
    x=matrix(2)
    save_query_cache(tmp_path/'queries',['question',''],x,synthetic=True)
    cache=QueryCache(tmp_path/'queries')
    assert np.array_equal(cache.encode([BGE_PREFIX,BGE_PREFIX+'question']),x[[1,0]])
    with pytest.raises(ValueError,match='exact BGE_PREFIX'):cache.encode(['question'])
    with pytest.raises(ValueError,match='missing'):cache.encode([BGE_PREFIX+'unknown'])
    assert cache.encode([]).shape==(0,768)


@pytest.mark.parametrize('field,value',[('encoder_name','other'),('embed_dim',384),('encoder_revision','0'*40),('query_prefix','bad')])
def test_wrong_vector_contract_rejected(tmp_path,field,value):
    path=tmp_path/'chunks'; save_chunk_store(path,['a'],matrix(1))
    m=json.loads((path/'metadata.json').read_text()); m[field]=value
    (path/'metadata.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='contract'):EmbeddingStore(path)


def test_query_corruption_and_revision_isolation(tmp_path):
    path=tmp_path/'queries'; save_query_cache(path,['q'],matrix(1))
    original=(path/'READY.json').read_text()
    m=json.loads(original); m['query_encoding']['encoder_revision']='0'*40
    (path/'READY.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='mismatch'):QueryCache(path)
    (path/'READY.json').write_text(original)
    (path/'text_index.json').write_text('{"other":0}')
    with pytest.raises(ValueError,match='file mismatch'):QueryCache(path)


def test_chunk_format_no_query_prefix():
    assert chunk_input({'title':'title','text':'body'})=='title\nbody'
    assert chunk_input({'title':'','text':'body'})=='body'


def test_frozen_encoder_cls_l2_eval_prefix_revision_no_network(monkeypatch):
    calls=[]
    class Batch(dict):
        def to(self,device):return self
    class Tokenizer:
        @classmethod
        def from_pretrained(cls,source,**kwargs):
            calls.append(('tokenizer',source,kwargs));return cls()
        def __call__(self,texts,**kwargs):
            calls.append(('texts',texts,kwargs));return Batch(size=len(texts))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.ones(768));self.config=types.SimpleNamespace(hidden_size=768)
        @classmethod
        def from_pretrained(cls,source,**kwargs):
            calls.append(('model',source,kwargs));return cls()
        def forward(self,size):
            assert not self.training and not torch.is_grad_enabled()
            return types.SimpleNamespace(last_hidden_state=self.weight.expand(size,2,768))
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(AutoModel=Model,AutoTokenizer=Tokenizer))
    encoder=FrozenBGEEncoder(local_files_only=True)
    encoder.model.train()
    v=encoder.encode([BGE_PREFIX+'question'])
    assert v.dtype==np.float32 and v.shape==(1,768)
    assert np.allclose(np.linalg.norm(v,axis=1),1.)
    assert all(not p.requires_grad for p in encoder.model.parameters())
    assert calls[0][1]==ENCODER_NAME and calls[0][2]['revision']==ENCODER_REVISION
    assert calls[2][2]['max_length']==512 and calls[2][2]['truncation']
