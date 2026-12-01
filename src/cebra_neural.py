"""Trajectory-aware neural submodular CAES used by the paper.

For fixed occurrence representations p in [0,1]^384, F(S) is the uniform
weighted sum of coordinatewise maxima. F is normalized, monotone submodular;
g(c|S) is its ReLU residual marginal. Repeated chunk IDs in later rounds are
explicitly masked because their subqueries can produce different p vectors.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from cebra_data import occurrences, question_text, subquery, TERMINATE_TAG
from cebra_vectors import BGE_PREFIX, EMBED_DIM, HIDDEN_DIM, ENCODER_NAME, ENCODER_REVISION, MAX_LENGTH

SCALAR_NAMES = ["round_norm", "inv_round_rank", "inv_global_pos", "log_words"]
MODEL_CONFIG = {"encoder_name": ENCODER_NAME, "encoder_revision": ENCODER_REVISION,
                "embed_dim": EMBED_DIM, "hidden_dim": HIDDEN_DIM, "input_dim": 7 * EMBED_DIM + 6,
                "query_prefix": BGE_PREFIX, "max_length": MAX_LENGTH,
                "feature_mode": "q_subq_struct", "scalar_names": SCALAR_NAMES,
                "feature_order": ["query", "chunk", "subquery", "sqrt_query_chunk",
                                  "abs_query_chunk", "sqrt_subquery_chunk", "abs_subquery_chunk",
                                  "cosine_query_chunk", "cosine_subquery_chunk", *SCALAR_NAMES],
                "uniform_weights": True}


def geometric_inputs(eq, ec, esub):
    if eq.shape[-1] != EMBED_DIM or ec.shape[-1] != EMBED_DIM or esub.shape != ec.shape:
        raise ValueError("Expected query/chunk/subquery frozen vectors with dimension 768.")
    q = eq.unsqueeze(-2).expand(*ec.shape[:-1], EMBED_DIM)
    scale = math.sqrt(EMBED_DIM)
    # Match the paper's declared block order: query, chunk, sub-query.
    return torch.cat([q, ec, esub, scale * q * ec, (q - ec).abs(),
                      scale * esub * ec, (esub - ec).abs(),
                      F.cosine_similarity(q, ec, dim=-1).unsqueeze(-1),
                      F.cosine_similarity(esub, ec, dim=-1).unsqueeze(-1)], dim=-1)


def structural_features(sample):
    """Online prefix statistics in the exact training-checkpoint feature order."""
    values, first, ranks = [], {}, {}
    for t, _, doc in occurrences(sample):
        if doc.get("label") == TERMINATE_TAG:
            values.append([0., 0., 0., 0.])
            continue
        key = str(doc["id"])
        first.setdefault(key, len(first))
        rank = ranks.get(t, 0)
        ranks[t] = rank + 1
        words = len(f"{doc.get('title', '')} {doc.get('text', '')}".split())
        values.append([min(int(t), 4) / 4., 1. / (1 + rank),
                       1. / (1 + first[key]), math.log1p(words) / 6.])
    return np.asarray(values, dtype=np.float32).reshape(-1, 4)


class NeuralCAES(nn.Module):
    embed_dim, hidden_dim = EMBED_DIM, HIDDEN_DIM
    feature_mode, query_prefix, uniform_weights = "q_subq_struct", BGE_PREFIX, True

    def __init__(self):
        super().__init__()
        self.coverage_mlp = nn.Sequential(nn.Linear(7 * EMBED_DIM + 6, HIDDEN_DIM),
                                          nn.ReLU(), nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.Sigmoid())

    def representations(self, eq, ec, esub, scalars):
        if scalars.shape != (*ec.shape[:-1], 4):
            raise ValueError("Expected four trajectory scalars per occurrence.")
        p = self.coverage_mlp(torch.cat([geometric_inputs(eq, ec, esub), scalars], dim=-1))
        weights = eq.new_full((*eq.shape[:-1], HIDDEN_DIM), 1.0 / HIDDEN_DIM)
        return p, weights

    @staticmethod
    def gains(p, weights, state):
        # Keep multiply-then-sum, not mean(): this is the reference arithmetic.
        return (torch.relu(p - state.unsqueeze(-2)) * weights.unsqueeze(-2)).sum(-1)

    @staticmethod
    def set_coverage(p):
        """F(S), including F(empty)=0, for an occurrence set."""
        if p.shape[-2] == 0:
            return p.new_zeros(p.shape[:-2])
        return (p.amax(-2) * p.new_full((HIDDEN_DIM,), 1.0 / HIDDEN_DIM)).sum(-1)


def save_checkpoint(path, model, *, epoch=0, training=None, metrics=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "cebra_trajectory_v1", "caes_type": "neural_submodular",
                "model_config": dict(MODEL_CONFIG), "epoch": int(epoch),
                "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "training": training or {}, "metrics": metrics or {}}, path)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("format") != "cebra_trajectory_v1"
            or checkpoint.get("caes_type") != "neural_submodular"
            or checkpoint.get("model_config") != MODEL_CONFIG):
        raise ValueError("Expected a trajectory-aware 5382-input BGE-base/uniform-384 checkpoint.")
    model = NeuralCAES()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Nonfinite model weights.")
    return model.to(device).eval(), checkpoint


@dataclass(frozen=True)
class InstanceState:
    m: torch.Tensor
    ids: frozenset


class NeuralCAESRuntime:
    caes_type = "neural_submodular"

    def __init__(self, model, store, encoder, cache_size=2048):
        if cache_size < 0:
            raise ValueError("cache_size must be nonnegative.")
        self.model, self.store, self.encoder = model.eval(), store, encoder
        self.cache_size, self.cache = cache_size, OrderedDict()
        self.device = next(model.parameters()).device

    def prepare_question(self, sample):
        entries = occurrences(sample)
        query = question_text(sample)
        scalars = structural_features(sample)
        source = tuple((key, offset, str(doc["id"]), subquery(sample, key), tuple(scalars[i]))
                       for i, (key, offset, doc) in enumerate(entries))
        key = (query, source)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        eq = self.encoder.encode([BGE_PREFIX + query])[0]
        texts = list(dict.fromkeys(subquery(sample, t) for t, _, _ in entries if subquery(sample, t) != query))
        sub_vectors = {query: eq, **dict(zip(texts, self.encoder.encode([BGE_PREFIX + t for t in texts])))}
        esub = np.asarray([sub_vectors[subquery(sample, t)] for t, _, _ in entries], np.float32).reshape(-1, EMBED_DIM)
        ec = self.store.lookup([str(doc["id"]) for _, _, doc in entries])
        tensors = [torch.from_numpy(np.asarray(value, np.float32)).to(self.device)
                   for value in (eq, ec, esub, scalars)]
        with torch.no_grad():
            p, weights = self.model.representations(*tensors)
        value = (weights, {(t, j): p[i] for i, (t, j, _) in enumerate(entries)},
                 {(t, j): str(doc["id"]) for t, j, doc in entries})
        if self.cache_size:
            self.cache[key] = value
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return value

    def instance_keys(self, prepared, round_key):
        return [key for key in prepared[1] if key[0] == str(round_key)]

    def initial_state(self):
        return InstanceState(torch.zeros(HIDDEN_DIM, device=self.device), frozenset())

    def round_scores(self, prepared, keys, state):
        if not keys:
            return []
        weights, mapping, ids = prepared
        with torch.no_grad():
            p = torch.stack([mapping[key] for key in keys])
            residual = torch.relu(p - state.m)
            mask = torch.tensor([ids[key] in state.ids for key in keys], device=self.device)
            residual[mask] = 0.0
            # The locked experiment replays use mean in the uniform inference path.
            values = residual.mean(-1)
        if not torch.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Invalid CAES marginal gain.")
        return values.cpu().tolist()

    def update_state(self, prepared, state, keys):
        m = state.m
        if keys:
            with torch.no_grad():
                m = torch.maximum(m, torch.stack([prepared[1][key] for key in keys]).amax(0))
        return InstanceState(m, state.ids | frozenset(prepared[2][key] for key in keys))
