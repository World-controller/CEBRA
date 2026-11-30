"""Pinned, frozen BGE-base CLS/L2 encoding and read-only vector lookup.

No lexical, label, information, or rank features are extracted here. Chunk
vectors are FP16 on disk, FP32 after lookup. Queries are encoded in FP32.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from cebra_data import read_json, sha256, write_json

ENCODER_NAME = "BAAI/bge-base-en-v1.5"
ENCODER_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_DIM = 768
HIDDEN_DIM = 384
MAX_LENGTH = 512
CHUNK_ENCODING = {"pooling": "CLS", "normalize": "L2",
                  "chunk_format": "title + newline + text; empty title uses text",
                  "query_prefix": "", "dimension": EMBED_DIM}
QUERY_ENCODING = {"encoder_name": ENCODER_NAME, "encoder_revision": ENCODER_REVISION,
                  "dimension": EMBED_DIM, "pooling": "CLS", "normalize": "L2",
                  "max_length": MAX_LENGTH, "query_prefix": BGE_PREFIX, "dtype": "float32"}


def chunk_input(row):
    title, text = str(row.get("title", "")), str(row.get("text", ""))
    return title + "\n" + text if title else text


def _validate_files(directory, metadata):
    for name, digest in metadata.get("files_sha256", {}).items():
        if Path(name).name != name or sha256(directory / name) != digest:
            raise ValueError("Vector cache file mismatch: " + name)


def _check_index(index, vectors, dtype):
    if (not isinstance(index, dict) or set(index.values()) != set(range(len(index)))
            or vectors.shape != (len(index), EMBED_DIM) or vectors.dtype != dtype):
        raise ValueError("Vector index/shape/dtype mismatch.")


class EmbeddingStore:
    """Load the existing BGE-base store format without rewriting any file."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = m = read_json(self.directory / "metadata.json")
        if (m.get("format_version") != 2 or m.get("encoder_name") != ENCODER_NAME
                or m.get("encoder_revision") != ENCODER_REVISION or m.get("embed_dim") != EMBED_DIM
                or m.get("encoding") != CHUNK_ENCODING or m.get("max_length") != MAX_LENGTH
                or m.get("query_prefix") != "" or m.get("feature_mode") != "chunk_lookup"):
            raise ValueError("Expected the pinned BGE-base FP16 chunk-store contract.")
        _validate_files(self.directory, m)
        self.index = read_json(self.directory / "ids.json")
        self.vectors = np.load(self.directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
        _check_index(self.index, self.vectors, np.float16)
        if m.get("rows") != len(self.index):
            raise ValueError("Vector row count mismatch.")

    def lookup(self, ids):
        missing = [str(key) for key in ids if str(key) not in self.index]
        if missing:
            raise ValueError(f"Missing chunk vectors ({len(missing)}); first ID: {missing[0]}")
        result = np.asarray(self.vectors[[self.index[str(key)] for key in ids]], dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite chunk vector.")
        return result


class QueryCache:
    """FP32 query/subquery lookup with exact encoder/prefix isolation.

Also accepts the original Phase P v2 READY.json + text_index.json format, so
existing frozen caches can be reused without regenerating vectors.
"""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = m = read_json(self.directory / "READY.json")
        if (m.get("format") not in {"cebra_query_cache_v1", "caes_phase_p_query_cache_v2"}
                or m.get("query_encoding") != QUERY_ENCODING
                or m.get("query_prefix") != BGE_PREFIX
                or m.get("encoder_name") != ENCODER_NAME or m.get("encoder_revision") != ENCODER_REVISION
                or m.get("embed_dim") != EMBED_DIM or m.get("max_length") != MAX_LENGTH):
            raise ValueError("Query cache encoder/revision/prefix mismatch.")
        _validate_files(self.directory, m)
        self.index = read_json(self.directory / "text_index.json")
        self.vectors = np.load(self.directory / "query_subquery_vectors.npy", mmap_mode="r", allow_pickle=False)
        _check_index(self.index, self.vectors, np.float32)

    def encode(self, texts, **kwargs):
        if any(not text.startswith(BGE_PREFIX) for text in texts):
            raise ValueError("Expected the exact BGE_PREFIX on every query.")
        raw = [text[len(BGE_PREFIX):] for text in texts]
        if any(text not in self.index for text in raw):
            raise ValueError("Query/subquery missing from the supplied cache; no silent re-encoding.")
        result = np.asarray(self.vectors[[self.index[text] for text in raw]], dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite query vector.")
        return result


class FrozenBGEEncoder:
    def __init__(self, device="cpu", local_files_only=False):
        from transformers import AutoModel, AutoTokenizer
        options = {"local_files_only": local_files_only, "revision": ENCODER_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME, **options)
        self.model = AutoModel.from_pretrained(ENCODER_NAME, **options).to(device).eval()
        if self.model.config.hidden_size != EMBED_DIM:
            raise ValueError("Encoder must be BGE-base with dimension 768.")
        self.model.requires_grad_(False)
        self.device = device

    def encode(self, texts, batch_size=128):
        import torch
        import torch.nn.functional as F
        if batch_size < 1:
            raise ValueError("Encoding batch size must be positive.")
        results = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                inputs = self.tokenizer(texts[start:start + batch_size], padding=True,
                                        truncation=True, max_length=MAX_LENGTH,
                                        return_tensors="pt").to(self.device)
                values = self.model(**inputs).last_hidden_state[:, 0].float()
                results.append(F.normalize(values, p=2, dim=-1).cpu().numpy())
        return np.concatenate(results) if results else np.empty((0, EMBED_DIM), np.float32)


def save_chunk_store(directory, ids, vectors, *, dataset="custom", synthetic=False):
    """Explicit preparation utility; never invoked by inference or training."""
    directory = Path(directory)
    ids = [str(key) for key in ids]
    if len(ids) != len(set(ids)) or np.asarray(vectors).shape != (len(ids), EMBED_DIM):
        raise ValueError("Unique chunk IDs and aligned 768-dimensional vectors required.")
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite vectors.")
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "ids.json", {key: i for i, key in enumerate(ids)})
    np.save(directory / "vectors.npy", np.asarray(vectors, dtype=np.float16), allow_pickle=False)
    write_json(directory / "metadata.json", {
        "format_version": 2, "dataset": dataset, "rows": len(ids), "synthetic_vectors": bool(synthetic),
        "encoder_name": ENCODER_NAME, "encoder_revision": ENCODER_REVISION,
        "embed_dim": EMBED_DIM, "hidden_dim": HIDDEN_DIM, "max_length": MAX_LENGTH,
        "encoding": CHUNK_ENCODING, "query_prefix": "", "feature_mode": "chunk_lookup",
        "files_sha256": {name: sha256(directory / name) for name in ("ids.json", "vectors.npy")}})


def save_query_cache(directory, texts, vectors, *, synthetic=False):
    directory = Path(directory)
    texts = list(texts)
    if len(texts) != len(set(texts)) or np.asarray(vectors).shape != (len(texts), EMBED_DIM):
        raise ValueError("Unique raw query strings and aligned 768-dimensional vectors required.")
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite vectors.")
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "text_index.json", {text: i for i, text in enumerate(texts)})
    np.save(directory / "query_subquery_vectors.npy", np.asarray(vectors, dtype=np.float32), allow_pickle=False)
    write_json(directory / "READY.json", {
        "format": "cebra_query_cache_v1", "query_prefix": BGE_PREFIX, "synthetic_vectors": bool(synthetic),
        "encoder_name": ENCODER_NAME, "encoder_revision": ENCODER_REVISION,
        "embed_dim": EMBED_DIM, "max_length": MAX_LENGTH, "query_encoding": QUERY_ENCODING,
        "files_sha256": {name: sha256(directory / name) for name in ("text_index.json", "query_subquery_vectors.npy")}})
