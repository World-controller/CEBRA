"""Convert the two frozen 7d+6 VLDB CAES checkpoints for the public artifact.

The conversion keeps only the active coverage MLP. Uniform facet weights and
trajectory scalars are implemented by the public model. The source checkpoint
orders its first three embedding blocks as query/sub-query/chunk; this converter
permutes those first-layer columns to the paper's query/chunk/sub-query order,
preserving the represented function. Unused mappings/buffers and raw split IDs
are not copied.
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from cebra_data import sha256, write_json
from cebra_neural import NeuralCAES, MODEL_CONFIG, save_checkpoint, load_checkpoint

SOURCES = {
    "2wiki_train_14576": {
        "config_id": "T_2w_mse", "questions": 14576, "train": 13118, "val": 1458,
        "orth_lambda": 0.0, "model": "caes-2wiki-trajectory.pt",
    },
    "hotpotqa_train_4811": {
        "config_id": "T_hp_round_orth002", "questions": 4811, "train": 4329, "val": 482,
        "orth_lambda": 0.002, "model": "caes-hotpotqa-trajectory.pt",
    },
}


def convert(source, output, source_name):
    source, output = Path(source), Path(output)
    meta_path = Path(str(output) + ".meta.json")
    if source_name not in SOURCES:
        raise ValueError("Choose one of the two documented paper training sources.")
    if output.exists() or meta_path.exists():
        raise ValueError("Choose new checkpoint and metadata paths.")
    expected = SOURCES[source_name]
    raw = torch.load(source, map_location="cpu", weights_only=True)
    config = raw.get("config", {})
    checks = {
        "config_id": expected["config_id"], "feature_mode": "q_subq_struct",
        "input_dim": 5382, "embed_dim": 768, "hidden_dim": 384,
        "scalar_names": ["round_norm", "inv_round_rank", "inv_global_pos", "log_words"],
        "seed": 42, "epochs": 20, "loss_kind": "round",
        "train_questions": expected["train"], "val_questions": expected["val"],
    }
    for key, value in checks.items():
        if config.get(key) != value:
            raise ValueError(f"Unexpected checkpoint contract for {key}: {config.get(key)!r}")
    if float(config.get("orth_weight", 0.0)) != expected["orth_lambda"]:
        raise ValueError("Unexpected checkpoint orthogonality weight.")
    if raw.get("epoch") not in range(1, 21):
        raise ValueError("Invalid best-checkpoint epoch.")

    model = NeuralCAES()
    state = raw.get("state_dict", {})
    required = set(model.state_dict())
    if not required <= set(state):
        raise ValueError("Missing coverage MLP tensors.")
    if tuple(state["coverage_mlp.0.weight"].shape) != (384, 5382):
        raise ValueError("Checkpoint does not contain the paper's 5382-input layer.")
    converted = {key: state[key].clone() for key in required}
    first = converted["coverage_mlp.0.weight"]
    old = first.clone()
    first[:, 768:1536] = old[:, 1536:2304]
    first[:, 1536:2304] = old[:, 768:1536]
    model.load_state_dict(converted, strict=True)
    # Sanity-check that the declared block permutation preserves the first-layer
    # affine response on synthetic vectors; this is a conversion check, not training.
    generator = torch.Generator().manual_seed(42)
    q = torch.randn(3, 768, generator=generator)
    chunk = torch.randn(3, 768, generator=generator)
    subquery = torch.randn(3, 768, generator=generator)
    interaction = torch.cat([
        q, subquery, chunk, 768 ** .5 * q * chunk, (q - chunk).abs(),
        768 ** .5 * subquery * chunk, (subquery - chunk).abs(),
        torch.nn.functional.cosine_similarity(q, chunk).unsqueeze(-1),
        torch.nn.functional.cosine_similarity(subquery, chunk).unsqueeze(-1),
        torch.zeros(3, 4),
    ], dim=-1)
    target_interaction = torch.cat([
        q, chunk, subquery, 768 ** .5 * q * chunk, (q - chunk).abs(),
        768 ** .5 * subquery * chunk, (subquery - chunk).abs(),
        torch.nn.functional.cosine_similarity(q, chunk).unsqueeze(-1),
        torch.nn.functional.cosine_similarity(subquery, chunk).unsqueeze(-1),
        torch.zeros(3, 4),
    ], dim=-1)
    source_affine = torch.nn.functional.linear(
        interaction.double(), state["coverage_mlp.0.weight"].double(), state["coverage_mlp.0.bias"].double())
    target_affine = torch.nn.functional.linear(
        target_interaction.double(), converted["coverage_mlp.0.weight"].double(), converted["coverage_mlp.0.bias"].double())
    torch.testing.assert_close(source_affine, target_affine, rtol=1e-12, atol=1e-12)
    training = {
        "source": source_name,
        "source_checkpoint_id": expected["config_id"],
        "source_questions": expected["questions"],
        "train_questions": expected["train"],
        "val_questions": expected["val"],
        "seed": 42,
        "lr": float(config["lr"]),
        "weight_decay": float(config["weight_decay"]),
        "batch_size": int(config["batch_size"]),
        "epochs": 20,
        "oracle_update": "round",
        "orth_lambda": expected["orth_lambda"],
        "encoder_frozen": True,
        "validation_oracle_update": "round",
        "selection_metric": "val_mse",
        "best_epoch": int(raw["epoch"]),
    }
    metrics = {"val_mse": float(raw["validation"]["val_mse"])}
    save_checkpoint(output, model, epoch=raw["epoch"], training=training, metrics=metrics)
    loaded, checkpoint = load_checkpoint(output)
    if not all(torch.equal(loaded.state_dict()[key], converted[key]) for key in required):
        raise RuntimeError("Converted coverage weights changed during save/reload.")
    metadata = {
        "format": "cebra_trajectory_v1",
        "model_sha256": sha256(output),
        "source_checkpoint_sha256": sha256(source),
        "model_config": MODEL_CONFIG,
        "training": training,
        "metrics": metrics,
        "source_feature_order": ["query", "subquery", "chunk"],
        "conversion": "first-layer query/sub-query/chunk columns permuted to paper query/chunk/sub-query order; represented function preserved; inactive mapping and raw split IDs omitted",
    }
    write_json(meta_path, metadata)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-source", choices=sorted(SOURCES), required=True)
    args = parser.parse_args()
    import json
    print(json.dumps(convert(args.source, args.output, args.training_source), indent=2))
