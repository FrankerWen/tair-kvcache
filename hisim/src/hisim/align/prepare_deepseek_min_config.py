#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


SMALL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "configuration_deepseek.py",
    "modeling_deepseek.py",
    "special_tokens_map.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a shallow DeepSeek config directory for prototype serving.")
    parser.add_argument("--source", default="/workspace/models/DeepSeek-V4-Flash-FP8")
    parser.add_argument("--dest", required=True)
    parser.add_argument("--num-hidden-layers", type=int, default=4)
    parser.add_argument("--max-position-embeddings", type=int, default=4096)
    parser.add_argument("--num-nextn-predict-layers", type=int, default=None)
    parser.add_argument("--symlink-weights", action="store_true")
    return parser.parse_args()


def copy_small_files(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dst / name)


def write_config(src: Path, dst: Path, args: argparse.Namespace) -> dict:
    config_path = src / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    config["num_hidden_layers"] = args.num_hidden_layers
    if "first_k_dense_replace" in config:
        config["first_k_dense_replace"] = min(config["first_k_dense_replace"], args.num_hidden_layers)
    if args.max_position_embeddings:
        config["max_position_embeddings"] = args.max_position_embeddings
        rope = config.get("rope_scaling")
        if isinstance(rope, dict):
            rope["original_max_position_embeddings"] = min(
                int(rope.get("original_max_position_embeddings", args.max_position_embeddings)),
                args.max_position_embeddings,
            )
    if args.num_nextn_predict_layers is not None:
        config["num_nextn_predict_layers"] = args.num_nextn_predict_layers
    with (dst / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    return config


def symlink_weights(src: Path, dst: Path, num_layers: int) -> dict:
    index_path = src / "model.safetensors.index.json"
    if not index_path.exists():
        return {"enabled": True, "status": "missing_index"}
    with index_path.open("r", encoding="utf-8") as f:
        index = json.load(f)

    filtered = {}
    for name, shard in index.get("weight_map", {}).items():
        keep = not name.startswith("model.layers.")
        if not keep:
            parts = name.split(".")
            keep = len(parts) > 2 and parts[2].isdigit() and int(parts[2]) < num_layers
        if keep:
            filtered[name] = shard

    missing = []
    for shard in sorted(set(filtered.values())):
        src_shard = src / shard
        dst_shard = dst / shard
        if src_shard.exists():
            if not dst_shard.exists():
                dst_shard.symlink_to(src_shard)
        else:
            missing.append(shard)

    out_index = {
        "metadata": index.get("metadata", {}),
        "weight_map": filtered,
    }
    with (dst / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
        json.dump(out_index, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    return {
        "enabled": True,
        "status": "ok" if not missing else "missing_shards",
        "kept_tensors": len(filtered),
        "missing_shards": missing[:20],
        "missing_shard_count": len(missing),
    }


def main() -> None:
    args = parse_args()
    src = Path(args.source).resolve()
    dst = Path(args.dest).resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    copy_small_files(src, dst)
    config = write_config(src, dst, args)
    weight_status = symlink_weights(src, dst, args.num_hidden_layers) if args.symlink_weights else {"enabled": False}
    manifest = {
        "source": str(src),
        "dest": str(dst),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "max_position_embeddings": config.get("max_position_embeddings"),
        "num_nextn_predict_layers": config.get("num_nextn_predict_layers"),
        "weight_status": weight_status,
    }
    with (dst / "hisim_sglang_compare_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
