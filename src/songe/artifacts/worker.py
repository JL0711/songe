"""Guarded PEFT merge worker; does not import any MLX modules."""

import argparse
import json
from pathlib import Path

# bf16 bytes held before they are written out.
SHARD_BYTES = 1 << 30
# adapter_config.json settings whose merge is not W + scaling * B @ A.
UNPLAIN = (
    "use_dora",
    "fan_in_fan_out",
    "modules_to_save",
    "rank_pattern",
    "alpha_pattern",
    "lora_bias",
    "layer_replication",
    "trainable_token_indices",
    "target_parameters",
)


def weight_files(base):
    """The files from_pretrained reads a local base's weights from:
    model.safetensors, else the ones model.safetensors.index.json names, in
    the order transformers looks for them. Other safetensors beside them are
    not the model's: Mistral's repos, for one, ship consolidated.safetensors,
    the same weights under Mistral's own names. Empty when neither is there."""
    single = base / "model.safetensors"
    if single.is_file():
        return [single]
    index = base / "model.safetensors.index.json"
    if not index.is_file():
        return []
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    return [base / name for name in sorted(set(weight_map.values()))]


def merge_by_tensor(base, adapter, destination, shard_bytes=SHARD_BYTES):
    """Merge a plain LoRA into a bf16 base one weight at a time.

    The arithmetic of peft's merge_and_unload(safe_merge=True) for these
    layers: the float32 B @ A times the scaling, cast to bf16 and added. It
    needs one shard and one weight, not the whole base in memory (a 4B's
    export was most of a measured 13.6 GB, live). Returns False, having
    written nothing, for anything else: another LoRA variant, a base with
    neither model.safetensors nor its index, a base not stored in bf16, or
    an adapter weight the base does not have."""
    import math

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, GenerationConfig

    base, adapter, destination = Path(base), Path(adapter), Path(destination)
    settings = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if settings.get("peft_type") != "LORA" or any(settings.get(k) for k in UNPLAIN):
        return False
    if settings.get("bias", "none") != "none":
        return False
    rank = settings["r"]
    scaling = settings["lora_alpha"] / (
        math.sqrt(rank) if settings.get("use_rslora") else rank
    )
    factors = {}
    for key, value in load_file(str(adapter / "adapter_model.safetensors")).items():
        prefix, _, rest = key.partition("base_model.model.")
        module, _, part = rest.rpartition(".lora_")
        if prefix or part not in {"A.weight", "B.weight"} or value.ndim != 2:
            return False
        factors.setdefault(module + ".weight", {})[part[0]] = value
    files = weight_files(base)
    if not files:
        return False
    shapes = {}
    for file in files:
        with safe_open(str(file), "pt") as handle:
            for name in handle.keys():
                part = handle.get_slice(name)
                if part.get_dtype() != "BF16":
                    return False
                shapes[name] = tuple(part.get_shape())
    for name, pair in factors.items():
        if pair.keys() != {"A", "B"} or shapes.get(name) != (
            pair["B"].shape[0],
            pair["A"].shape[1],
        ):
            return False

    written, shard, held = [], {}, 0

    def write():
        nonlocal shard, held
        file = destination / f"model-{len(written) + 1:05d}.safetensors"
        save_file(shard, str(file), metadata={"format": "pt"})
        written.append((file, list(shard)))
        shard, held = {}, 0

    destination.mkdir(parents=True, exist_ok=True)
    total = parameters = 0
    for file in files:
        with safe_open(str(file), "pt") as handle:
            for name in handle.keys():
                weight = handle.get_tensor(name)
                pair = factors.get(name)
                if pair is not None:
                    delta = (pair["B"].float() @ pair["A"].float()) * scaling
                    weight = weight.clone()
                    weight += delta.to(weight.dtype)
                    del delta
                    if not torch.isfinite(weight).all():
                        raise ValueError(
                            f"NaNs detected in the merged weights: {name}; "
                            "the adapter seems to be broken"
                        )
                if shard and held + weight.nbytes > shard_bytes:
                    write()
                shard[name] = weight
                held += weight.nbytes
                total += weight.nbytes
                parameters += weight.numel()
    if shard:
        write()
    if len(written) == 1:
        written[0][0].rename(destination / "model.safetensors")
    else:
        weight_map = {}
        for number, (file, contents) in enumerate(written, 1):
            final = f"model-{number:05d}-of-{len(written):05d}.safetensors"
            file.rename(destination / final)
            weight_map |= dict.fromkeys(contents, final)
        index = {
            "metadata": {"total_parameters": parameters, "total_size": total},
            "weight_map": dict(sorted(weight_map.items())),
        }
        (destination / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    config = AutoConfig.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    config.dtype = "bfloat16"
    config.save_pretrained(destination)
    try:
        generation = GenerationConfig.from_pretrained(base, local_files_only=True)
    except OSError:
        generation = GenerationConfig.from_model_config(config)
    generation.save_pretrained(destination)
    return True


def merge(base, adapter, destination):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not merge_by_tensor(base, adapter, destination):
        model = AutoModelForCausalLM.from_pretrained(
            base,
            dtype=torch.bfloat16,
            device_map={"": "cpu"},
            local_files_only=True,
            trust_remote_code=False,
        )
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        merged = model.merge_and_unload(safe_merge=True)
        merged.save_pretrained(destination, safe_serialization=True)
    AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    ).save_pretrained(destination)


def mlx_peft(base, adapter, destination):
    """Translate standard MLX LoRA factors to PEFT without changing their delta."""
    import json

    import mlx.core as mx

    metadata = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    weights = mx.load(str(adapter / "adapters.safetensors"))
    result, targets = {}, set()
    parameters = metadata["lora_parameters"]
    for name, value in weights.items():
        if not name.endswith((".lora_a", ".lora_b")) or value.ndim != 2:
            raise ValueError(
                "This MLX adapter cannot be represented by the upstream's PEFT LoRA format"
            )
        prefix, factor = name.rsplit(".", 1)
        result[
            f"base_model.model.{prefix}.{factor.replace('_a', '_A').replace('_b', '_B')}.weight"
        ] = value.T
        targets.add(prefix.rsplit(".", 1)[-1])
    destination.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(destination / "adapter_model.safetensors"),
        result,
        metadata={"format": "pt"},
    )
    (destination / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "inference_mode": True,
                "base_model_name_or_path": str(base),
                "r": parameters["rank"],
                "lora_alpha": parameters["rank"] * parameters["scale"],
                "lora_dropout": 0.0,
                "bias": "none",
                "target_modules": sorted(targets),
            }
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlx-peft", action="store_true")
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    (mlx_peft if args.mlx_peft else merge)(args.base, args.adapter, args.destination)


if __name__ == "__main__":
    from songe.telemetry import diagnostic_main

    diagnostic_main(main, stoppable=True)
