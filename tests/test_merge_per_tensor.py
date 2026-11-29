import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
safetensors = pytest.importorskip("safetensors")

from songe.artifacts import worker  # noqa: E402
from tests.crossplatform_helpers import tiny_model  # noqa: E402


def bf16_base(path, family, **save):
    """What a Deep Dream trains on: a bf16 checkpoint (converted from GGUF)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = tiny_model(path.with_name(path.name + "-f32"), family)
    AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16).save_pretrained(
        path, **save
    )
    AutoTokenizer.from_pretrained(source).save_pretrained(path)
    return path


def trained_adapter(base, path, **settings):
    """A LoRA like the torch backend's (all linear layers), its B nonzero."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
            **settings,
        ),
    )
    generator = torch.Generator().manual_seed(7613)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) / 3)
    model.save_pretrained(path)
    return path


def peft_merge(base, adapter, destination):
    """The merge this replaces, as the worker did it."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": "cpu"}, local_files_only=True
    )
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.merge_and_unload(safe_merge=True).save_pretrained(destination)


def weights(directory):
    found = {}
    for file in sorted(directory.glob("*.safetensors")):
        with safetensors.safe_open(str(file), "pt") as handle:
            found |= {name: handle.get_tensor(name) for name in handle.keys()}
    return found


def saved(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize("shard_bytes", [worker.SHARD_BYTES, 4096])
def test_a_lora_merged_one_weight_at_a_time_matches_peft(tmp_path, family, shard_bytes):
    base = bf16_base(tmp_path / "base", family)
    adapter = trained_adapter(base, tmp_path / "adapter")
    expected, actual = tmp_path / "peft", tmp_path / "per-weight"
    peft_merge(base, adapter, expected)

    assert worker.merge_by_tensor(base, adapter, actual, shard_bytes=shard_bytes)

    reference, merged = weights(expected), weights(actual)
    assert merged.keys() == reference.keys()
    original = weights(base)
    assert any(not torch.equal(merged[n], original[n]) for n in merged)
    for name, tensor in reference.items():
        assert merged[name].dtype == torch.bfloat16
        assert torch.equal(merged[name], tensor), name
    for name in ("config.json", "generation_config.json"):
        assert saved(actual, name) == saved(expected, name)
    files = sorted(p.name for p in actual.glob("*.safetensors"))
    if shard_bytes == worker.SHARD_BYTES:
        assert files == ["model.safetensors"]
    else:
        assert len(files) > 1
        index = saved(actual, "model.safetensors.index.json")
        assert sorted(set(index["weight_map"].values())) == files


def test_the_worker_merges_and_keeps_the_tokenizer(tmp_path):
    base = bf16_base(tmp_path / "base", "llama")
    adapter = trained_adapter(base, tmp_path / "adapter")
    expected, actual = tmp_path / "peft", tmp_path / "per-weight"
    peft_merge(base, adapter, expected)
    actual.mkdir()

    worker.merge(base, adapter, actual)

    assert {n: t.dtype for n, t in weights(actual).items()} == {
        n: t.dtype for n, t in weights(expected).items()
    }
    assert (actual / "tokenizer.json").is_file()


def test_another_lora_variant_keeps_peft_merge(tmp_path):
    base = bf16_base(tmp_path / "base", "llama")
    adapter = trained_adapter(base, tmp_path / "adapter", use_dora=True)

    assert not worker.merge_by_tensor(base, adapter, tmp_path / "per-weight")
    assert not (tmp_path / "per-weight").exists()


@pytest.mark.parametrize("layout", ["model.safetensors", "index", "both"])
def test_only_the_files_from_pretrained_reads_are_merged(tmp_path, layout):
    """Mistral's repos ship consolidated.safetensors, the same weights under
    Mistral's names, beside the model's own files; the peft merge leaves it out."""
    from safetensors.torch import save_file

    sharded = {} if layout == "model.safetensors" else {"max_shard_size": 4096}
    base = bf16_base(tmp_path / "base", "llama", **sharded)
    assert (base / "model.safetensors.index.json").is_file() == bool(sharded)
    own = weights(base)
    save_file(
        {"consolidated." + name: tensor for name, tensor in own.items()},
        str(base / "consolidated.safetensors"),
        metadata={"format": "pt"},
    )
    if layout == "both":
        # Beside the shards and their index, with other values: from_pretrained
        # reads model.safetensors first.
        save_file(
            {name: tensor + 1 for name, tensor in own.items()},
            str(base / "model.safetensors"),
            metadata={"format": "pt"},
        )
    adapter = trained_adapter(base, tmp_path / "adapter")
    expected, actual = tmp_path / "peft", tmp_path / "per-weight"
    peft_merge(base, adapter, expected)

    assert worker.merge_by_tensor(base, adapter, actual)

    reference, merged = weights(expected), weights(actual)
    assert merged.keys() == reference.keys()
    for name, tensor in reference.items():
        assert torch.equal(merged[name], tensor), name


def test_a_base_without_model_safetensors_or_an_index_keeps_peft_merge(tmp_path):
    base = bf16_base(tmp_path / "base", "llama")
    adapter = trained_adapter(base, tmp_path / "adapter")
    (base / "model.safetensors").rename(base / "consolidated.safetensors")

    assert not worker.merge_by_tensor(base, adapter, tmp_path / "per-weight")
    assert not (tmp_path / "per-weight").exists()
