import json
import sys
from types import SimpleNamespace

import pytest

mlx_utils = pytest.importorskip("mlx_lm.utils")
pytest.importorskip("torch")

import mlx.core as mx  # noqa: E402

from songe.sleep import fuse_worker  # noqa: E402
from tests.crossplatform_helpers import tiny_model  # noqa: E402


def mlx_base(tmp_path):
    """What a Mac Deep Dream trains on: the bf16 MLX conversion of the base."""
    from mlx_lm.convert import convert

    convert(
        hf_path=str(tiny_model(tmp_path / "hf")),
        mlx_path=str(tmp_path / "mlx"),
        dtype="bfloat16",
    )
    return tmp_path / "mlx"


def mlx_adapter(base, path):
    """A LoRA like the MLX backend's (every layer), its factors nonzero."""
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model, _ = mlx_utils.load(str(base))
    model.freeze()
    parameters = {"rank": 2, "scale": 2.0, "dropout": 0.0}
    linear_to_lora_layers(model, len(model.layers), parameters)
    mx.random.seed(7613)
    factors = {
        name: (mx.random.normal(value.shape) / 3).astype(value.dtype)
        for name, value in tree_flatten(model.trainable_parameters())
    }
    path.mkdir()
    mx.save_safetensors(str(path / "adapters.safetensors"), factors)
    (path / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "num_layers": len(model.layers),
                "lora_parameters": parameters,
            }
        ),
        encoding="utf-8",
    )
    return path


def weights(directory):
    found = {}
    for file in sorted(directory.glob("*.safetensors")):
        found |= mx.load(str(file))
    return found


def test_a_gguf_exports_dense_merge_matches_mlx_lm_fuse(tmp_path, monkeypatch):
    base = mlx_base(tmp_path)
    adapter = mlx_adapter(base, tmp_path / "adapter")
    official, lean = tmp_path / "official", tmp_path / "lean"
    from mlx_lm.fuse import main as official_fuse

    monkeypatch.setattr(
        sys,
        "argv",
        ["fuse", "--model", str(base), "--adapter-path", str(adapter)]
        + ["--save-path", str(official), "--dequantize"],
    )
    official_fuse()
    shards = mlx_utils.make_shards

    fuse_worker.dense_fuse(str(base), str(adapter), str(lean))

    assert mlx_utils.make_shards is shards
    expected, actual = weights(official), weights(lean)
    assert actual.keys() == expected.keys()
    original = weights(base)
    assert any(not mx.array_equal(actual[n], original[n]).item() for n in actual)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype
        assert mx.array_equal(actual[name], value).item(), name
    for name in ("config.json", "tokenizer.json"):
        assert json.loads((lean / name).read_text(encoding="utf-8")) == json.loads(
            (official / name).read_text(encoding="utf-8")
        )


@pytest.mark.parametrize(
    "extra,lean", [([], True), (["--export-gguf"], False)], ids=["export", "other"]
)
def test_only_a_gguf_exports_dense_merge_leaves_mlx_lm_fuse(monkeypatch, extra, lean):
    import mlx_lm.fuse

    calls = []
    monkeypatch.setattr(
        fuse_worker,
        "probe",
        lambda: SimpleNamespace(available=True, pressure="normal", free_gb=8),
    )
    monkeypatch.setattr(fuse_worker, "dense_fuse", lambda *a: calls.append("lean"))
    monkeypatch.setattr(mlx_lm.fuse, "main", lambda: calls.append("mlx_lm"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["fuse_worker", "--model", "m", "--adapter-path", "a", "--save-path", "s"]
        + ["--dequantize"]
        + extra,
    )

    fuse_worker.main()

    assert calls == (["lean"] if lean else ["mlx_lm"])
