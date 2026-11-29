import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
gguf = pytest.importorskip("gguf")
pytest.importorskip("safetensors")

from songe.models import worker  # noqa: E402
from tests.test_gguf_per_tensor import tiny_gguf, weights  # noqa: E402


class Unlock:
    """kernel32.VirtualUnlock as the conversion calls it: each range is kept."""

    def __init__(self):
        self.ranges = []
        self.argtypes = None

    def __call__(self, address, size):
        self.ranges.append((address.value, size.value))
        return 0  # ERROR_NOT_LOCKED: the pages were only read, never locked


def kernel32(monkeypatch, unlock):
    import ctypes

    monkeypatch.setattr(
        ctypes,
        "windll",
        types.SimpleNamespace(kernel32=types.SimpleNamespace(VirtualUnlock=unlock)),
        raising=False,
    )


def test_on_windows_each_converted_tensor_lets_its_file_pages_go(tmp_path, monkeypatch):
    """Live, on a 32 GB Windows laptop: converting a 7.5 GB GGUF back to bf16
    grew the worker's working set to 5.7 GB while its private memory stayed at
    3.9 GB, and the memory guard stopped the measuring there every time."""
    source = tiny_gguf(tmp_path / "model.gguf", "qwen3", tied=False)
    plain, released = tmp_path / "plain", tmp_path / "released"
    plain.mkdir()
    released.mkdir()
    # Small enough that the vocabulary is read in chunks and spans shards.
    monkeypatch.setattr(worker, "CHUNK_ROWS", 8)
    assert worker.dense_by_tensor(source, plain, shard_bytes=40_000)
    unlock = Unlock()
    kernel32(monkeypatch, unlock)
    monkeypatch.setattr(worker, "WINDOWS", True, raising=False)

    assert worker.dense_by_tensor(source, released, shard_bytes=40_000)

    sizes = sorted(tensor.data.nbytes for tensor in gguf.GGUFReader(source).tensors)
    assert sorted(size for _, size in unlock.ranges) == sizes
    assert all(address for address, _ in unlock.ranges)
    reference, converted = weights(plain), weights(released)
    assert converted.keys() == reference.keys()
    for name, tensor in reference.items():
        assert torch.equal(converted[name], tensor), name


def test_elsewhere_no_pages_are_released(tmp_path, monkeypatch):
    def refuse(*_):
        raise AssertionError("VirtualUnlock called off Windows")

    kernel32(monkeypatch, refuse)
    monkeypatch.setattr(worker, "WINDOWS", False, raising=False)
    source = tiny_gguf(tmp_path / "model.gguf", "llama", tied=True)
    actual = tmp_path / "per-tensor"
    actual.mkdir()

    assert worker.dense_by_tensor(source, actual)
