import sys
from types import SimpleNamespace

import pytest

from songe import wording
from songe.models import ModelRef, trainable_base
from tests.crossplatform_helpers import fake_platform, write_gguf

pytest.importorskip("gguf")


def test_an_architecture_nothing_can_train_says_so_plainly(tmp_path, monkeypatch):
    # transformers 5.24 reads no inkling2_loop (Inkling 2) from GGUF, with
    # either of its readers; the Dream used to end in "did not finish".
    platform = fake_platform(tmp_path / "data")
    source = write_gguf(tmp_path / "Inkling-2-Mini-UD-Q4_K_M.gguf", architecture="inkling2_loop")
    ref = ModelRef("llamacpp", "i", "gguf", source, "inkling2_loop")

    def load_gguf_checkpoint(path, return_tensors=False):
        assert not return_tensors
        raise ValueError("GGUF model with architecture inkling2_loop is not supported yet.")

    reader = SimpleNamespace(load_gguf_checkpoint=load_gguf_checkpoint)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(modeling_gguf_pytorch_utils=reader))
    monkeypatch.setitem(sys.modules, "transformers.modeling_gguf_pytorch_utils", reader)
    calls = []
    with pytest.raises(ValueError) as stopped:
        trainable_base(ref, "torch", platform, runner=lambda *a, **k: calls.append(a))
    assert str(stopped.value) == wording.gguf_untrainable("inkling2_loop")
    assert calls == []  # nothing dequantized

    problem = wording.model_problem({"support": "unsupported", "reason": str(stopped.value)})
    assert problem == "Songe cannot train inkling2_loop from a GGUF file · it keeps teaching it with notes."


def test_an_architecture_transformers_loads_the_new_way_is_not_called_untrainable(tmp_path, monkeypatch):
    """transformers 5 reads qwen35 from GGUF with its newer loader, which the
    older one the gate asked does not list: the model was marked unsupported
    at once, never tried again, and a download of its original weights (tens
    of GB) offered instead."""
    platform = fake_platform(tmp_path / "data")
    source = write_gguf(tmp_path / "Qwen3.8-Q4_K_M.gguf", architecture="qwen35")
    ref = ModelRef("llamacpp", "q", "gguf", source, "qwen35")

    def load_gguf_checkpoint(path, return_tensors=False):
        raise ValueError("GGUF model with architecture qwen35 is not supported yet.")

    reader = SimpleNamespace(load_gguf_checkpoint=load_gguf_checkpoint)
    new = SimpleNamespace(is_gguf_arch_supported=lambda architecture: architecture == "qwen35")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(modeling_gguf_pytorch_utils=reader))
    monkeypatch.setitem(sys.modules, "transformers.modeling_gguf_pytorch_utils", reader)
    for name in ("transformers.integrations", "transformers.integrations.gguf"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers.integrations.gguf.utils", new)
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=2**40))
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv)
        raise RuntimeError("conversion failed · songe doctor")

    with pytest.raises(RuntimeError, match="conversion failed"):
        trainable_base(ref, "torch", platform, runner=runner)
    assert len(calls) == 1  # converted, not refused
    other = write_gguf(tmp_path / "Inkling-Q4_K_M.gguf", architecture="inkling2_loop")
    with pytest.raises(ValueError) as stopped:
        trainable_base(ModelRef("llamacpp", "i", "gguf", other, "inkling2_loop"), "torch", platform, runner=runner)
    assert str(stopped.value) == wording.gguf_untrainable("inkling2_loop")
    assert len(calls) == 1


def write_split_gguf(path, *, count):
    """The first file of a model llama.cpp's gguf-split cut into `count` files:
    all the metadata and its share of the tensors."""
    import gguf
    import numpy as np
    from gguf import Keys

    writer = gguf.GGUFWriter(path, "llama")
    writer.add_file_type(15)
    writer.add_uint16(Keys.Split.LLM_KV_SPLIT_NO, 0)
    writer.add_uint16(Keys.Split.LLM_KV_SPLIT_COUNT, count)
    writer.add_int32(Keys.Split.LLM_KV_SPLIT_TENSORS_COUNT, 2 * count)
    writer.add_tensor("test.weight", np.ones((32, 32), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_the_first_file_of_a_split_gguf_is_not_converted_alone(tmp_path, monkeypatch):
    """The model is in all its files and the converter reads one: the other
    layers came out random, and training and the check ran on that."""
    platform = fake_platform(tmp_path / "data")
    reader = SimpleNamespace(load_gguf_checkpoint=lambda path, return_tensors=False: None)  # reads the architecture
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(modeling_gguf_pytorch_utils=reader))
    monkeypatch.setitem(sys.modules, "transformers.modeling_gguf_pytorch_utils", reader)
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=2**40))
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv)
        raise RuntimeError("conversion failed · songe doctor")

    split = write_split_gguf(tmp_path / "Big-00001-of-00002.gguf", count=2)
    with pytest.raises(ValueError) as stopped:
        trainable_base(ModelRef("llamacpp", "big", "gguf", split, "llama"), "torch", platform, runner=runner)
    assert str(stopped.value) == wording.gguf_untrainable("llama")
    assert calls == []  # nothing converted
    whole = write_split_gguf(tmp_path / "Whole.gguf", count=1)  # one file is not a split one
    with pytest.raises(RuntimeError, match="conversion failed"):
        trainable_base(ModelRef("llamacpp", "whole", "gguf", whole, "llama"), "torch", platform, runner=runner)
    assert len(calls) == 1


def test_a_damaged_gguf_is_left_to_the_converter(tmp_path, monkeypatch):
    platform = fake_platform(tmp_path / "data")
    source = write_gguf(tmp_path / "q.gguf")
    ref = ModelRef("llamacpp", "q", "gguf", source, "llama")

    def load_gguf_checkpoint(path, return_tensors=False):
        raise ValueError("GGUF magic invalid")

    reader = SimpleNamespace(load_gguf_checkpoint=load_gguf_checkpoint)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(modeling_gguf_pytorch_utils=reader))
    monkeypatch.setitem(sys.modules, "transformers.modeling_gguf_pytorch_utils", reader)
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=2**40))
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv)
        raise RuntimeError("conversion failed · songe doctor")

    with pytest.raises(RuntimeError, match="conversion failed"):
        trainable_base(ref, "torch", platform, runner=runner)
    assert len(calls) == 1


def test_the_service_asks_a_child_whether_transformers_reads_the_file(tmp_path, store):
    """The scheduler asks before it asks for disk (live: 163.8 GB for a
    deepseek2 GGUF that could never convert), in the service's process,
    which keeps torch out: the same check, in a child."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from songe.models.convert import untrainable

    def model(path, architecture):
        ref = {"upstream": "llamacpp", "serving_id": "m", "format": "gguf",
               "path": str(path), "architecture": architecture}
        return SimpleNamespace(model_ref=ref, upstream="llamacpp")

    unknown = write_gguf(tmp_path / "unknown.gguf", architecture="songe_fixture")
    assert untrainable(model(unknown, "songe_fixture"), store) == wording.gguf_untrainable(
        "songe_fixture"
    )
    damaged = tmp_path / "damaged.gguf"
    damaged.write_bytes(b"GGUF damaged")
    assert untrainable(model(damaged, "llama"), store) is None  # the converter says
