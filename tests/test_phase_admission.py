"""A phase's extra device memory is judged after this process gives back what
its PyTorch allocator keeps unused. No GPU or model needed."""

import sys
from types import SimpleNamespace

import pytest

from songe import memory
from songe.config import Config
from songe.platform import Accel, Memory
from songe.sleep.calibrate import admit_phase

GB = 10**9


class Cuda:
    """torch.cuda as far as this needs: 1.9 GB of the card stays in this
    process's allocator cache until empty_cache gives it back."""

    def __init__(self):
        self.cached = int(1.9 * GB)

    def is_initialized(self):
        return True

    def empty_cache(self):
        self.cached = 0


def checked_machine(cuda, elsewhere=0):
    """The laptop at the check: a 12.82 GB card with 7.26 GB free once the
    worker's cache is given back, less what other processes hold there; 18 GB
    of RAM available."""
    return SimpleNamespace(
        name="windows",
        memory=lambda: Memory(34 * GB, 18 * GB, "normal"),
        accelerators=lambda: [
            Accel(
                "cuda",
                "RTX 5070 Ti",
                int(12.82 * GB),
                int(7.26 * GB) - cuda.cached - elsewhere,
            )
        ],
    )


def measured(phase):
    rows = [
        {
            "sequence": 512,
            "response_tokens": 128,
            "token_chunk": 32,
            "accumulation": 4,
            "phase_peaks": {
                phase: {"extra_host_bytes": GB, "extra_device_bytes": int(6.03 * GB)}
            },
        }
    ]
    data = {"calibration": {"rows": rows}, "memory_pressure_history": {}}
    return SimpleNamespace(get=lambda key, default=None: data.get(key, default))


def test_a_phase_is_admitted_once_this_process_gives_back_its_cached_device_memory(
    monkeypatch,
):
    """Live (Windows, RTX 5070 Ti 12 GB, qwen3:4b): before the fused evaluation
    the check found 5.36 GB of the card free against the 6.03 GB measured for
    it and was stopped (admission_device_prediction). A fresh worker at the
    same step a minute later held 4.9 GB of the card instead of 6.8, and went
    on; the 1.9 GB was the stopped worker's allocator cache."""
    cuda = Cuda()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    config = Config(
        max_sequence=512, response_tokens=128, token_chunk=32, accumulation=4
    )

    admit_phase(
        config, measured("fused_evaluation"), checked_machine(cuda), "fused_evaluation"
    )

    assert cuda.cached == 0


def test_a_phase_that_does_not_fit_is_still_refused(monkeypatch):
    """Giving the cache back is all this does: with 3 GB of the card held by
    another process, the fused evaluation still waits."""
    cuda = Cuda()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    config = Config(
        max_sequence=512, response_tokens=128, token_chunk=32, accumulation=4
    )
    machine = checked_machine(cuda, elsewhere=3 * GB)

    with pytest.raises(memory.MemoryPressure) as stopped:
        admit_phase(config, measured("fused_evaluation"), machine, "fused_evaluation")

    assert cuda.cached == 0
    assert stopped.value.memory.stop_reason["rule"] == "admission_device_prediction"
