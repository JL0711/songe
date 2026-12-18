"""Busy 24 GB Mac regression: no accelerator imports or real model work."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from songe import schedule
from songe.backends import Interrupted
from songe.config import Config
from songe.memory import Snapshot
from songe.platform import Memory, Power
from songe.sleep import calibrate, calibration_state, worker
from songe.sleep.calibration_state import (
    coverage,
    measure_pool,
    needs_growth,
    pool_key,
    progress,
    sample_pool,
)
from songe.sleep.samples import SampleAdmission
from songe.sleep.sizing import choose_size, cost_model, dimensions
from songe.status import activity, work_text

GB = 10**9


def original_rows():
    return [
        dict(
            sequence=44,
            response_tokens=1,
            token_chunk=1,
            accumulation=b,
            host_peak_bytes=int(7.47 * GB),
            device_peak_bytes=0,
            step_seconds=seconds,
            generation_tps=30,
            forward_seconds=0.1,
        )
        for b, seconds in ((1, 1.66), (4, 6.92))
    ]


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, tokens):
        return bytes(tokens).decode("utf-8", errors="ignore")

    def apply_chat_template(self, messages, **kwargs):
        # A compact template with exactly the reported minimum of 44 tokens.
        return [1] * (38 + len(messages[0]["content"]))


def step(tokens=900, index=1):
    return dict(
        id=f"sample-{index}",
        source_id=index,
        split="train",
        conversation=f"conversation-{index}",
        tools=[],
        context=[{"role": "user", "content": "x" * (tokens - 166)}],
        hindsight=[{"role": "user", "content": "correction"}],
    )


@pytest.fixture
def measured(config, store, monkeypatch):
    from songe import backends, platform
    from songe.sleep import measurement

    config.artifact_kind = "mlx-adapter"
    config.save(store.root)
    store.set("calibration", {"rows": original_rows()})
    store.sync_steps([step()])
    machine = SimpleNamespace(
        name="test",
        memory=lambda: Memory(24 * GB, 20 * GB),
        accelerators=lambda: [],
        process_bytes=lambda pid: 0,
        on_ac_power=lambda: True,
        idle_seconds=lambda: 2000,
        thermal=lambda: None,
        keep_awake=lambda pid: None,
    )
    monkeypatch.setattr(platform, "current", lambda: machine)
    monkeypatch.setattr(measurement, "process_tree_bytes", lambda *a: 0)

    class Backend:
        calls = []
        stop_at = None
        capacity = None
        chunk_capacity = None
        current_size = 44
        current_chunk = 1

        def __init__(self, config, check):
            self.config, self.tokenizer = config, Tokenizer()

        def prepare(self):
            pass

        def reset_peak_memory(self):
            type(self).current_size = 44
            type(self).current_chunk = 1

        def peak_memory(self):
            if self.current_size == 10**9:
                return 25 * GB
            if self.capacity and self.current_size > self.capacity:
                return 25 * GB
            if self.chunk_capacity and self.current_chunk > self.chunk_capacity:
                return 25 * GB
            return int(7.47 * GB)

        def sample(self, *args, **kwargs):
            return (
                [1] * self.config.response_tokens,
                "read",
                SimpleNamespace(generation_tps=30, prompt_tps=100),
            )

        def compare(self, *args):
            pass

        teachers = []
        teacher_capacity = None

        def teacher_hidden(self, prompt, y):
            length = len(prompt) + len(y)
            self.teachers.append(length)
            if self.teacher_capacity and length > self.teacher_capacity:
                type(self).current_size = 10**9

        def train(self, *args):
            type(self).current_size = self.config.max_sequence
            type(self).current_chunk = self.config.token_chunk
            self.calls.append(
                (
                    self.config.max_sequence,
                    self.config.response_tokens,
                    self.config.token_chunk,
                    self.config.accumulation,
                )
            )
            if len(self.calls) == self.stop_at:
                raise Interrupted("traffic resumed")

    monkeypatch.setattr(backends, "choose", lambda *args: Backend)
    return Backend, machine


def test_exact_small_rows_resume_across_idle_gaps(config, store, measured):
    backend, _ = measured
    backend.stop_at = 2
    with pytest.raises(Interrupted, match="traffic"):
        calibrate._calibrate(config, store.root, (256, 512, 1024, 2048))
    saved = store.get("calibration")
    assert saved["rows"][:2] == original_rows()
    assert saved["progress"]["target_sequence"] == 900
    assert not saved["progress"]["complete"]
    assert needs_growth(config, store)
    # Long teachers have their own ladder; old geometries are not redone.
    assert backend.calls[0][0] != 44
    assert "teacher" in saved["rows"][-1]["phase_peaks"]
    completed = {dimensions(r) for r in saved["rows"] if r.get("teacher_sequence")}
    backend.calls.clear()
    backend.stop_at = None
    calibrate._calibrate(Config.load(store.root), store.root, (256, 512, 1024, 2048))
    assert not completed.intersection(backend.calls)
    assert not needs_growth(config, store)
    assert store.get("calibration")["progress"]["completion_reason"] == "coverage"
    assert (900, 128, 32, 4) in backend.calls
    # Only the real training geometry is measured with accumulation.
    batched = [c[0] for c in backend.calls if c[3] > 1]
    assert len(batched) == len(set(batched))  # one batched row per length
    assert max(r["sequence"] for r in store.get("calibration")["rows"]) == 900
    saved_config = Config.load(store.root)
    assert (
        saved_config.max_sequence,
        saved_config.response_tokens,
        saved_config.token_chunk,
    ) == (2048, 128, 32)
    assert saved_config.calibration_available
    assert not store.nights()


def test_what_the_last_parts_add_is_counted_from_the_loaded_model(
    config, store, measured, monkeypatch
):
    """The export and the check of the new version are let in with what they add
    to the loaded model (admit_phase). Counted from the most training had taken,
    the check added nothing to a 12 GB card in 10 of 11 measured sizes."""
    from songe.sleep import fuse

    backend, _ = measured

    class Peaks(backend):
        now = high = 0

        def __init__(self, config, check, train=True):
            super().__init__(config, check)
            self.take(5 * GB if train else 4 * GB)  # the model, then the new version
            self.trunk = train

        @classmethod
        def take(cls, n):
            Peaks.now += n
            Peaks.high = max(Peaks.high, Peaks.now)

        def reset_peak_memory(self):
            super().reset_peak_memory()
            Peaks.high = Peaks.now

        def peak_memory(self):
            return Peaks.high

        def train(self, *args):
            super().train(*args)
            self.take(7 * GB)
            self.take(-7 * GB)

        def save(self, path):
            pass

        def kl_from(self, *args):
            pass

        def __del__(self):
            if not self.trunk:
                self.take(-4 * GB)

    def export(*args, **kwargs):
        Peaks.take(2 * GB)
        Peaks.take(-2 * GB)

    monkeypatch.setattr("songe.backends.choose", lambda *args: Peaks)
    monkeypatch.setattr(fuse, "export_candidate", export)
    monkeypatch.setattr(fuse, "evaluation_model", lambda *args: "merged")
    config.artifact_kind = "mlx-fused"
    config.save(store.root)
    calibrate._calibrate(config, store.root, (256, 512, 1024, 2048))
    rows = [r for r in store.get("calibration")["rows"] if r.get("phase_peaks")]
    assert len(rows) > 2
    for r in rows:
        peaks = r["phase_peaks"]
        assert peaks["train"]["host_peak_bytes"] == 12 * GB
        assert peaks["export"]["extra_host_bytes"] == 2 * GB
        assert peaks["fused_evaluation"]["extra_host_bytes"] == 4 * GB


def test_partial_measurement_cannot_mark_long_samples_never_fit(
    config, store, measured
):
    admission = SampleAdmission(
        config,
        {"max_sequence": 44, "response_tokens": 1},
        store.get("calibration"),
        store,
        store.slice(),
    )
    assert admission.never_fit(900) is None
    with pytest.raises(Interrupted, match="deferred"):
        admission.admit([step()], Tokenizer())
    assert not store.get("unfit_samples")
    assert store.unscored([step()])


def test_one_memory_geometry_does_not_fit_a_model_or_extrapolate(config):
    rows = original_rows()
    assert cost_model(rows, "host_peak_bytes") is None
    sample = Snapshot(24 * GB, 20 * GB)
    assert choose_size(config, {"rows": rows}, sample, {}) is None
    exact = choose_size(replace(config, response_tokens=1), {"rows": rows}, sample, {})
    assert exact["max_sequence"] == 44 and exact["cost_model"] is None
    assert exact["host_bytes"] == int(7.47 * GB)
    rows.append(rows[0] | {"sequence": 256})
    assert cost_model(rows, "host_peak_bytes") is not None


def test_exact_fallback_uses_error_from_its_own_geometry(config):
    config = replace(config, max_sequence=512, response_tokens=32, token_chunk=1)
    small = original_rows()[0] | {"sequence": 64, "host_peak_bytes": 1000}
    large = small | {"sequence": 300, "response_tokens": 32, "host_peak_bytes": 4000}
    rows = [small, large, large | {"accumulation": 4, "host_peak_bytes": 4100}]
    saved = {
        "rows": rows,
        "capacity_limits": [large | {"sequence": 301, "host_peak_bytes": 30000}],
    }
    chosen = choose_size(config, saved, Snapshot(24000, 10000), {})
    # The measured geometry is used directly, with its own spread as error.
    assert chosen["max_sequence"] == 300
    assert chosen["host_bytes"] == 4100
    # Its own spread, never below 5% of the prediction (run-to-run noise).
    assert chosen["prediction_error_bytes"] == max(100, chosen["host_bytes"] // 20)


def test_one_gpu_measurement_still_tolerates_run_to_run_noise(config):
    """Live run (A100): the single measured geometry gave the GPU a zero
    error, so 46 MB over a 15.94 GB prediction stopped every slice."""
    from songe.platform import Accel

    config = replace(config, max_sequence=512, response_tokens=32, token_chunk=1)
    row = original_rows()[0] | {
        "sequence": 300,
        "response_tokens": 32,
        "host_peak_bytes": 4000,
        "device_peak_bytes": 16000,
    }
    gpu = (Accel("cuda", "gpu", 80000, 60000),)
    chosen = choose_size(config, {"rows": [row]}, Snapshot(24000, 10000, vram=gpu), {})
    assert chosen["device_bytes"] == 16000
    assert chosen["device_prediction_error_bytes"] == 16000 // 20


def test_an_admitted_long_teacher_raises_the_guard_prediction(config):
    """Live run: the slice admitted 8748-token teachers but the guard expected
    only the 2048-token student peak, so every slice stopped as 'exceeded'."""
    config = replace(config, max_sequence=512, response_tokens=32, token_chunk=1)
    small = original_rows()[0] | {"sequence": 64, "host_peak_bytes": 1000}
    large = small | {"sequence": 300, "response_tokens": 32, "host_peak_bytes": 4000}
    long_teacher = {"teacher_sequence": 9000, "host_peak_bytes": 7000}
    saved = {
        "rows": [small, large | {"teacher_sequence": 300}],
        "teacher_rows": [long_teacher],
        "capacity_limits": [large | {"sequence": 301, "host_peak_bytes": 30000}],
    }
    chosen = choose_size(config, saved, Snapshot(24000, 10000), {})
    assert chosen["max_teacher_sequence"] == 9000
    assert chosen["host_bytes"] == 7000


def test_completion_requires_joint_coverage_of_p90_bounded_by_policy(config, store):
    samples = [step(n, i) for i, n in enumerate([700] * 8 + [900, 5000], 1)]
    store.sync_steps(samples)
    measured, target, key = measure_pool(config, store, Tokenizer())
    assert target == 900
    rows = original_rows() + [original_rows()[0] | {"sequence": 900}]
    saved = {"rows": rows, "samples": measured}
    assert not progress(config, saved, target, key)["complete"]
    rows.append(rows[0] | {"sequence": 700, "response_tokens": 128, "token_chunk": 32})
    assert not coverage(config, rows, target)
    rows.append(rows[-1] | {"sequence": 900})
    saved["progress"] = progress(config, saved, target, key)
    assert saved["progress"]["complete"]
    store.set("calibration", saved)
    assert not needs_growth(config, store)
    store.sync_steps([step(1000, 11)])
    assert needs_growth(config, store)
    assert measure_pool(replace(config, max_sequence=800), store, Tokenizer())[1] == 800


def test_absolute_capacity_stop_refines_boundary_and_marks_never_fit(
    config, store, measured
):
    backend, _ = measured
    backend.capacity = 300
    calibrate._calibrate(config, store.root, (256, 512, 1024, 2048))
    saved = store.get("calibration")
    assert saved["progress"]["complete"]
    assert saved["progress"]["completion_reason"] == "memory"
    # Bisection stops within a small tolerance below the true edge (300).
    ceiling = saved["progress"]["memory_ceiling"]
    # Bisection stops within max(64, a tenth) of the edge.
    assert 300 - 64 <= ceiling <= 300
    assert min(r["sequence"] for r in saved["capacity_limits"]) - ceiling <= 64
    assert not needs_growth(config, store)
    unfit = list(store.get("unfit_samples").values())
    assert len(unfit) == 1 and unfit[0]["required_sequence"] == 900
    assert "memory capacity" in unfit[0]["reason"]
    assert not store.unscored([step()])
    assert not store.nights()
    chosen = choose_size(config, saved, Snapshot(24 * GB, 20 * GB), {})
    assert chosen["max_sequence"] == ceiling


def test_transient_memory_stop_remains_partial(config, store, measured):
    from songe.memory import record_memory_stop

    saved = store.get("calibration")
    saved["progress"] = progress(config, saved, 900, pool_key(sample_pool(store)))
    store.set("calibration", saved)
    record_memory_stop(store, Snapshot(24 * GB, 2 * GB, "critical"), calibration=True)
    assert needs_growth(config, store)
    assert store.get("calibration")["progress"]["memory_ceiling"] is None
    assert not store.get("unfit_samples")


def test_guard_capacity_evidence_survives_child_exit(config, store, measured):
    from songe.memory import record_memory_stop, stopped_sample

    saved = store.get("calibration")
    saved["rows"].append(
        original_rows()[0]
        | {
            "sequence": 300,
            "response_tokens": 128,
            "token_chunk": 1,
        }
    )
    saved["samples"] = [{"id": step()["id"], "revision": 1, "required_sequence": 900}]
    saved["progress"] = progress(config, saved, 900, pool_key(sample_pool(store)))
    saved["in_progress"] = dict(
        sequence=301, response_tokens=128, token_chunk=1, accumulation=1
    )
    store.set("calibration", saved)
    stop = stopped_sample(
        Snapshot(24 * GB, GB, "critical"), "critical_pressure", tree_rss_bytes=23 * GB
    )
    record_memory_stop(store, stop, calibration=True)
    saved = store.get("calibration")
    assert saved["progress"]["memory_ceiling"] == 300
    assert saved["progress"]["complete"]
    assert len(store.get("unfit_samples")) == 1


def test_chunk_capacity_does_not_prevent_intact_samples_from_training(
    config, store, measured
):
    backend, _ = measured
    backend.chunk_capacity = 1
    calibrate._calibrate(config, store.root, (256, 512, 1024, 2048))
    saved = store.get("calibration")
    assert saved["progress"]["complete"]
    assert saved["progress"]["memory_ceiling"] is None
    assert not store.get("unfit_samples")
    size = choose_size(config, saved, Snapshot(24 * GB, 20 * GB), {})
    assert size["max_sequence"] == 900 and size["token_chunk"] == 1


def test_p90_majority_can_fit_without_truncating_or_consuming_tail(config, store):
    from copy import deepcopy

    short, tail = step(700, 1), step(1000, 2)
    store.sync_steps([short, tail])
    before = deepcopy([short, tail])
    saved = {"rows": original_rows()}
    admission = SampleAdmission(
        config, {"max_sequence": 900}, saved, store, store.slice()
    )
    # The tail trains through its last 900 tokens (gradient window); the
    # stored example itself is never truncated.
    assert admission.admit([short, tail], Tokenizer()) == [short, tail]
    assert [short, tail] == before
    assert not admission.record["deferred_samples"]
    assert store.unscored([tail]) == [tail]


def test_target_grows_to_pending_tail_after_majority_is_learned(config, store):
    steps = [step(700, i) for i in range(1, 10)] + [step(1000, 10)]
    store.sync_steps(steps)
    samples, target, key = measure_pool(config, store, Tokenizer())
    assert target == 700
    rows = [
        original_rows()[0]
        | {"sequence": 700, "response_tokens": 128, "token_chunk": 32}
    ]
    saved = {"rows": rows, "samples": samples}
    saved["progress"] = progress(config, saved, target, key)
    store.set("calibration", saved)
    assert not needs_growth(config, store)
    store.mark_scored(steps[:9])
    assert needs_growth(config, store)
    assert measure_pool(config, store, Tokenizer())[1] == 1000


def test_growth_answer_follows_a_write_in_the_same_file_time_tick(config, store):
    # Linux file times tick every few milliseconds; a commit right after a
    # call can leave them unchanged (#11). Pin them to show it.
    import os

    steps = [step(700, i) for i in range(1, 10)] + [step(1000, 10)]
    store.sync_steps(steps)
    samples, target, key = measure_pool(config, store, Tokenizer())
    rows = [
        original_rows()[0]
        | {"sequence": 700, "response_tokens": 128, "token_chunk": 32}
    ]
    saved = {"rows": rows, "samples": samples}
    saved["progress"] = progress(config, saved, target, key)
    store.set("calibration", saved)
    files = [store.path, store.path.with_name(store.path.name + "-wal")]
    assert not needs_growth(config, store)
    times = [os.stat(f) for f in files]
    store.mark_scored(steps[:9])
    for file, stat in zip(files, times, strict=True):
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert needs_growth(config, store)


@pytest.mark.parametrize("available", [False, True])
def test_public_learning_entry_runs_growth_instead_of_training(
    config, store, measured, monkeypatch, available
):
    config.calibration_available = available
    calls = []
    monkeypatch.setattr(calibrate, "calibrate", lambda *args: calls.append(args))
    result = worker.isolated(config, store)
    assert len(calls) == 1 and result["reason"] == "Measuring training size"
    assert not store.nights()


async def test_model_with_zero_pending_scores_still_resumes_growth(
    config, store, measured
):
    from songe.models import registry

    config.calibration_available = True
    registry.register(config, store, "base", legacy=True)
    registry.set_learning(store, "base", "all")
    registry.support(store, "base", "trainable")
    scoped = store.scoped("base")
    scoped.set("calibration", {"rows": original_rows()})
    scoped.mark_scored([step()])
    assert scoped.pending_learnable() == 0
    scheduler = schedule.ModelScheduler(config, store, SimpleNamespace())
    assert scheduler.choose_model() == "base"
    assert await scheduler.next_model() == "base"


async def test_scheduler_launches_growth_even_with_no_new_examples(
    config, store, measured, monkeypatch
):
    _, machine = measured
    config.calibration_available = True
    scheduler = schedule.Scheduler(config, store, SimpleNamespace(), machine)
    scheduler.last_traffic -= 2000
    monkeypatch.setattr(scheduler, "enough", lambda: asyncio.sleep(0, result=False))
    launched = []

    async def spawn(*args, **kwargs):
        launched.append(args)
        return SimpleNamespace(pid=12345, returncode=0)

    monkeypatch.setattr(schedule.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(schedule, "guard", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        schedule, "capture_baseline", lambda *a, **kw: Snapshot(24 * GB, 20 * GB)
    )
    await scheduler.tick()
    assert "songe.sleep.calibrate" in launched[0]
    assert scheduler.calibrating and not store.nights()
    await scheduler.guard_task


@pytest.mark.parametrize("constraint", ["paused", "traffic", "battery", "memory"])
async def test_growth_obeys_idle_and_resource_rules(
    config, store, measured, monkeypatch, constraint
):
    _, machine = measured
    config.calibration_available = True
    if constraint == "memory":
        machine.memory = lambda: Memory(24 * GB, GB, "critical")
    if constraint == "battery":
        machine.power = lambda: Power(ac=False, fraction=0.02)
    scheduler = schedule.Scheduler(config, store, SimpleNamespace(), machine)
    scheduler.last_traffic -= 2000 if constraint != "traffic" else 0
    store.set("paused", constraint == "paused")
    launched = []

    async def spawn(*args, **kwargs):
        launched.append(args)

    monkeypatch.setattr(schedule.asyncio, "create_subprocess_exec", spawn)
    await scheduler.tick()
    assert not launched and not store.nights()


def test_child_does_not_open_an_empty_night(config, store, measured, monkeypatch):
    config.calibration_available = True
    monkeypatch.setattr(
        worker, "preview", lambda *a: ({"reason": "Ready"}, [step()], [])
    )
    assert worker.run(config, store)["reason"] == "Waiting for calibration growth"
    assert not store.nights()


def test_child_waits_before_a_night_when_current_memory_cannot_fit_any_sample(
    config, store, measured, monkeypatch
):
    config.calibration_available = True
    saved = store.get("calibration")
    saved["rows"].append(
        original_rows()[0]
        | {
            "sequence": 900,
            "response_tokens": 128,
            "token_chunk": 32,
        }
    )
    samples, target, key = measure_pool(config, store, Tokenizer())
    saved["samples"] = samples
    saved["progress"] = progress(config, saved, target, key)
    store.set("calibration", saved)
    monkeypatch.setattr(
        worker, "preview", lambda *a: ({"reason": "Ready"}, [step()], [])
    )
    # A short gradient window is fine; it is the teacher envelope (the full
    # context forward) that current memory cannot fit.
    result = worker.run(
        config, store, sizing={"max_sequence": 256, "max_teacher_sequence": 256}
    )
    assert "intact training samples deferred" in result["reason"]
    assert not store.nights()


def test_config_limit_completes_calibration_and_marks_oversized_samples(
    config, store, measured
):
    config.max_sequence = 800
    config.save(store.root)
    calibrate._calibrate(config, store.root, (256, 512, 1024, 2048))
    saved = store.get("calibration")
    assert saved["progress"]["complete"]
    assert saved["progress"]["target_sequence"] == 800
    # A sample longer than the limit trains through its last 800 tokens
    # (gradient window); its length never marks it unfit.
    assert not store.get("unfit_samples")
    assert not store.nights()


def test_existing_full_measurement_checks_unknown_lengths_without_training(
    config, store, measured
):
    backend, _ = measured
    config.calibration_available = True
    store.set(
        "calibration",
        {
            "rows": [
                original_rows()[0]
                | {
                    "sequence": 2048,
                    "response_tokens": 128,
                    "token_chunk": 32,
                }
            ]
        },
    )
    store.sync_steps([step(5000)])
    assert needs_growth(config, store)
    calibrate._calibrate(config, store.root, (256, 512, 1024, 2048))
    assert backend.calls and not store.nights()
    assert store.get("calibration")["progress"]["teacher_measured_sequence"] >= 5000
    assert not needs_growth(config, store)
    # Its 5000-token context is read without gradients; nothing is unfit.
    assert not store.get("unfit_samples")


def test_verdict_scope_does_not_change_with_pool_progress(config, store):
    saved = {"rows": original_rows(), "progress": {"pool": "before"}}
    before = SampleAdmission(config, None, saved, store, None)
    after = SampleAdmission(
        config, None, saved | {"progress": {"pool": "after"}}, store, None
    )
    assert before.key(step()) == after.key(step())


def test_status_explains_measurement_instead_of_data_shortage(config, store, measured):
    saved = store.get("calibration")
    saved["progress"] = progress(config, saved, 900, pool_key(sample_pool(store)))
    store.set("calibration", saved)
    data_progress = saved["progress"]
    text = "measuring training size · 44 of ~900 tokens"
    assert work_text({"phase": "calibrate", "data_progress": data_progress}) == text
    scheduler = SimpleNamespace(
        config=config, active_model=None, reason="Waiting for experience"
    )
    # A scoped model exercises the same path used by dashboard snapshots.
    from songe.models import registry

    registry.register(config, store, "base")
    registry.set_learning(store, "base", "all")
    registry.support(store, "base", "trainable")
    scoped = store.scoped("base")
    scoped.set("calibration", saved)
    result = activity(
        config, store, scheduler, None, registry.summaries(config, store), live=True
    )
    assert text in result["now"]
    assert "needs more data" not in result["next"]
    # Under Dreams measuring happens only inside a Deep Dream: with none
    # running, a leftover measurement is not current activity (live: shown
    # for six hours after the Dream ended).
    config.learning = "dreams"
    result = activity(
        config, store, scheduler, None, registry.summaries(config, store), live=True
    )
    assert "measuring" not in result["now"] and result["now"].startswith("Idle")


def stop(saved, probe, own_gb, start_gb=12.9, left_gb=3.5, rule="allocation_rate"):
    gb = 10**9
    saved["in_progress"] = probe
    saved["memory_stop"] = {
        "total": 25.8 * gb,
        "stop_reason": {
            "rule": rule,
            "baseline": {"available": start_gb * gb},
            "observed": {"available": left_gb * gb, "tree_rss_bytes": own_gb * gb},
        },
    }


PROBE = {"sequence": 4169, "response_tokens": 1, "token_chunk": 1, "accumulation": 1}


@pytest.mark.parametrize(
    "own_gb, phase, permanent, held",
    [
        (24.0, "train", True, False),  # more than the whole machine can give
        (11.4, "train", False, True),  # other apps held the rest: wait
        (11.4, "export", False, False),  # same cost at every size: just retry
        (2.0, "train", False, False),  # something else took the memory
    ],
)
def test_only_total_capacity_is_a_permanent_limit(
    config, store, measured, own_gb, phase, permanent, held
):
    calibrate._calibrate(config, store.root, (256,))
    saved = store.get("calibration")
    stop(saved, PROBE | {"kind": "sequence", "phase": phase}, own_gb)
    calibrate.record_capacity_stop(store, saved)
    saved = store.get("calibration")
    limits = saved.get("capacity_limits", [])
    assert any(r["sequence"] == 4169 for r in limits) is permanent
    assert any(h["sequence"] == 4169 for h in saved.get("held", [])) is held
    assert saved["progress"]["memory_ceiling"] is None or permanent


def test_long_teacher_waits_for_free_memory_and_retries(config, store, measured):
    """Last night: a 52,944-token teacher took 11.4 GB while other apps held
    11 GB. It is held, the ladder bisects below it, and it is tried again
    once enough memory is free."""
    from songe.sleep import calibration_state

    backend, machine = measured
    gb = 10**9
    original = calibration_state.measure_pool

    def long_teacher(*args, **kwargs):
        samples, target, pool = original(*args, **kwargs)
        return [s | {"teacher_sequence": 52944} for s in samples], target, pool

    calibration_state.measure_pool = long_teacher
    backend.teacher_capacity = 30000
    calibrate._calibrate(config, store.root, (256,))
    saved = store.get("calibration")
    assert (
        max(saved["teacher_rows"], key=lambda r: r["teacher_sequence"])[
            "teacher_sequence"
        ]
        <= 30000
    )
    # Beyond the whole machine is permanent; here it stands in for last night,
    # when the guard stopped the probe while other apps held memory instead.
    assert saved["teacher_limits"]
    saved["teacher_limits"] = []
    stop(
        saved, {"teacher_sequence": 52944, "kind": "teacher", "phase": "teacher"}, 11.4
    )
    calibrate.record_capacity_stop(store, saved)
    saved = store.get("calibration")
    assert not any(
        r["teacher_sequence"] == 52944 for r in saved.get("teacher_limits", [])
    )
    assert [h["teacher_sequence"] for h in saved["held"]] == [52944]
    # Training admits the long teachers that fit today's free memory only.
    busy = choose_size(config, saved, Snapshot(int(25.8 * gb), int(9 * gb)), {})
    free = choose_size(config, saved, Snapshot(int(25.8 * gb), int(20 * gb)), {})
    assert busy is None or busy["max_teacher_sequence"] <= free["max_teacher_sequence"]
    # With 20 GB free, the held size is dropped and measured again.
    backend.teacher_capacity = None
    backend.teachers.clear()
    saved["progress"]["completion_reason"] = "held"
    store.set("calibration", saved)
    calibrate._calibrate(Config.load(store.root), store.root, (256,))
    saved = store.get("calibration")
    assert not saved.get("held")
    assert max(r["teacher_sequence"] for r in saved["teacher_rows"]) == 52944
    calibration_state.measure_pool = original


def test_bisection_noise_does_not_inflate_measured_sizes(config):
    from songe.sleep.sizing import cost_model, predict

    gb = 10**9
    base = original_rows()[0]
    rows = [
        base | {"sequence": 13, "host_peak_bytes": int(11.2 * gb)},
        base | {"sequence": 2048, "host_peak_bytes": int(8.7 * gb)},
        base | {"sequence": 3240, "host_peak_bytes": int(11.6 * gb)},
        # 33 tokens later, run-to-run noise adds 0.9 GB.
        base | {"sequence": 3273, "host_peak_bytes": int(12.5 * gb)},
    ]
    model = cost_model(rows, "host_peak_bytes")
    assert model["bytes_per_unit"][0] < 5 * 10**6  # not tens of MB per token
    size = (2048, *[1, 1, 1])
    assert predict(model, size) == int(8.7 * gb)
    assert predict(model, (2805, 1, 1, 1)) == int(11.6 * gb)


def test_stale_never_fit_verdicts_return_to_scoring(config, store):
    from songe.steps import revision_id

    sample = step(900)
    store.sync_steps([sample])
    [stored] = [s for s in store.unscored([sample])]
    saved = {
        "rows": [
            r | {"sequence": 1024, "response_tokens": config.response_tokens}
            for r in original_rows()
        ],
        "memory_baseline": {"total": 24 * GB, "vram": []},
    }
    from songe.sleep.samples import SampleAdmission

    admission = SampleAdmission(config, None, saved, store, None)
    entry = {
        "id": stored["id"],
        "revision": revision_id(stored),
        "required_sequence": 900,
        "reason": "Required sequence exceeds machine RAM at the smallest measured chunk",
    }
    store.mark_unfit(admission.key(stored), entry, stored)
    assert not store.unscored([sample])
    assert calibrate.release_fitting_unfit(config, store, saved) == 1
    assert store.unscored([sample]) and not store.get("unfit_samples")


def test_a_metal_buffer_ceiling_is_a_capacity_limit_not_an_error(
    config, store, measured
):
    """Live run: measuring asked Metal for one 15.05 GB buffer (max 14.3 GB).
    That size can never fit; it becomes a limit and smaller sizes stand."""
    calibrate._calibrate(config, store.root, (256,))
    saved = store.get("calibration")
    saved["in_progress"] = PROBE | {"kind": "sequence", "phase": "train"}
    store.set("calibration", saved)
    stderr = (
        b"RuntimeError: [metal::malloc] Attempting to allocate 15053357056 bytes"
        b" which is greater than the maximum allowed buffer size of 14302248960"
        b" bytes."
    )
    assert calibrate.record_buffer_ceiling(store, stderr)
    saved = store.get("calibration")
    assert any(r["sequence"] == 4169 for r in saved["capacity_limits"])
    assert "in_progress" not in saved and saved["rows"]
    assert not calibrate.record_buffer_ceiling(store, b"ValueError: other")


def test_the_measuring_child_itself_records_a_buffer_ceiling(
    config, store, measured, monkeypatch
):
    """The scheduler starts the measuring child directly; the child records
    the ceiling and exits normally, so no error retry follows."""
    calibrate._calibrate(config, store.root, (256,))
    saved = store.get("calibration")
    saved["in_progress"] = PROBE | {"kind": "sequence", "phase": "train"}
    store.set("calibration", saved)

    def too_big(*args):
        raise RuntimeError(
            "[metal::malloc] Attempting to allocate 15053357056 bytes which is"
            " greater than the maximum allowed buffer size of 14302248960 bytes."
        )

    monkeypatch.setattr(calibrate, "_calibrate", too_big)
    monkeypatch.setattr(
        "sys.argv", ["calibrate", "--data-dir", str(store.root), "--child"]
    )
    calibrate.main()
    assert any(
        r["sequence"] == 4169 for r in store.get("calibration")["capacity_limits"]
    )


def test_unsplit_feedback_counts_as_pending_so_a_first_cycle_is_chosen(store):
    """Live run: 82 recorded steps stayed split 'pending' forever. Splits are
    settled only once a model is chosen, and a model was chosen only when it
    had pending 'train' steps."""
    store.sync_steps([step(900, i) | {"split": "pending"} for i in range(1, 6)])
    assert store.pending_learnable() == 5
    store.assign_splits(minimum=2)
    train, held, _ = store.experience_counts()
    assert train == 3 and held == 2
    assert store.pending_learnable() == 3


def test_a_slice_that_outgrew_its_prediction_resizes_the_next(config, store):
    """Live run: real slices used 12.5 GB against a 10.1 GB measured envelope
    and stopped the same way every time. The stop now teaches the sizing."""
    from songe.sleep.sizing import corrected, learn_peak

    store.set(
        "calibration",
        {
            "rows": [{"sequence": 2048, "host_peak_bytes": 10_000}],
            "teacher_rows": [{"teacher_sequence": 8748, "host_peak_bytes": 8_000}],
        },
    )
    stop = {
        "stop_reason": {
            "rule": "prediction_exceeded",
            "trigger": {
                "rule": "prediction_exceeded",
                "observed": {"tree_rss_bytes": 12_500},
                "prediction": {"peak_bytes": 10_000},
            },
        }
    }
    assert learn_peak(store, stop) == 1.375
    scaled = corrected(store.get("calibration"))
    assert scaled["rows"][0]["host_peak_bytes"] == 13_750
    assert scaled["teacher_rows"][0]["host_peak_bytes"] == 11_000
    assert learn_peak(store, {"stop_reason": {"rule": "memory_margin"}}) is None
    # The live record nests the first alarm under observed["trigger"].
    store.set("calibration", store.get("calibration") | {"peak_correction": 1.0})
    nested = {
        "stop_reason": {
            "rule": "prediction_exceeded",
            "observed": {"trigger": stop["stop_reason"]["trigger"]},
        }
    }
    assert learn_peak(store, nested) == 1.375


def test_a_slice_that_outgrew_its_gpu_prediction_resizes_the_next(config, store):
    """Live run (A100): slices used 18.8 GB of GPU memory against a 15.9 GB
    measured envelope and stopped the same way every time; only the host
    rule taught the sizing."""
    from songe.sleep.sizing import corrected, learn_peak

    store.set(
        "calibration",
        {
            "rows": [
                {
                    "sequence": 8192,
                    "host_peak_bytes": 11_000,
                    "device_peak_bytes": 16_000,
                    "phase_peaks": {"teacher": {"device_peak_bytes": 15_000}},
                }
            ],
            "teacher_rows": [{"host_peak_bytes": 9_000, "device_peak_bytes": 15_000}],
        },
    )
    stop = {
        "stop_reason": {
            "rule": "device_prediction_exceeded",
            "prediction": {
                "device_peak_bytes": 16_000,
                "devices": [{"used_bytes": 20_000, "available_bytes": 40_000}],
            },
        }
    }
    assert learn_peak(store, stop) == 1.375
    scaled = corrected(store.get("calibration"))
    row = scaled["rows"][0]
    assert row["device_peak_bytes"] == 22_000
    assert row["phase_peaks"]["teacher"]["device_peak_bytes"] == 20_625
    assert scaled["teacher_rows"][0]["device_peak_bytes"] == 20_625
    # Host memory keeps its own (uncorrected) measurement.
    assert row["host_peak_bytes"] == 11_000
    assert store.get("calibration").get("peak_correction") is None


def test_gpu_memory_another_program_took_is_not_learned(config, store):
    """Live: another program started during the check, its memory was counted as
    the slice's, and the correction it raised kept later slices from starting."""
    from songe.sleep.sizing import learn_peak

    stop = {
        "stop_reason": {
            "rule": "device_prediction_exceeded",
            "prediction": {
                "device_peak_bytes": 5_000,
                "devices": [{"used_bytes": 11_000, "available_bytes": 600}],
            },
        }
    }
    store.set("calibration", {"rows": []})
    # The card had lost 11 000; only 4 000 came back when the slice stopped.
    assert learn_peak(store, stop, [4_600]) is None
    assert "device_peak_correction" not in store.get("calibration")
    # The slice's own overrun is learned, and only that part: 8 000 came back.
    assert learn_peak(store, stop, [8_600]) == 1.76
    # Free memory unknown afterwards: the whole fall, as before.
    store.set("calibration", {"rows": []})
    assert learn_peak(store, stop) == 2.42


def test_the_own_count_holds_when_the_other_program_has_left(config, store):
    from songe.sleep.sizing import learn_peak

    stop = {"stop_reason": {"rule": "device_prediction_exceeded", "prediction": {
        "device_peak_bytes": 5_000, "devices": [{"used_bytes": 11_000, "available_bytes": 600}]}}}
    store.set("calibration", {"rows": []})
    # All 11 000 came back (the other program left too), the slice held 4 200.
    assert learn_peak(store, stop, [11_600], 4_200) is None
    assert "device_peak_correction" not in store.get("calibration")
    # Its own overrun is learned, and only that: 8 000 held.
    assert learn_peak(store, stop, [11_600], 8_000) == 1.76


def test_a_slice_counts_what_it_holds_on_the_card_itself(config, store, monkeypatch):
    """Torch's reserve, and beside it the smallest gap seen between the card's
    fall and that reserve: another program only widens the gap."""
    import sys

    from songe.sleep import measurement

    free, reserved = [10_000], {"now": 0, "peak": 0}
    monkeypatch.setattr(measurement, "TrainingPlatform", lambda platform, config: platform)
    monkeypatch.setattr(
        measurement, "snapshot",
        lambda platform: SimpleNamespace(vram=[SimpleNamespace(memory_free=free[0])]),
    )
    cuda = SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True, device_count=lambda: 1,
        memory_reserved=lambda d: reserved["now"], max_memory_reserved=lambda d: reserved["peak"],
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    share = measurement.DeviceShare(None, config, store)  # 10 000 free, nothing of ours yet
    share.sample()
    assert share.peak() is None
    reserved.update(now=3_000, peak=3_000)
    free[0] = 6_500  # ours: 3 000 reserved and 500 beside it
    share.sample()
    assert share.peak() == 3_500
    free[0] = 2_000  # another program takes 4 500; ours grew to a peak of 4 000
    reserved.update(now=3_200, peak=4_000)
    share.sample()
    assert share.peak() == 4_500
    assert store.get("slice_device_peak") == {"at": store.get("slice_device_peak")["at"], "bytes": 4_500, "final": False}
    # Only the count made at the slice's end is final, even when nothing changed.
    share.sample(final=True)
    assert store.get("slice_device_peak")["final"] is True
    # Without torch's card in use nothing is claimed, and nothing fails.
    monkeypatch.setitem(sys.modules, "torch", None)
    other = measurement.DeviceShare(None, config, store)
    other.sample()
    assert other.peak() is None


def fake_torch_cards(monkeypatch, free, reserved, devices=1):
    import sys

    from songe.sleep import measurement

    monkeypatch.setattr(measurement, "TrainingPlatform", lambda platform, config: platform)
    monkeypatch.setattr(
        measurement, "snapshot",
        lambda platform: SimpleNamespace(vram=[SimpleNamespace(memory_free=f) for f in free]),
    )
    cuda = SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True, device_count=lambda: devices,
        memory_reserved=lambda d: reserved["now"], max_memory_reserved=lambda d: reserved["peak"],
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))


def test_memory_another_program_gives_back_does_not_shrink_what_is_beside(config, store, monkeypatch):
    """Another program held 2 000 when the slice began and left while it ran:
    the card then falls by less than the slice's reserve, which says nothing
    about what the slice holds beside the reserve (before, the gap went to
    0 for good, and a small overrun was no longer learned)."""
    from songe.sleep import measurement

    free, reserved = [8_000], {"now": 3_000, "peak": 3_000}
    fake_torch_cards(monkeypatch, free, reserved)
    share = measurement.DeviceShare(None, config, store)
    free[0] = 4_500  # ours: 3 000 reserved and 500 beside it
    share.sample()
    assert share.peak() == 3_500
    free[0] = 6_500  # the other program leaves
    share.sample()
    assert share.peak() == 3_500


def test_a_slice_claims_nothing_unless_one_card_is_both_watched_and_seen_by_torch(config, store, monkeypatch):
    """With two cards a card's fall and a reserve do not pair up: the stop is
    then learned as before, from the cards alone."""
    from songe.sleep import measurement

    reserved = {"now": 3_000, "peak": 3_000}
    for free, devices in (([10_000, 10_000], 2), ([10_000], 2), ([10_000, 10_000], 1)):
        fake_torch_cards(monkeypatch, list(free), reserved, devices)
        share = measurement.DeviceShare(None, config, store)
        share.sample(final=True)
        assert share.peak() is None
    assert store.get("slice_device_peak") is None


def test_a_held_size_is_retried_at_most_twice(store, monkeypatch):
    """Live run: a held 0.8B size was retried every time memory freed and
    stopped again, so training never started."""
    from songe.sleep import calibration_state

    probe = {"sequence": 7424, "kind": "sequence"}
    saved = {
        "progress": {"completion_reason": "held"},
        "held": [probe | {"needed_bytes": 10 * 10**9}],
    }
    store.set("calibration", saved)
    from songe.platform import Memory

    free = Memory(64 * 10**9, 40 * 10**9, "normal")
    monkeypatch.setattr(
        "songe.platform.current", lambda: SimpleNamespace(memory=lambda: free)
    )
    assert calibration_state.memory_freed(store)
    saved["held_retries"] = {calibration_state.held_key(probe): 3}
    store.set("calibration", saved)
    assert not calibration_state.memory_freed(store)


def test_a_size_held_before_anything_can_train_is_a_wait_not_the_end(config, store, measured, monkeypatch):
    """24 GB Mac, a 4B in bf16, 13.3 GB free: 256 tokens fit, the length that
    holds a whole answer needs 13.7 GB. Measuring was marked done with nothing
    that can train, and opened again only with 16.5 GB free: 14 to 16 GB were
    free for the rest of the night, and nothing trained."""
    from songe.memory import MEMORY_EXIT
    from songe.sleep.calibration_state import can_train

    backend, machine = measured
    loads = []
    load = backend.__init__
    monkeypatch.setattr(backend, "__init__", lambda self, *a: loads.append(1) or load(self, *a))
    config.calibration_available = False
    config.response_tokens, config.max_sequence = 512, 8192
    config.save(store.root)
    store.sync_steps([step(400)])
    store.set("calibration", {})
    backend.capacity = 300
    calibrate._calibrate(config, store.root, (256, 512, 1024))
    saved = store.get("calibration")
    whole = saved["minimum_sequence"] + 512 - 1
    assert saved["rows"] and not can_train(config, saved)
    # Not more than this machine has: the guard stopped it beside other apps.
    backend.capacity, saved["capacity_limits"] = None, []
    probe = {"sequence": whole, "response_tokens": 512, "token_chunk": 1, "accumulation": 4}
    stop(saved, probe | {"kind": "sequence", "phase": "train"}, 11.3, 13.3, 2.0, "memory_margin")
    calibrate.record_capacity_stop(store, saved)
    saved = store.get("calibration")
    assert [h["needed_bytes"] for h in saved["held"]] == [int(11.3 * GB)]
    assert saved["progress"]["complete"] is False
    loads.clear()
    for free, code in ((13.3, MEMORY_EXIT), (13.6, MEMORY_EXIT), (13.8, 0)):
        machine.memory = lambda free=free: Memory(24 * GB, int(free * GB))
        assert needs_growth(config, store)
        assert measuring_child(store, monkeypatch) == code
        assert len(loads) == (code == 0)  # a try that waits loads nothing
    assert can_train(config, store.get("calibration"))


def test_a_one_off_critical_boundary_expires_while_a_held_size_waits(
    store, monkeypatch
):
    """Live (RTX PRO 6000, 188 GB): one PSI spike made a sample critical at
    139.3 GB free. The boundary asked 139.4 GB free beside a held 6.2 GB
    size; with 145.5 GB free the Dream waited 1 h 42 min, nothing sampled
    memory again, and it was cleared by hand."""
    from songe.platform import Memory
    from songe.sleep import calibration_state
    from songe.sleep.sizing import PressureHistory

    GB = 10**9
    total = 188 * GB
    history = PressureHistory()
    history.observe(Memory(total, int(139.35 * GB), "normal"))
    history.observe(Memory(total, int(139.29 * GB), "critical"))
    store.set("memory_pressure_history", history.data)
    probe = {"sequence": 164, "kind": "sequence"}
    store.set(
        "calibration",
        {
            "progress": {"completion_reason": "held"},
            "held": [probe | {"needed_bytes": int(6.19 * GB)}],
        },
    )
    free = Memory(total, int(145.5 * GB), "normal")
    monkeypatch.setattr(
        "songe.platform.current", lambda: SimpleNamespace(memory=lambda: free)
    )
    checks = [calibration_state.memory_freed(store) for _ in range(3)]
    assert checks[0] is False and checks[-1] is True
    # A boundary seen in more critical samples needs more normal re-checks.
    history = PressureHistory()
    history.observe(Memory(total, int(139.35 * GB), "normal"))
    for available in (139.29, 139.2, 139.1):
        history.observe(Memory(total, int(available * GB), "critical"))
    store.set("memory_pressure_history", history.data)
    assert not any(calibration_state.memory_freed(store) for _ in range(2))


def test_the_scheduler_reads_boundaries_the_worker_learned(config, store):
    """The scheduler kept a copy from start: it never saw a boundary the
    calibration child stored, and its next sample wrote over it."""
    from songe import schedule
    from songe.platform import Memory
    from songe.sleep.sizing import PressureHistory

    scheduler = schedule.ModelScheduler(config, store, SimpleNamespace())
    learned = PressureHistory()
    learned.observe(Memory(100, 60, "normal"))
    learned.observe(Memory(100, 40, "critical"))
    store.set("memory_pressure_history", learned.data)
    assert scheduler.pressure_history.margin_for(Memory(100, 90)) == 60
    scheduler.observe_memory(Memory(100, 30, "critical"))
    boundary = store.get("memory_pressure_history")["critical_boundary"]
    assert boundary["warning_samples"] == 2


def test_measuring_text_follows_the_teacher_once_the_window_is_covered():
    """Live: 'Measuring · 8192 of 6833 tokens · first time only' while only the
    teacher envelope was still growing after new longer conversations."""
    from songe.sleep.calibration_state import measurement_text, measuring_tokens

    progress = {
        "measured_sequence": 8192,
        "target_sequence": 6833,
        "teacher_measured_sequence": 7212,
        "teacher_target_sequence": 13673,
    }
    assert measuring_tokens(progress) == (7212, 13673, True)
    assert measurement_text(progress) == (
        "measuring training size · 7212 of ~13673 tokens · longer contexts"
    )
    done = progress | {"teacher_measured_sequence": 13673}
    assert measuring_tokens(done) == (6833, 6833, False)
    first = {"measured_sequence": 256, "target_sequence": 2048}
    assert measurement_text(first) == "measuring training size · 256 of ~2048 tokens"


def test_measuring_covers_the_practice_scenes_a_dream_trains_on(config, store):
    """Live (RTX 5090, a chat client without tools): measuring read only the
    recorded conversations (teacher up to 219 tokens). The practice scenes a
    Deep Dream trains on needed 278 to 305, so every slice deferred all of
    them and the Dream never finished."""
    import json

    from songe.sleep.calibration_state import (
        revisions_key,
        sample_revisions,
        smallest_pending,
    )
    from songe.sleep.prompts import practice_messages

    store.sync_steps([step(200, 1)])
    with store.connect() as db:
        for i in range(3):
            row = {
                "id": f"sig{i}#v1",
                "signal_id": f"sig{i}",
                "messages": [
                    {"role": "system", "content": "s" * 400},
                    {"role": "user", "content": f"scene {i}"},
                ],
                "tools": [],
                "teacher_note": "Note from an earlier, different task.",
            }
            db.execute(
                'INSERT INTO practice(id,model_id,signal_id,payload,kept,"drop",created)'
                " VALUES (?,?,?,?,1,NULL,0)",
                (row["id"], store.model_id, row["signal_id"], json.dumps(row)),
            )
    # Real steps only where real steps are trained on.
    assert [s["id"] for s in measure_pool(config, store, Tokenizer())[0]] == ["sample-1"]
    # Under dreams, before any training slice has marked the store.
    dreams = replace(config, learning="dreams")
    samples, _, key = measure_pool(dreams, store, Tokenizer())
    lengths = {s["id"]: s["teacher_sequence"] for s in samples}
    assert set(lengths) == {"sample-1"} | {f"practice:sig{i}#v1" for i in range(3)}
    # Its teacher has the note at the end of the scene's system prompt.
    asked = practice_messages(row["messages"], row["teacher_note"])[0]["content"]
    assert 400 < len(asked) and lengths["practice:sig0#v1"] == 38 + len(asked) + dreams.response_tokens
    assert lengths["practice:sig0#v1"] > lengths["sample-1"]
    # The check that runs on every refresh counts the same pool without
    # decoding it; a different key would ask for measuring again, for ever.
    assert key == revisions_key(sample_revisions(store, dreams))
    # The scheduler can now see that nothing pending fits a small slice,
    # instead of loading the model to find out.
    assert smallest_pending(dreams, {"samples": samples}, store) == lengths["practice:sig0#v1"]


def test_a_teacher_length_the_ladder_jumped_over_is_measured_when_asked(
    config, store, measured
):
    """#140: measuring doubled the teacher length to the longest example
    (13,179) past the length the examples need (about 8,600). With a guard
    correction that row no longer fit beside the user's server, every example
    was deferred on every slice, and nothing measured again."""
    from songe.sleep import calibration_state
    from songe.sleep.calibration_state import ask_for_teacher, needs_growth

    backend, _ = measured
    original = calibration_state.measure_pool

    def long_teacher(*args, **kwargs):
        samples, target, pool = original(*args, **kwargs)
        return [s | {"teacher_sequence": 13179} for s in samples], target, pool

    calibration_state.measure_pool = long_teacher
    try:
        calibrate._calibrate(config, store.root, (256,))
        saved = store.get("calibration")
        assert saved["progress"]["complete"] and not needs_growth(config, store)
        lengths = [r["teacher_sequence"] for r in saved["teacher_rows"]]
        assert 13179 in lengths and 10000 not in lengths
        # The scheduler asks for the length the deferred examples need.
        asked = ask_for_teacher(saved, 10000)
        assert asked["progress"]["complete"] is False
        store.set("calibration", asked)
        assert needs_growth(config, store)
        backend.teachers.clear()
        calibrate._calibrate(Config.load(store.root), store.root, (256,))
        saved = store.get("calibration")
        # Only the asked length is measured, and measuring is complete again.
        assert backend.teachers == [10000]
        assert 10000 in [r["teacher_sequence"] for r in saved["teacher_rows"]]
        assert saved["progress"]["complete"] and not needs_growth(config, store)
        # Measured once: asking again (or for a length within a tenth) does
        # not measure again; the scheduler then stops with a note instead.
        assert ask_for_teacher(saved, 10000) is None
        assert ask_for_teacher(saved, 9500) is None
        assert ask_for_teacher(saved, 5000) is not None  # 3600 and 7200 are far
    finally:
        calibration_state.measure_pool = original


def test_a_deferred_teacher_names_what_the_graphics_card_lacks():
    """#140, case 1: the 13,179-token teacher measured 17.63 GB; a guard stop
    raised the correction to 1.171 (20.64 GB), with 20.23 GB of the card free
    beside the user's server."""
    from songe.sleep.sizing import teacher_card_shortfall

    gb = 10**9
    calibration = {
        "device_peak_correction": 1.171,
        "teacher_rows": [
            {"teacher_sequence": 13179, "host_peak_bytes": 4 * gb,
             "device_peak_bytes": int(17.63 * gb)},
        ],
    }
    card = SimpleNamespace(name="RTX 5090", memory_free=int(20.23 * gb))
    sample = SimpleNamespace(vram=[card])
    short = teacher_card_shortfall(calibration, sample, 8613)
    assert 0.39 * gb < short < 0.43 * gb
    assert teacher_card_shortfall(calibration, SimpleNamespace(vram=[]), 8613) is None
    assert teacher_card_shortfall(calibration, sample, 14000) is None


def test_an_asked_teacher_length_keeps_measuring_open_at_the_memory_limit(config):
    """Measuring that stopped at the window's memory limit is complete, but a
    teacher length asked for must still be measured; else the scheduler would
    ask again on every tick and measuring would return at once."""
    rows = [
        r | {"sequence": 900, "response_tokens": config.response_tokens}
        for r in original_rows()
    ]
    limit = rows[0] | {"sequence": 960, "host_peak_bytes": 30 * GB}
    saved = {"rows": rows, "capacity_limits": [limit], "teacher_rows": [
        {"teacher_sequence": 13179, "host_peak_bytes": 8 * GB, "device_peak_bytes": 0}]}
    assert progress(config, saved, 4096, "pool")["completion_reason"] == "memory"
    saved["teacher_wanted"] = [8613]
    assert not progress(config, saved, 4096, "pool")["complete"]
    saved["teacher_rows"].append(
        {"teacher_sequence": 8613, "host_peak_bytes": 6 * GB, "device_peak_bytes": 0})
    assert progress(config, saved, 4096, "pool")["complete"]


def test_one_measurement_covers_every_deferred_example_in_the_gap(config):
    """#140 review: asking for the shortest deferred length admitted one
    example per measuring run. Ask for the longest one below the measured
    row that does not fit; if that does not fit either, bisect."""
    from songe.sleep.calibration_state import teacher_to_ask, teacher_wanted

    def row(length):
        return {"teacher_sequence": length, "host_peak_bytes": 1, "device_peak_bytes": 1}

    samples = [
        {"id": f"s{i}", "revision": "r", "required_sequence": 4000, "teacher_sequence": t}
        for i, t in enumerate((5000, 6000, 8000, 8613, 9400, 12500, 14000))
    ]
    saved = {"samples": samples, "teacher_rows": [row(13179)]}
    sizing = {"max_teacher_sequence": 4500}
    asked = teacher_to_ask(config, saved, None, sizing)
    # 14000 is above the measured 13179, which does not fit, and 12500 is
    # within a tenth of it: the longest length worth measuring is 9400.
    assert teacher_wanted(asked) == [9400]
    # Measured, and 9400 does not fit either: the middle of the rest.
    asked["teacher_rows"].append(row(9400))
    again = teacher_to_ask(config, asked, None, sizing)
    assert teacher_wanted(again) == [6000]
    # Close to what does not fit, or already fitting: nothing to measure.
    assert teacher_to_ask(config, saved, None, {"max_teacher_sequence": 20000}) is None
    near = {"samples": samples[3:5], "teacher_rows": [row(9400)]}
    assert teacher_to_ask(config, near, None, {"max_teacher_sequence": 8000}) is None


def test_a_teacher_that_fails_to_measure_is_not_asked_forever(config):
    """#140 review: a requested teacher whose measuring fails (the card is
    full) recorded nothing, so measuring stayed open and the model never
    trained. After two tries the length is no longer asked."""
    from songe.sleep.calibration_state import ask_for_teacher, teacher_wanted

    saved = ask_for_teacher({"progress": {"complete": True}}, 9000)
    assert teacher_wanted(saved) == [9000]
    saved["teacher_tries"] = {"9000": 1}
    assert teacher_wanted(saved) == [9000]
    saved["teacher_tries"] = {"9000": 2}
    assert teacher_wanted(saved) == [] and ask_for_teacher(saved, 9000) is None
    # A length beyond the whole machine's limit is never measured.
    limited = {"teacher_limits": [{"teacher_sequence": 8000}]}
    assert ask_for_teacher(limited, 9000) is None


def test_the_unload_wait_asks_for_the_missing_teacher_measurement(
    config, store, measured, monkeypatch
):
    """#140 review: when training needs the agent's model unloaded, the wait
    for memory came first and returned before the ask, so the same deadlock
    stayed on smaller cards."""
    from songe.sleep import sizing as sizing_module
    from songe.sleep.calibration_state import teacher_wanted

    _, machine = measured
    saved = store.get("calibration")
    saved["samples"] = [
        {"id": "s1", "revision": "r", "required_sequence": 4000, "teacher_sequence": 8613}
    ]
    saved["teacher_rows"] = [
        {"teacher_sequence": 13179, "host_peak_bytes": 1, "device_peak_bytes": 1}
    ]
    store.set("calibration", saved)
    monkeypatch.setattr(
        sizing_module, "choose_size", lambda *a: {"max_teacher_sequence": 7227}
    )
    monkeypatch.setattr(schedule, "after_unload", lambda before, reclaimable: before)
    monkeypatch.setattr(
        "songe.sleep.calibration_state.pending_keys", lambda store, config=None: None
    )
    scheduler = schedule.Scheduler(config, store, SimpleNamespace(), machine)
    wait = scheduler.memory_wait(config, store, Snapshot(24 * GB, 20 * GB), 0)
    assert wait == "Measuring memory for longer conversations"
    assert teacher_wanted(store.get("calibration")) == [8613]
    assert scheduler.last_fit is None


def test_a_length_that_failed_every_try_is_a_ceiling_to_bisect_below(config):
    """#140 re-review: a failed measurement adds no row, so the same longest
    length was asked again, its tries ran out and nothing shorter was tried.
    Only a failure or a guard stop counts a try, not an interruption."""
    from songe.sleep.calibrate import count_teacher_try
    from songe.sleep.calibration_state import teacher_to_ask, teacher_wanted

    samples = [
        {"id": f"s{i}", "revision": "r", "required_sequence": 4000, "teacher_sequence": t}
        for i, t in enumerate((5000, 6000, 8000, 9400))
    ]
    saved = {"samples": samples, "teacher_rows": [
        {"teacher_sequence": 13179, "host_peak_bytes": 1, "device_peak_bytes": 1}]}
    sizing = {"max_teacher_sequence": 4500}
    asked = teacher_to_ask(config, saved, None, sizing)
    assert teacher_wanted(asked) == [9400]
    # Measuring a window size is not a try of the asked teacher.
    asked["in_progress"] = {"sequence": 4096, "kind": "sequence"}
    assert not count_teacher_try(asked)
    asked["in_progress"] = {"teacher_sequence": 9400, "kind": "teacher"}
    assert count_teacher_try(asked) and count_teacher_try(asked)
    assert teacher_wanted(asked) == []
    # 9400 does not fit either: bisect below it.
    again = teacher_to_ask(config, asked, None, sizing)
    assert teacher_wanted(again) == [6000]


def test_a_size_held_for_memory_is_not_a_capability_error(config, store, measured):
    """Live (M5 Pro 24 GB, qwen3:4b on Ollama, MLX): measuring was stopped while
    training its smallest size (13 tokens), so that size was held until
    10.7 GB was free. The next try measured nothing and raised "max_sequence
    cannot fit this tokenizer's prompts", a ValueError the child keeps as the
    model's capability error; the same one on the try after marks the model
    unsupported for good, for want of free memory."""
    calibrate._calibrate(config, store.root, (256,))
    smallest = min(store.get("calibration")["rows"], key=lambda r: r["sequence"])
    saved = store.get("calibration")
    saved["rows"] = []
    saved.pop("budget", None)
    saved["held"] = [
        {k: smallest[k] for k in ("sequence", "response_tokens", "token_chunk", "accumulation")}
        | {"kind": "sequence", "needed_bytes": 10**15}
    ]
    store.set("calibration", saved)

    with pytest.raises(Exception) as caught:
        calibrate._calibrate(config, store.root, (256,))

    assert not isinstance(caught.value, ValueError)
    assert "memory" in str(caught.value)


class Card:
    """A graphics card of 12 GB: the sizes on it, what each takes, and what it
    leaves behind until it is given back (release_cached_device_memory)."""

    def __init__(self, measured, monkeypatch, *, full_at=10**9, keeps=0.0, how="error"):
        from songe.platform import Accel

        self.backend, self.machine = measured
        self.full_at, self.keeps, self.how = full_at, keeps, how
        self.other, self.left, self.tried, self.loads = 1.0, 0.0, [], 0
        self.machine.accelerators = lambda: [
            Accel("cuda", "gpu", 12 * GB, int((12 - self.other - self.left) * GB), "GPU-1")
        ]
        card, load, train = self, self.backend.__init__, self.backend.train

        def loaded(backend, *args):
            card.left, card.loads = 0.0, card.loads + 1
            load(backend, *args)

        def trained(backend, *args):
            size = backend.config.max_sequence, backend.config.response_tokens
            card.tried.append(size)
            if size[0] > card.full_at and size[1] > 1:
                card.full()
            card.left += card.keeps
            return train(backend, *args)

        monkeypatch.setattr(self.backend, "__init__", loaded)
        monkeypatch.setattr(self.backend, "train", trained)
        monkeypatch.setattr(self.backend, "peak_memory", lambda backend: GB)


    def full(self):
        if self.how == "guard":
            raise KeyboardInterrupt  # the guard ends the process
        raise type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory. Tried to allocate 1.48 GiB")

    def run(self, store, monkeypatch):
        """One measuring run as the scheduler starts and ends it; how it ended."""
        import sys

        from songe.memory import (
            MemoryPressure,
            TrainingPlatform,
            record_memory_stop,
            snapshot,
            stopped_sample,
        )

        monkeypatch.setattr(sys, "argv", ["calibrate", "--child", "--data-dir", str(store.root)])
        self.tried.clear()
        self.left = 0.0  # the last run's process is gone
        before = snapshot(TrainingPlatform(self.machine, Config.load(store.root)))
        try:
            calibrate.main()
        except KeyboardInterrupt:
            stop = stopped_sample(before, "device_exhausted", baseline=before, tree_rss_bytes=3 * GB)
            record_memory_stop(store, stop, calibration=True)
            return "memory"
        except MemoryPressure:
            return "memory"
        except RuntimeError:
            return "error"
        return "done"


@pytest.mark.parametrize("how", ["error", "guard"])
def test_a_size_the_graphics_card_cannot_hold_does_not_stop_the_training(config, store, measured, monkeypatch, how):
    """A conversation too long for the card: the size that filled it was tried
    again in every idle gap (stopped by the guard) or after ever longer waits
    (as an error), the model loaded for it each time, and nothing trained. It
    is left alone now, and the longest size that fits is found."""
    card = Card(measured, monkeypatch, full_at=600, how=how)
    ends = []
    while needs_growth(Config.load(store.root), store) and len(ends) < 8:
        ends.append(card.run(store, monkeypatch))
    saved = store.get("calibration")
    assert ends == ["memory"] * (len(ends) - 1) + ["done"] and len(ends) == 4  # 900, 706, 609, then 560 fits
    assert saved["progress"]["complete"] and saved["progress"]["completion_reason"] == "held"
    assert store.get("child_error") is None
    sample = Snapshot(24 * GB, 20 * GB, vram=tuple(card.machine.accelerators()))
    chosen = choose_size(Config.load(store.root), saved, sample, {})
    assert 560 <= chosen["max_sequence"] < 609  # though every peak measured would have let 900 in
    assert not store.get("unfit_samples")  # it may fit another day

    # Nothing else is tried while the card has no more free, however much
    # system memory is; with clearly more free (a game has ended), it is.
    held = min(h["sequence"] for h in saved["held"])
    card.tried.clear()
    store.sync_steps([step(index=2)])
    assert needs_growth(config, store) and card.run(store, monkeypatch) == "done"
    assert not [size for size in card.tried if size[0] >= held]
    card.other, card.full_at = -2.0, 10**9
    store.sync_steps([step(index=3)])
    assert card.run(store, monkeypatch) == "done" and (900, 128) in card.tried


def test_a_size_that_met_what_others_left_on_the_card_is_tried_once_more(config, store, measured, monkeypatch):
    """What earlier sizes of a run leave on the card is not this size's: only
    one that had the card to itself is left alone."""
    card = Card(measured, monkeypatch, full_at=600, keeps=0.5)
    monkeypatch.setattr(calibrate, "release_cached_device_memory", lambda: None)  # it does not come back
    assert card.run(store, monkeypatch) == "memory"
    [first] = store.get("calibration")["held"]
    assert first["sequence"] == 900 and not first["alone"]
    assert needs_growth(config, store)
    assert card.run(store, monkeypatch) == "memory"
    assert card.tried == [(900, 128)]  # first thing in the new process
    [again] = store.get("calibration")["held"]
    assert again["sequence"] == 900 and again["alone"]
    assert card.run(store, monkeypatch) == "memory"
    assert (900, 128) not in card.tried


def test_a_size_held_by_the_card_is_tried_again_after_a_day(monkeypatch):
    """A game may have filled the card while it was measured: what is free
    later never shows that."""
    from songe.platform import Accel

    size = {"sequence": 900, "kind": "sequence", "needed_bytes": 3 * GB, "card_free_bytes": 11 * GB, "alone": True}

    def left_alone(free, hours=1, **other):
        sample = Snapshot(32 * GB, 20 * GB, vram=(Accel("cuda", "gpu", 12 * GB, int(free * GB)),))
        at = calibration_state.time.time() - hours * 3600
        return calibration_state.still_held(size | {"at": at} | other, sample, GB)

    assert left_alone(11) and left_alone(5) and left_alone(12)
    assert not left_alone(12.2)  # clearly more than when it did not fit
    assert not left_alone(11, hours=25)
    assert not left_alone(11, alone=False)
    # One held for system memory is judged by that, as before.
    del size["card_free_bytes"]
    assert not left_alone(1) and left_alone(1, needed_bytes=20 * GB)


async def test_a_size_stopped_by_a_game_waits_for_what_the_card_has_now(config, store, monkeypatch):
    """A game came onto the card while a size was measured. Held with the 11 GB
    free before that run, the size waited for more than the card ever has, also
    when the game had left: the model trained at a smaller one for a day."""
    import time

    scheduler = schedule.Scheduler(config, store, SimpleNamespace(), SimpleNamespace())
    monkeypatch.setattr(schedule.asyncio, "sleep", AsyncMock())
    scheduler.calibration_started = started = time.time()
    size = {"kind": "sequence", "needed_bytes": 3 * GB, "card_free_bytes": 11 * GB, "alone": True}
    earlier, new = size | {"sequence": 2048, "at": started - 60}, size | {"sequence": 900, "at": started + 60}

    async def settled(*free):
        store.set("calibration", {"held": [earlier, new]})
        monkeypatch.setattr(scheduler, "cards_free", lambda: list(free))
        await scheduler.settle_held()
        return [h["card_free_bytes"] // GB for h in store.get("calibration")["held"]]

    assert await settled(5 * GB) == [11, 5]  # the game is still there
    assert await settled(11.5 * GB) == [11, 11]  # nothing else was on the card
    assert await settled() == [11, 11]  # the card cannot be read


def test_a_size_stopped_by_a_game_is_tried_once_the_served_model_is_put_away(store, monkeypatch):
    """The game has left, and Songe's own server has loaded its model in the
    room: the card never shows the size more free than it had. It does while
    that model is put away for a night."""
    from songe.platform import Accel

    size = {"sequence": 900, "kind": "sequence", "needed_bytes": 3 * GB, "card_free_bytes": 5 * GB,
            "alone": True, "at": calibration_state.time.time()}
    memory = {"sequence": 2048, "kind": "sequence", "needed_bytes": 30 * GB, "alone": True}
    store.set("calibration", {"held": [size, memory]})

    def read(free):
        sample = Snapshot(32 * GB, 20 * GB, vram=(Accel("cuda", "gpu", 12 * GB, int(free * GB)),))
        calibration_state.release_held(store, sample)
        held = store.get("calibration")["held"]
        return [h["alone"] for h in held], calibration_state.still_held(held[0], sample, GB)

    assert read(5.2) == ([True, True], True)
    assert read(11) == ([False, True], False)
    assert read(5.2) == ([False, True], False)  # also with the model served again


def test_the_sizes_a_card_has_no_room_for_are_over_together():
    """Each ended a day after it was held: the model was loaded for one that
    the next smaller one still held."""
    size = {"kind": "sequence", "response_tokens": 512, "needed_bytes": 3 * GB, "alone": True}
    saved = {}
    calibrate.hold(saved, size | {"sequence": 4096, "needed_bytes": 20 * GB, "at": 1})  # for system memory
    calibrate.hold(saved, size | {"sequence": 2048, "card_free_bytes": 11 * GB, "at": 2})
    calibrate.hold(saved, size | {"sequence": 1024, "card_free_bytes": 11 * GB, "at": 3})
    assert [(h["sequence"], h["at"]) for h in saved["held"]] == [(4096, 1), (2048, 3), (1024, 3)]


def test_what_a_size_leaves_on_the_card_is_not_counted_for_the_next(config, store, measured, monkeypatch):
    """Live (RTX 5070 Ti, qwen3:4b in 4-bit): the card's peak grew with each
    size of a run, 6.5 to 9.5 GB over eight of them, and one of them measured
    by a fresh process took 7.9."""
    card = Card(measured, monkeypatch, keeps=1.5)
    monkeypatch.setattr(calibrate, "release_cached_device_memory", lambda: setattr(card, "left", 0.0))
    assert card.run(store, monkeypatch) == "done"
    rows = [r for r in store.get("calibration")["rows"] if r.get("teacher_sequence")]
    assert len(rows) > 5 and {r["device_peak_bytes"] for r in rows} == {int(1.5 * GB)}


def test_a_card_too_full_for_the_smallest_size_is_still_an_error_that_says_so(config, store, measured, monkeypatch):
    from songe.wording import DEVICE_FULL

    card = Card(measured, monkeypatch)
    store.set("calibration", {})
    monkeypatch.setattr(card.backend, "train", lambda *a: card.full())
    assert card.run(store, monkeypatch) == "error"
    assert store.get("child_error") == DEVICE_FULL and not store.get("calibration").get("held")


@pytest.mark.parametrize("how", ["error", "guard"])
def test_a_game_on_the_card_before_anything_can_train_does_not_cost_a_day(config, store, measured, monkeypatch, how):
    """A game holds the card for a few minutes while the first size with a whole
    answer in it is measured. Held, that size waited for more than the whole
    card, and nothing could train for a day. There is no smaller size to go on
    with yet, so it is tried again as any other error."""
    card = Card(measured, monkeypatch, full_at=0, how=how)
    store.set("calibration", {})
    assert card.run(store, monkeypatch) == ("error" if how == "error" else "memory")
    saved = store.get("calibration")
    assert card.tried[-1][1] > 1 and saved["rows"] and not saved.get("held")
    assert not calibration_state.can_train(config, saved)
    card.full_at = 10**9  # the game has ended
    assert needs_growth(config, store) and card.run(store, monkeypatch) == "done"
    assert calibration_state.can_train(config, store.get("calibration"))


def test_a_model_that_does_not_fit_the_card_is_no_size_that_failed(config, store, measured, monkeypatch):
    """The agent came back while a size was measured (it stays in progress), and
    then a program filled the card: the model was loaded again every two
    minutes, with nothing said, because its error counted as that size's."""
    from songe.wording import DEVICE_FULL

    card = Card(measured, monkeypatch, full_at=600)
    assert card.run(store, monkeypatch) == "memory"  # something is measured, 900 does not fit
    saved = store.get("calibration")
    size = {k: saved["held"][0][k] for k in ("sequence", "response_tokens", "token_chunk", "accumulation")}
    store.set("calibration", saved | {"in_progress": size | {"kind": "sequence", "phase": "train", "alone": True}})
    monkeypatch.setattr(card.backend, "__init__", lambda *a: card.full())
    held = saved["held"]
    assert card.run(store, monkeypatch) == "error"
    assert store.get("child_error") == DEVICE_FULL
    assert store.get("calibration")["held"] == held and not store.get("calibration")["progress"]["complete"]


def test_a_night_trains_at_the_size_it_was_started_with(config, store, measured, monkeypatch):
    """The scheduler saw no more memory free than when the size was held, put the
    served model away and started training; that asked again, saw the memory
    the served model had given back, and ended to have the size measured:
    47 times in a day, with nothing trained and nothing measured."""
    config.calibration_available = True
    card = Card(measured, monkeypatch, full_at=600)
    while needs_growth(Config.load(store.root), store):
        card.run(store, monkeypatch)
    card.other = -2.0  # the served model is off the card now
    calibration_state._CARD_READ.clear()
    assert needs_growth(config, store) and not needs_growth(config, store, freed=False)
    monkeypatch.setattr(worker, "preview", lambda *a: ({"reason": "Ready"}, [step()], []))
    result = worker.run(config, store, sizing={"max_sequence": 256, "max_teacher_sequence": 256})
    assert "growth" not in result["reason"] and "deferred" in result["reason"]  # what stops this small size


def test_the_card_is_read_once_for_many_looks_at_the_page(config, monkeypatch):
    """Reading an AMD card starts a program; the open page asks every 1.5 s."""
    from songe import memory, platform

    reads, now = [], [1000.0]
    monkeypatch.setattr(platform, "current", lambda: SimpleNamespace())
    monkeypatch.setattr(memory, "TrainingPlatform", lambda *a: None)
    monkeypatch.setattr(memory, "snapshot", lambda *a: reads.append(1) or Snapshot(32 * GB, 20 * GB))
    monkeypatch.setattr(calibration_state.time, "monotonic", lambda: now[0])
    calibration_state._CARD_READ.clear()
    held = [{"sequence": 900, "kind": "sequence", "card_free_bytes": 11 * GB, "needed_bytes": 0, "alone": True, "at": 0}]
    answers = [calibration_state.card_freed(config, held) for _ in range(20)]
    assert answers == [True] * 20 and len(reads) == 1  # held since 1970: a day has passed
    now[0] += calibration_state.CARD_READ_SECONDS
    assert calibration_state.card_freed(config, held) and len(reads) == 2


def test_the_card_is_read_once_for_each_model_whatever_their_number(config, monkeypatch):
    """Models ask in turn at each look at the page and each tick, and the
    reading of one answered nothing for the next: on an AMD card that was a
    program started per model, per look, for as long as the sizes were held."""
    from songe import memory, platform

    reads, now = [], [1000.0]
    monkeypatch.setattr(platform, "current", lambda: SimpleNamespace())
    monkeypatch.setattr(memory, "TrainingPlatform", lambda *a: None)
    monkeypatch.setattr(memory, "snapshot", lambda *a: reads.append(1) or Snapshot(32 * GB, 20 * GB))
    monkeypatch.setattr(calibration_state.time, "monotonic", lambda: now[0])
    calibration_state._CARD_READ.clear()
    held = [{"sequence": 900, "kind": "sequence", "card_free_bytes": 11 * GB, "needed_bytes": 0, "alone": True, "at": 0}]
    models = [replace(config, model=f"{config.model}-{n}") for n in range(3)]
    for _ in range(20):
        assert all(calibration_state.card_freed(model, held) for model in models)
    assert len(reads) == 3
    now[0] += calibration_state.CARD_READ_SECONDS
    assert all(calibration_state.card_freed(model, held) for model in models) and len(reads) == 6


def test_a_size_that_fills_a_machine_whose_card_is_its_memory_is_held(config, store, measured):
    """GB10 / DGX Spark: what a size puts on the card is gone from the system's
    free memory and not in the process's own count, so the size was taken for
    another program's fault and tried in every idle gap (522 times in a
    simulated day), and nothing trained."""
    calibrate._calibrate(config, store.root, (256,))
    for cards, held in (([], False), ([{"memory_total": 25.8 * GB, "memory_free": 3.5 * GB}], True)):
        saved = store.get("calibration")
        stop(saved, PROBE | {"kind": "sequence", "phase": "train"}, 2.0, rule="memory_margin")
        saved["memory_stop"]["stop_reason"]["observed"]["vram"] = cards
        calibrate.record_capacity_stop(store, saved)
        assert any(h["sequence"] == 4169 for h in store.get("calibration").get("held", [])) is held


def test_a_held_smallest_size_waits_without_loading_the_model(
    config, store, measured, monkeypatch
):
    """Live (M5 Pro 24 GB, qwen3:4b on Ollama, MLX), with the smallest size held
    for 10.7 GB: each retry loaded the 8 GB model only to find nothing left to
    measure. From 06:57 to 13:39 that was 22 loads; 6 were stopped by the memory
    guard while loading, 3 at critical pressure, and each such stop reset the
    retry backoff to 5 minutes."""
    backend, _ = measured
    loads = []
    load = backend.__init__
    monkeypatch.setattr(
        backend, "__init__", lambda self, *a: loads.append(1) or load(self, *a)
    )
    calibrate._calibrate(config, store.root, (256,))
    saved = store.get("calibration")
    smallest = min(saved["rows"], key=lambda r: r["sequence"])
    dims = ("sequence", "response_tokens", "token_chunk", "accumulation")

    def hold(sequence):
        saved["rows"] = []
        saved.pop("budget", None)
        saved["held"] = [
            {k: smallest[k] for k in dims}
            | {"sequence": sequence, "kind": "sequence", "needed_bytes": 10**15}
        ]
        store.set("calibration", saved)
        loads.clear()

    hold(smallest["sequence"])
    with pytest.raises(RuntimeError, match="measuring waits for .* GB of free memory"):
        calibrate._calibrate(config, store.root, (256,))
    assert loads == []

    # A larger size held: the sizes below it are still measured.
    hold(smallest["sequence"] + 512)
    calibrate._calibrate(config, store.root, (256,))
    assert loads == [1]
    assert store.get("calibration")["rows"]

    # Saved before the smallest prompt was kept: found after loading, as before.
    saved.pop("minimum_sequence", None)
    hold(smallest["sequence"])
    with pytest.raises(RuntimeError, match="measuring waits"):
        calibrate._calibrate(config, store.root, (256,))
    assert loads == [1]


def test_a_try_stopped_while_loading_waits_for_that_memory(
    config, store, measured, monkeypatch
):
    """Live (M5 Pro 24 GB, qwen3:4b on Ollama, MLX bf16), with about 9 GB free:
    the memory guard stopped three measuring tries in four minutes while they
    loaded the 8 GB model, two at critical pressure. A stop while loading held
    nothing, so each next try, a minute or two later, loaded the same model
    with no more memory free."""
    backend, _ = measured
    loads = []
    load = backend.__init__
    monkeypatch.setattr(
        backend, "__init__", lambda self, *a: loads.append(1) or load(self, *a)
    )
    calibrate._calibrate(config, store.root, (256,))

    def stopped_loading(own_gb):
        saved = store.get("calibration")
        saved["rows"] = []
        saved.pop("budget", None)
        stop(saved, None, own_gb)  # 12.9 GB free before, 3.5 GB at the stop
        saved["loading"] = True
        store.set("calibration", saved)
        calibrate.record_capacity_stop(store, saved)
        loads.clear()
        return store.get("calibration")

    # The load reached more than this machine has free (20 GB): it waits.
    assert stopped_loading(21.0)["load_stopped_bytes"] == 21 * 10**9
    with pytest.raises(RuntimeError, match="measuring waits for 21.0 GB of free memory"):
        calibrate._calibrate(config, store.root, (256,))
    assert loads == []

    # With that much free, it loads and measures, and the stop is over.
    stopped_loading(8.4)
    calibrate._calibrate(config, store.root, (256,))
    assert loads == [1]
    saved = store.get("calibration")
    assert saved["rows"] and "load_stopped_bytes" not in saved

    # Something else took most of the memory: a retry, as before.
    assert "load_stopped_bytes" not in stopped_loading(2.0)


def measuring_child(store, monkeypatch, model=None):
    """The measuring child as the scheduler starts it, in this process: its
    exit code."""
    from songe.telemetry import diagnostic_main

    argv = ["calibrate", "--data-dir", str(store.root), "--child"]
    monkeypatch.setattr("sys.argv", argv + (["--model-key", model] if model else []))
    try:
        diagnostic_main(calibrate.main)
    except SystemExit as exc:
        return exc.code
    return 0


def stopped_while_loading(own_gb, left_gb, before_gb):
    """The guard's stop of a load: its own memory, and what was free."""
    from songe.memory import stopped_sample

    return stopped_sample(
        Snapshot(24 * GB, int(left_gb * GB), "critical"), "critical_pressure",
        baseline=Snapshot(24 * GB, int(before_gb * GB)), tree_rss_bytes=int(own_gb * GB),
    )


@pytest.fixture
def loading(config, store, measured, monkeypatch):
    """Measuring starts from nothing, and a load can be stopped by the guard:
    loading.stop is what its stop recorded, loading.free the GB free."""
    from songe.memory import record_memory_stop

    backend, machine = measured
    store.set("calibration", {})
    state = SimpleNamespace(loads=[], stop=None, free=20, machine=machine)
    machine.memory = lambda: Memory(24 * GB, int(state.free * GB))

    class Killed(BaseException):
        """The guard ends the child: nothing of it runs after."""

    def load(self, backend_config, check):
        state.loads.append(1)
        self.config, self.tokenizer = backend_config, Tokenizer()
        if state.stop is not None:
            raise Killed

    monkeypatch.setattr(backend, "__init__", load)

    def attempt(store=store):
        try:
            return calibrate._calibrate(config, store.root, (256,))
        except Killed:
            record_memory_stop(store, state.stop, calibration=True)
            return "stopped"

    state.attempt, state.Killed = attempt, Killed
    return state


@pytest.mark.parametrize("pressed", [False, True])
async def test_a_wait_for_memory_before_loading_is_not_a_failed_measuring(
    config, store, loading, monkeypatch, pressed
):
    """A try that waited for memory instead of loading exited as an error: the
    status said "calibration failed · songe doctor", the next tries came 5, 10,
    20 minutes and up to a day later even with the memory free again, and a
    pressed Deep Dream ended with "did not finish"."""
    from songe.memory import MEMORY_EXIT
    from songe.models import registry

    registry.migrate(config, store)
    registry.support(store, "base-test", "pending")
    monkeypatch.setattr(registry, "prepare", lambda *args: None)  # weights in place
    learner = store.scoped("base-test")
    scheduler = schedule.ModelScheduler(config, store, SimpleNamespace(), loading.machine)

    async def run(code, stop=None):
        async def waited():
            return code

        scheduler.select("base-test")
        scheduler.calibrating, scheduler.memory_stop_sample = True, stop
        scheduler.process = SimpleNamespace(returncode=code, wait=waited)
        scheduler.launch = {"model": "base-test", "requested": pressed, "nights": 0, "at": 0}
        store.set("requested_model", None)
        store.set("requested_sleep", False)
        learner.set("last_memory_baseline", {"available": int(loading.free * GB)})
        await scheduler.finish()

    # The load is stopped at critical pressure, 9.3 GB free before it.
    loading.free, loading.stop = 9.3, stopped_while_loading(8.2, 3.2, 9.3)
    with pytest.raises(loading.Killed):
        measuring_child(store, monkeypatch, "base-test")
    await run(1, loading.stop)
    loading.stop = None
    # Long after the stop, with no more memory free.
    learner.set("last_memory_stop_at", 0)
    code = measuring_child(store, monkeypatch, "base-test")
    await run(code)
    assert learner.get("failures") is None and learner.get("child_error") is None
    assert code == MEMORY_EXIT and len(loading.loads) == 1
    row = registry.summaries(config, store)[0]
    assert row["support"] == "pending"
    assert row["reason"] == "calibration paused · memory · retry when idle"
    assert "failed" not in scheduler.reason
    if pressed:
        # Still this Dream, waiting longer each time; then the note says why.
        assert learner.get("memory_wait")["try"] == 2
        assert store.get("requested_sleep") is True
        await run(measuring_child(store, monkeypatch, "base-test"))
        assert learner.get("dream_stopped")["detail"] == "Waiting for memory"
        assert len(loading.loads) == 1
        return
    # Spaced by the hold, longer each time in a row, not a loop of children.
    for tries in (2, 3):
        hold = learner.get("memory_hold")
        assert hold["try"] == tries
        assert hold["rule"] == "admission_prediction"  # not the old stop's
        assert hold["retry_after"] - hold["at"] == tries * schedule.MEMORY_BACKOFF
        if tries == 2:
            await run(measuring_child(store, monkeypatch, "base-test"))
    # The service may restart in between: the hold is in the store, and is
    # over early once clearly more memory is free. Then it loads and measures.
    again = schedule.ModelScheduler(config, store, SimpleNamespace(), loading.machine)
    assert again.memory_held(learner.get("memory_hold"))
    loading.free = 20
    assert not again.memory_held(learner.get("memory_hold"))
    assert measuring_child(store, monkeypatch, "base-test") == 0
    assert len(loading.loads) == 2 and learner.get("calibration")["rows"]


def test_a_held_size_waits_for_memory_as_a_memory_stop(config, store, measured, monkeypatch):
    """The same for a size held until its memory is free, before the load and
    after it (a calibration saved without its smallest prompt)."""
    from songe.memory import MEMORY_EXIT

    config.calibration_available = False
    calibrate._calibrate(config, store.root, (256,))
    saved = store.get("calibration")
    smallest = min(saved["rows"], key=lambda r: r["sequence"])
    dims = ("sequence", "response_tokens", "token_chunk", "accumulation")
    held = [{k: smallest[k] for k in dims} | {"kind": "sequence", "needed_bytes": 10**15}]
    saved = saved | {"rows": [], "held": held}
    saved.pop("budget", None)
    for known in (saved, {k: v for k, v in saved.items() if k != "minimum_sequence"}):
        store.set("calibration", known)
        assert measuring_child(store, monkeypatch) == MEMORY_EXIT
        assert store.get("child_error") is None
        assert store.get("last_memory_stop")["stop_reason"]["rule"] == "admission_prediction"
        assert store.get("calibration")["held"] == held


def test_a_stop_while_loading_is_not_repeated_until_more_is_free_or_a_day_has_passed(
    loading, store, monkeypatch
):
    """With no more memory free the same load is stopped the same way (live: 22
    loads of an 8 GB model in a morning). But what a stop recorded can be wrong
    by the time it is read (other settings, an update), and only a load clears
    it: after a day one is tried again."""
    clock = SimpleNamespace(now=1_700_000_000.0)
    monkeypatch.setattr(calibrate.time, "time", lambda: clock.now)
    loading.free, loading.stop = 9.3, stopped_while_loading(8.2, 3.2, 9.3)
    assert loading.attempt() == "stopped"
    for _ in range(22):
        clock.now += 1000
        with pytest.raises(RuntimeError, match="measuring waits for 8.2 GB of free memory"):
            loading.attempt()
    assert len(loading.loads) == 1
    clock.now += 86400
    assert loading.attempt() == "stopped" and len(loading.loads) == 2
    # Stopped again: what it needs is known anew.
    with pytest.raises(RuntimeError, match="measuring waits"):
        loading.attempt()
    # Saved before a stop kept its time: one load says whether it still holds.
    saved = store.get("calibration")
    saved.pop("load_stopped_at")
    store.set("calibration", saved)
    loading.stop = None
    assert loading.attempt()
    assert len(loading.loads) == 3 and "load_stopped_bytes" not in store.get("calibration")


def test_a_load_stopped_after_the_settings_changed_is_not_repeated(loading, config, store):
    """An update that changes the settings drops what was measured, and the
    stop of the new load with it: the same 8 GB load 26 times in 6 hours."""
    assert loading.attempt() and len(loading.loads) == 1
    config.response_tokens *= 2
    loading.free, loading.stop = 9.3, stopped_while_loading(8.2, 3.2, 9.3)
    assert loading.attempt() == "stopped"
    for _ in range(3):
        with pytest.raises(RuntimeError, match="measuring waits for 8.2 GB of free memory"):
            loading.attempt()
    assert len(loading.loads) == 2
    loading.free, loading.stop = 20, None
    assert loading.attempt() and "load_stopped_bytes" not in store.get("calibration")


@pytest.mark.parametrize("rule, loading, held", [
    ("admission_prediction", False, True), ("critical_pressure", False, False), ("critical_pressure", True, True),
])
def test_a_model_that_trains_waits_its_turn_to_measure_more(config, store, rule, loading, held):
    """A try that only waited for memory was taken for this machine's edge, as
    a stop of a longer size is, and the next one started at once: a child
    every two minutes. So was one stopped while it loaded the model."""
    from songe.models import registry

    registry.migrate(config, store)
    learner = store.scoped("base-test")
    row = {"sequence": 900, "response_tokens": config.response_tokens, "token_chunk": 32, "accumulation": 4}
    learner.set("calibration", {"rows": [row], "loading": loading})
    learner.set("last_memory_stop", {"stop_reason": {"rule": rule}})
    scheduler = schedule.ModelScheduler(config, store, SimpleNamespace(), SimpleNamespace())
    scheduler.note_memory_hold("base-test", memory_stop=True, calibrating=True)
    assert bool(learner.get("memory_hold")) is held
    # A pressed Dream: a memory wait, or the edge of what fits.
    launch = {"model": "base-test", "requested": True, "nights": 0, "at": calibration_state.time.time() - 1}
    scheduler.carry_on("base-test", launch, calibrating=True, failed=False, interrupted=True,
                       stopped_by="memory guard", memory_stop=True)
    assert bool(learner.get("dream_capacity_edges")) is (rule != "admission_prediction" and not loading)


@pytest.mark.parametrize("fits, longest", [(300, None), (520, None), (700, 672), (900, 847)])
def test_a_length_counts_only_with_a_whole_answer_in_it(config, store, measured, fits, longest):
    """Answers of 512 tokens, on a machine where 1024 tokens do not fit: the
    size tried next was 533 tokens, 490 of them answer, which counts for
    nothing. Nothing was left to try, measuring was never done, and the model
    was loaded again in every idle gap."""
    from songe.sleep.calibration_state import can_train, needs_growth
    from songe.sleep.sizing import choose_size

    backend, _ = measured
    config.response_tokens, config.max_sequence = 512, 8192
    config.save(store.root)
    store.sync_steps([step(3000)])
    store.set("calibration", {})
    backend.capacity = fits
    calibrate._calibrate(config, store.root, (256, 512, 1024, 2048))
    saved, calls = store.get("calibration"), len(backend.calls)
    assert saved["progress"]["complete"] and saved["progress"]["completion_reason"] == "memory"
    assert not needs_growth(config, store)
    size = choose_size(config, saved, Snapshot(24 * GB, 20 * GB), {})
    assert can_train(config, saved) is bool(longest) is bool(size)
    assert not longest or size["max_sequence"] == longest
    calibrate._calibrate(config, store.root, (256, 512, 1024, 2048))
    assert len(backend.calls) == calls  # nothing is tried twice


def test_memory_another_program_took_is_not_what_the_load_needs(loading, store):
    """The load held 6 GB while another program took 5 GB: the wait was for the
    whole 11 GB, though the 10.5 GB free since was more than it had had. The
    first stop waits for the load's own memory only."""
    loading.free, loading.stop = 14, stopped_while_loading(6, 3, 14)
    assert loading.attempt() == "stopped"
    loading.stop, loading.free = None, 8  # not enough for the load and the margin
    with pytest.raises(RuntimeError, match="measuring waits"):
        loading.attempt()
    loading.free = 9
    assert loading.attempt() and len(loading.loads) == 2


def test_a_short_spike_of_another_program_does_not_cost_a_day(loading, store):
    """An 8 GB load fits in 12 GB; another program took 2 GB for a moment and
    gave them back. Waiting for the 10 GB that went down together, with the
    margin, is waiting for more than this machine ever has free."""
    loading.free, loading.stop = 12, stopped_while_loading(8, 2, 12)
    assert loading.attempt() == "stopped"
    loading.stop = None
    assert loading.attempt() and len(loading.loads) == 2


def test_a_load_stopped_twice_waits_for_all_that_went(loading, store):
    """A process can count less memory than its load takes. Once a load that
    the first stop's value let through is stopped again, the whole drop counts."""
    loading.free, loading.stop = 9, stopped_while_loading(5, 1, 9)
    assert loading.attempt() == "stopped"
    assert loading.attempt() == "stopped" and len(loading.loads) == 2
    for _ in range(5):
        with pytest.raises(RuntimeError, match="measuring waits for 8.0 GB"):
            loading.attempt()
    assert len(loading.loads) == 2


def test_a_stop_before_the_load_says_nothing_about_the_load(
    config, store, loading, monkeypatch
):
    """Converting a GGUF runs in the same child before the load, with more
    memory than the load takes. Its stop was kept as the load's, and measuring
    then waited for 10.4 GB a load of 8 GB never needed."""
    from songe.models import registry

    converting = [True, False]

    def prepare(*args):
        if converting.pop(0):
            raise loading.Killed

    monkeypatch.setattr(registry, "prepare", prepare)
    config.model_key = "base-test"
    learner = store.scoped("base-test")
    # An earlier load ended in an error, not a stop: over by the next run.
    learner.set("calibration", {"loading": True})
    loading.free, loading.stop = 10.5, stopped_while_loading(10.4, 2, 12.5)
    assert loading.attempt(learner) == "stopped" and not loading.loads
    loading.stop = None
    assert loading.attempt(learner) and len(loading.loads) == 1


def test_the_pool_key_follows_the_words_around_a_practice_note(monkeypatch):
    """A measurement stores each sample's teacher length. Words added around
    the note make the teacher longer than that: the longest sample is deferred
    on every slice, and nothing asks for a longer measurement."""
    from songe.sleep import prompts

    before = calibration_state.revisions_key({"a": 1})
    assert calibration_state.revisions_key({"a": 1}) == before
    monkeypatch.setattr(prompts, "THE_REST", prompts.THE_REST + " Be brief.")
    assert calibration_state.revisions_key({"a": 1}) != before
