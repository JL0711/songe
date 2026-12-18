"""What a training child is given while it runs, on the numbers of a live night.

Windows, 32 GB of RAM, a 12 GB card, qwen3:4b in 4-bit (2026-12-10). Training
was stopped three times in eight minutes as short of memory, with 9 GB free,
and did one token at a time although 32 at once had been measured to fit."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from songe.memory import Snapshot
from songe.platform import Accel, Memory
from songe.sleep import sizing
from songe.sleep.sizing import choose_size
from tests.test_owned_admission import admission  # noqa: F401 - a fixture
from tests.test_pressure_baseline import run_guard

MB = 10**6
GB = 10**9
TOTAL, MARGIN = 33_486 * MB, 3_349 * MB


def part(host, device, extra=0):
    return {
        "host_peak_bytes": host * MB,
        "device_peak_bytes": device * MB,
        "extra_host_bytes": extra * MB,
    }


def row(sequence, response, chunk, device, accumulation=1, **parts):
    peaks = {
        "load": part(2470, 3460),
        "teacher": part(2510, device - 790),
        "train": part(3710, device),
        "export": part(8190, 4420, 4920),
        "fused_evaluation": part(8300, device, 4960),
    } | parts
    return {
        "sequence": sequence,
        "response_tokens": response,
        "token_chunk": chunk,
        "accumulation": accumulation,
        "teacher_sequence": sequence,
        "phase_peaks": peaks,
        **{k: max(p[k] for p in peaks.values()) for k in ("host_peak_bytes", "device_peak_bytes")},
    }


def measured():
    """The rows of that night: the card's peak by length, answer and chunk."""
    return [
        row(11, 1, 1, 7322, 4),
        row(256, 1, 1, 7404),
        row(256, 246, 1, 7830),
        row(256, 246, 32, 8373, 4),
        row(512, 1, 1, 8474),
        row(512, 502, 1, 8954),
        row(512, 502, 32, 9470, 4),
        row(916, 1, 1, 9445),
        row(916, 512, 1, 9927),
        row(916, 512, 32, 10716, 4),
    ]


def laptop(available=11_800, card=11_650):
    return Snapshot(
        TOTAL, available * MB, vram=(Accel("cuda", "GPU", 12_821 * MB, card * MB, "GPU-1"),)
    )


@pytest.fixture
def asked(config):
    return replace(
        config, max_sequence=8192, response_tokens=512, token_chunk=32, accumulation=4
    )


def stopped(monkeypatch, available, rss, **given):
    """The rules a training child would be stopped by."""
    baseline = Snapshot(TOTAL, 11_580 * MB)
    events = run_guard(
        monkeypatch,
        [Memory(TOTAL, available * MB)],
        baseline=baseline,
        rss=[rss * MB],
        predicted_peak_bytes=8190 * MB,
        prediction_error_bytes=410 * MB,
        margin=MARGIN,
        events=True,
        **given,
    )
    return [sample.stop_reason["rule"] for _, sample in events]


def test_training_is_not_stopped_for_the_memory_its_export_will_need(monkeypatch):
    # 9.0 GB free and 2.4 GB in use: the export would need 5.8 GB more and
    # leave 3.3 of the 3.35 GB kept free. Training itself needs 1.3 GB more.
    assert stopped(monkeypatch, 9041, 2420)[0] == "predicted_margin"
    assert stopped(monkeypatch, 9041, 2420, reserved_bytes=3710 * MB) == []


def test_training_is_still_stopped_for_what_it_needs_itself(monkeypatch):
    reserved = {"reserved_bytes": 3710 * MB}
    assert stopped(monkeypatch, 4500, 2420, **reserved)[0] == "predicted_margin"
    assert stopped(monkeypatch, 3300, 3700, **reserved)[0] == "memory_margin"
    # The export under way, admitted when it began: its size is no overrun.
    assert stopped(monkeypatch, 4400, 7400, **reserved) == []


def test_a_night_starts_with_the_room_its_training_needs(asked):
    # Live: 11.4 GB free, and it waited for the 11.6 the whole night takes.
    chosen = choose_size(asked, {"rows": measured()}, laptop(available=11_400), {})
    assert chosen["host_bytes"] == 3710 * MB
    assert chosen["host_peak_bytes"] == 8300 * MB  # what the child may grow to
    assert chosen["prediction_error_bytes"] == 8300 * MB // 20
    assert not sizing.has_room(chosen, "host_peak_bytes")
    assert choose_size(asked, {"rows": measured()}, laptop(available=7000), {}) is None
    needed = sizing.free_needed(asked, {"rows": measured()}, laptop(available=7000), {})
    assert needed == pytest.approx(3710 * MB + MARGIN, abs=100 * MB)


def test_a_night_that_has_trained_needs_what_its_export_adds(asked):
    """2.5 GB to load the model, and the 5 that its last parts add."""
    sizes = {
        free: choose_size(asked, {"rows": measured()}, laptop(available=free), {})
        for free in (10_700, 10_900)
    }
    assert sizes[10_700]["finish_host_bytes"] == (2470 + 4960) * MB
    assert [sizing.room_to_finish(s) for s in sizes.values()] == [False, True]
    # Measured before the parts were told apart: all of the night.
    rows = [r | {"phase_peaks": {"export": {"host_peak_bytes": 1}}} for r in measured()]
    old = choose_size(asked, {"rows": rows}, laptop(), {})
    assert old["finish_host_bytes"] == old["host_peak_bytes"] == 8300 * MB


def without_a_card(rows):
    """The same measured where the model is in the system's own memory."""
    return [
        r | {"device_peak_bytes": 0,
             "phase_peaks": {k: p | {"device_peak_bytes": 0} for k, p in r["phase_peaks"].items()}}
        for r in rows
    ]


@pytest.mark.parametrize("vram", [(), (Accel("cuda", "GPU", TOTAL, TOTAL, "GPU-1"),)])
def test_where_the_model_is_in_system_memory_a_trained_night_needs_the_most(asked, vram):
    """A Mac with LM Studio or Ollama, GB10. What the last parts add was counted
    there from the most training had taken, so the sum was too little: the night
    loaded its new version and was stopped, 35 times in 12 simulated hours."""
    short, enough = (
        choose_size(asked, {"rows": without_a_card(measured())},
                    Snapshot(TOTAL, free * MB, vram=vram), {})
        for free in (11_600, 11_700)
    )
    assert short["finish_host_bytes"] == 8300 * MB
    assert [sizing.room_to_finish(s) for s in (short, enough)] == [False, True]


def test_a_night_without_last_parts_goes_on_with_what_it_trained_with(asked):
    """Songe's own MLX server takes the adapter as it is. A night that had
    trained waited for what the largest size ever measured takes."""
    rows = without_a_card([
        row(n, 512, 32, 0, 4, teacher=part(5000, 0), train=part(host, 0))
        for n, host in ((1024, 6000), (2048, 8000), (4096, 12_000))
    ])
    for r in rows:
        for later in sizing.ADMITTED_LATER:
            r["phase_peaks"].pop(later)
        r["host_peak_bytes"] = r["phase_peaks"]["train"]["host_peak_bytes"]
    chosen = choose_size(asked, {"rows": rows}, Snapshot(TOTAL, 11_400 * MB), {})
    assert chosen["max_sequence"] == 2048
    assert chosen["finish_host_bytes"] == chosen["host_peak_bytes"] == chosen["host_bytes"] == 8000 * MB
    assert sizing.room_to_finish(chosen)


def test_a_larger_size_takes_no_less_than_a_smaller_one_was_measured_to(asked):
    """The first training of a process starts the card as well: 3.7 GB at 11
    tokens, 3.0 at 916 later in the same process. With 6.8 GB free a night was
    let in for 3.0, and stopped in its first step 38 times in 12 hours."""
    rows = [
        r if r["sequence"] == 11 else
        r | {"phase_peaks": r["phase_peaks"] | {"train": part(2970, r["device_peak_bytes"] // MB)}}
        for r in measured()
    ]
    chosen = choose_size(asked, {"rows": rows}, laptop(), {})
    assert (chosen["max_sequence"], chosen["token_chunk"]) == (916, 32)
    assert chosen["host_bytes"] == 3710 * MB
    assert choose_size(asked, {"rows": rows}, laptop(available=6800), {}) is None
    # The same where no guess between the sizes fits and a measured one is taken.
    tight = choose_size(asked, {"rows": rows}, laptop(card=7410), {})
    assert tight is None or tight["host_bytes"] == 3710 * MB


def test_a_night_that_outgrew_what_it_was_let_in_with_is_sized_for_it(monkeypatch, store, asked):
    """Its first training step took 3.96 GB where the measuring run's took 3.71.
    With 7.2 GB free it was let in for 3.71, stopped at the floor in that step,
    and again at every try: 37 times in 12 simulated hours."""
    store.set("calibration", {"rows": measured()})
    assert choose_size(asked, store.get("calibration"), laptop(available=7200), {})

    def floor(rss):
        stop = run_guard(
            monkeypatch,
            [Memory(TOTAL, 3300 * MB)],
            baseline=Snapshot(TOTAL, 7200 * MB),
            rss=[rss * MB],
            predicted_peak_bytes=8300 * MB,
            prediction_error_bytes=415 * MB,
            margin=MARGIN,
            reserved_bytes=3710 * MB,
            events=True,
        )[0][1]
        assert stop.stop_reason["rule"] == "memory_margin"
        return {"stop_reason": stop.stop_reason}

    # Within what it was let in with: another program took the memory.
    assert sizing.learn_peak(store, floor(3500)) is None
    # The export under way, admitted when it began: its size is no overrun.
    assert sizing.learn_peak(store, floor(8200)) is None
    assert sizing.learn_peak(store, floor(3960)) == 1.174
    learned = store.get("calibration")
    assert choose_size(asked, learned, laptop(available=7200), {}) is None
    assert choose_size(asked, learned, laptop(available=7800), {})["host_bytes"] == pytest.approx(
        3710 * MB * 1.174, abs=MB
    )


def test_a_long_teacher_is_part_of_what_training_needs(asked):
    teacher = {"teacher_sequence": 4000, "host_peak_bytes": 5 * GB, "device_peak_bytes": 10 * GB}
    chosen = choose_size(
        asked, {"rows": measured(), "teacher_rows": [teacher]}, laptop(), {}
    )
    assert chosen["host_bytes"] == 5 * GB


def test_measured_without_its_parts_a_night_needs_all_of_it(asked):
    rows = [{k: v for k, v in r.items() if k != "phase_peaks"} for r in measured()]
    chosen = choose_size(asked, {"rows": rows}, laptop(), {})
    assert chosen["host_bytes"] == chosen["host_peak_bytes"] == 8300 * MB


@pytest.fixture
def night(config, store):
    """An interrupted night that can go on, at the phase it is given."""
    from songe.config import training_fingerprint
    from songe.schedule import base_fingerprint

    def at(phase, **changes):
        store.night(
            None,
            status="interrupted",
            phase=phase,
            record={
                "expected": store.get("current"),
                "configuration": training_fingerprint(config),
                "generation": store.get("candidate_generation"),
                "base_fingerprint": base_fingerprint(config),
                "environment": store.get("environment_fingerprint"),
            }
            | changes,
        )

    return at


def test_only_a_night_that_has_trained_waits_for_room_to_finish(config, store, night):
    from songe.schedule import past_training

    assert not past_training(config, store)
    night("distill")
    assert not past_training(config, store)
    night("check")
    assert past_training(config, store)
    night("check", generation="another policy")  # this one cannot go on
    assert past_training(config, store)


def test_the_measured_chunk_is_used_where_smaller_ones_are_only_guessed(asked):
    chosen = choose_size(asked, {"rows": measured()}, laptop(), {})
    # 17 at once are predicted at 12.4 GB, 32 were measured at 10.7.
    assert sizing.predict(chosen["cost_model"]["device"], (916, 512, 17, 4)) > 11_650 * MB
    assert (chosen["max_sequence"], chosen["token_chunk"]) == (916, 32)
    assert chosen["device_bytes"] == 10_716 * MB


def test_a_measured_chunk_that_does_not_fit_today_is_not_used(asked):
    chosen = choose_size(asked, {"rows": measured()}, laptop(card=10_600), {})
    assert (chosen["max_sequence"], chosen["token_chunk"]) == (916, 1)
    assert chosen["device_bytes"] == 9927 * MB


def test_a_size_between_two_measured_ones_is_still_found(asked):
    # No card to fill: the search goes on from the largest measured length
    # that fits to the sizes between it and the next one.
    rows = [
        {"sequence": n, "response_tokens": 1, "token_chunk": 1, "device_peak_bytes": 0,
         "host_peak_bytes": host * MB}
        for n, host in ((256, 1000), (1024, 4000), (2048, 8000))
    ]
    # 1024 tokens need 4 GB and fit; 2048 need 8 and do not; any size between
    # is bounded by the 8 GB measured above it.
    sample = Snapshot(20 * GB, 9 * GB)
    one = replace(asked, response_tokens=1, token_chunk=1)
    assert choose_size(one, {"rows": rows}, sample, {})["max_sequence"] == 1024
    roomy = replace(sample, available=11 * GB)
    assert choose_size(one, {"rows": rows}, roomy, {})["max_sequence"] == 2048
    short = replace(one, max_sequence=1500)
    assert choose_size(short, {"rows": rows}, roomy, {})["max_sequence"] == 1500


@pytest.fixture
def service(admission, monkeypatch):  # noqa: F811
    """The service about to start a night, with what it gives the guard."""
    from songe import schedule

    admission.state.roomy = True
    admission.given = {}
    monkeypatch.setattr(
        schedule, "guard", lambda *args, **kwargs: admission.given.update(kwargs)
    )
    fit = sizing.choose_size

    def whole_night(available):
        """Training takes 6 GB, the night 9, what follows its training 8."""
        parts = {"host_peak_bytes": 9 * GB, "finish_host_bytes": 8 * GB,
                 "margin_bytes": GB, "memory": {"available": available}}
        monkeypatch.setattr(
            sizing, "choose_size", lambda *args: (size := fit(*args)) and size | parts
        )

    admission.whole_night = whole_night
    return admission


async def test_the_service_keeps_free_what_training_needs(service):
    service.whole_night(available=8 * GB)
    await service.scheduler.tick()
    await service.scheduler.guard_task
    service.scheduler.worker_err.close()
    assert service.given["predicted_peak_bytes"] == 9 * GB
    assert service.given["reserved_bytes"] == 6 * GB


async def test_a_size_without_the_whole_peak_is_all_there_is(service):
    await service.scheduler.tick()
    await service.scheduler.guard_task
    service.scheduler.worker_err.close()
    assert service.given["predicted_peak_bytes"] == service.given["reserved_bytes"] == 6 * GB


@pytest.mark.parametrize("phase,starts", [("distill", True), ("check", False)])
async def test_a_night_that_has_trained_waits_for_room_for_its_export(
    service, night, phase, starts
):
    """It would load the model only to be refused at the export, every time."""
    night(phase)
    service.whole_night(available=8 * GB)
    await service.scheduler.tick()
    assert service.spawn.await_count == starts
    if starts:
        await service.scheduler.guard_task
        service.scheduler.worker_err.close()
    else:
        assert service.scheduler.reason.startswith("Waiting for memory")
        assert "trained" in service.scheduler.reason
        assert list(service.scheduler.finish_waits) == [service.scheduler.config.model_key]
        service.whole_night(available=9.5 * GB)
        service.scheduler.unload_retry_at = 0
        await service.scheduler.tick()
        assert service.spawn.await_count == 1
        assert not service.scheduler.finish_waits
        await service.scheduler.guard_task
        service.scheduler.worker_err.close()


@pytest.mark.parametrize("room,unloads", [(8 * GB, True), (12 * GB, False)])
async def test_the_served_model_stays_loaded_only_with_room_for_the_export_too(
    service, room, unloads
):
    service.whole_night(available=room)
    await service.scheduler.tick()
    assert service.upstream.park.await_count == unloads
    await service.scheduler.guard_task
    service.scheduler.worker_err.close()


@pytest.mark.parametrize("phase", ["distill", "check"])
def test_a_run_from_the_command_line_does_the_same(config, store, monkeypatch, night, phase):
    from songe import memory
    from songe.sleep import calibration_state, worker

    given = {}

    def ran(argv, **kwargs):
        given.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    config.calibration_available = True
    config.max_sequence, config.response_tokens = 8192, 512
    store.set("calibration", {"rows": measured()})
    monkeypatch.setattr(calibration_state, "needs_growth", lambda *args: False)
    monkeypatch.setattr(memory, "snapshot", lambda platform: laptop(available=10_700))
    monkeypatch.setattr(memory, "guarded_run", ran)
    night(phase)
    outcome = worker.isolated(config, store)
    if phase == "distill":
        assert (given["required_bytes"], given["peak_bytes"]) == (3710 * MB, 8300 * MB)
    else:
        assert not given and "10.7 GB free, needs 10.8 GB" in outcome["reason"]


def test_a_guarded_child_is_held_to_its_peak_and_given_what_it_needs(monkeypatch):
    import sys

    from songe import memory

    given = {}
    monkeypatch.setattr(memory, "guard", lambda *args, **kwargs: given.update(kwargs))
    platform = SimpleNamespace(name="darwin", memory=lambda: Memory(TOTAL, 11_400 * MB))
    run = [sys.executable, "-c", "pass"]
    memory.guarded_run(run, platform=platform, required_bytes=4 * GB, peak_bytes=9 * GB)
    assert (given["predicted_peak_bytes"], given["reserved_bytes"]) == (9 * GB, 4 * GB)
    memory.guarded_run(run, platform=platform, required_bytes=4 * GB)
    assert (given["predicted_peak_bytes"], given["reserved_bytes"]) == (4 * GB, 4 * GB)
    memory.guarded_run(run, platform=platform)
    assert given["predicted_peak_bytes"] is None
