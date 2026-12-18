"""Admission uses actual freed memory, with no real server or worker."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from songe import schedule
from songe.memory import Snapshot
from songe.platform import Accel
from songe.sleep import calibration_state, sizing

GB = 10**9


@pytest.fixture
def admission(config, store, monkeypatch):
    from songe.artifacts import storage

    config.upstream = "vllm"
    config.server_owned = True
    config.calibration_available = True
    config.max_sequence = 529
    store.set("calibration", {"rows": [{"sequence": 529, "host_peak_bytes": 6 * GB, "step_seconds": 1}]})
    store.set("requested_sleep", True)
    state = SimpleNamespace(owned=True, parked=False, released=True, busy=False, roomy=False)
    busy = Snapshot(188 * GB, 170 * GB, vram=(Accel("cuda", "GPU", 96 * GB, 11 * GB),))
    free = Snapshot(188 * GB, 176 * GB, vram=(Accel("cuda", "GPU", 96 * GB, 95 * GB),))
    observations = []

    async def park(on_snapshot):
        state.parked = True
        on_snapshot([{"identifier": "base"}])
        if state.busy:
            scheduler.traffic()

    upstream = SimpleNamespace(
        park=AsyncMock(side_effect=park),
        loaded_bytes=AsyncMock(return_value=6 * GB),
        owns_server=lambda: state.owned,
    )
    platform = SimpleNamespace(name="linux", keep_awake=lambda _pid: None,
                               accelerators=lambda: busy.vram)
    scheduler = schedule.Scheduler(config, store, upstream, platform)
    monkeypatch.setattr(scheduler, "enough", AsyncMock(return_value=True))
    monkeypatch.setattr(scheduler, "restore", AsyncMock())
    spawn = AsyncMock(return_value=SimpleNamespace(pid=1, returncode=None))
    monkeypatch.setattr(schedule.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(schedule, "probe", lambda _platform: schedule.Probes(True, 1800, 0, 188, 170, True))

    def snapshot(_platform):
        sample = free if state.roomy or (state.parked and state.released) else busy
        observations.append((state.parked, sample))
        return sample

    def fit(_config, _calibration, sample, _history):
        if sample.vram[0].memory_free < 40 * GB:
            return None
        return dict(max_sequence=529, host_bytes=6 * GB, device_bytes=35 * GB,
                    prediction_error_bytes=0, device_prediction_error_bytes=0)

    monkeypatch.setattr(schedule, "snapshot", snapshot)
    monkeypatch.setattr(schedule, "capture_baseline", lambda *args, **kwargs: free)
    monkeypatch.setattr(schedule, "guard", lambda *args, **kwargs: None)
    monkeypatch.setattr(calibration_state, "needs_growth", lambda *args: False)
    monkeypatch.setattr(calibration_state, "smallest_pending", lambda *args: None)
    monkeypatch.setattr(sizing, "choose_size", fit)
    monkeypatch.setattr(storage, "admit_storage", lambda *args, **kwargs: None)
    return SimpleNamespace(scheduler=scheduler, upstream=upstream, spawn=spawn,
                           state=state, busy=busy, free=free, observations=observations)


@pytest.mark.parametrize("released", [True, False])
async def test_owned_server_is_parked_before_final_admission(admission, released):
    a = admission
    a.state.released = released
    await a.scheduler.tick()
    a.upstream.park.assert_awaited_once()
    assert a.observations == [(False, a.busy), (True, a.free if released else a.busy)]
    if released:
        a.spawn.assert_awaited_once()
        a.scheduler.restore.assert_not_awaited()
        await a.scheduler.guard_task
        a.scheduler.worker_err.close()
    else:
        a.spawn.assert_not_awaited()
        a.scheduler.restore.assert_awaited_once()
        assert "Waiting for memory" in a.scheduler.reason
        # Insufficient real memory backs off, rather than restarting each tick.
        await a.scheduler.tick()
        a.upstream.park.assert_awaited_once()


async def test_a_model_put_away_for_nothing_is_put_away_less_often(admission, store, monkeypatch):
    """A game stayed on the card all day with work waiting: the user's model
    was unloaded and loaded again every five minutes, 253 times."""
    a = admission
    a.state.released, clock = False, SimpleNamespace(now=schedule.time.monotonic() + 86400)
    monkeypatch.setattr(schedule.time, "monotonic", lambda: clock.now)

    async def waits(requested):
        store.set("requested_sleep", requested)
        a.state.parked = False
        unloads = a.upstream.park.await_count
        await a.scheduler.tick()
        assert a.upstream.park.await_count == unloads + 1
        return (a.scheduler.unload_retry_at - clock.now) / 60

    waited = []
    for _ in range(6):
        waited.append(await waits(requested=False))
        clock.now = a.scheduler.unload_retry_at + 1
    # Minutes from a clock that reads the machine's uptime: not exact in floats.
    assert waited == pytest.approx([5, 10, 20, 40, 60, 60])
    assert await waits(requested=True) == pytest.approx(5)  # a pressed Dream asks again soon
    # A run that starts ends the row.
    clock.now = a.scheduler.unload_retry_at + 1
    a.state.parked, a.state.released = False, True
    await a.scheduler.tick()
    a.spawn.assert_awaited_once()
    await a.scheduler.guard_task
    a.scheduler.worker_err.close()
    assert a.scheduler.unloads_in_vain == 0


async def test_a_pressed_dream_asks_again_five_minutes_after_a_try_in_vain(
    admission, store, monkeypatch
):
    """A game kept the card for hours and the model was put away for nothing
    five times (waits of 5 to 60 minutes). The game quit and Dream was pressed:
    it was told to wait for the end of the hour (training_wait), or waited for
    it armed (tick) and ended with a note that the card was too full."""
    a = admission
    a.state.released, clock = False, SimpleNamespace(now=schedule.time.monotonic() + 86400)
    monkeypatch.setattr(schedule.time, "monotonic", lambda: clock.now)
    for _ in range(5):
        store.set("requested_sleep", False)
        a.state.parked = False
        await a.scheduler.tick()
        tried = clock.now
        clock.now = a.scheduler.unload_retry_at + 1
    assert abs(a.scheduler.unload_retry_at - tried - 3600) < 1e-3  # floats this large are not exact
    config, saved = a.scheduler.config, a.scheduler.store
    clock.now = tried + 60
    assert a.scheduler.memory_wait(config, saved, a.busy, 6 * GB)  # a press: not yet
    clock.now = tried + 6 * 60
    assert a.scheduler.memory_wait(config, saved, a.busy, 6 * GB) is None  # a press: ask again
    assert a.scheduler.memory_wait(config, saved, a.busy, 6 * GB, retrying=True)  # automatic: later
    a.state.released, a.state.parked = True, False
    store.set("requested_sleep", True)
    await a.scheduler.tick()
    a.spawn.assert_awaited_once()
    await a.scheduler.guard_task
    a.scheduler.worker_err.close()


async def test_an_external_server_is_not_parked_to_discover_its_memory(admission):
    a = admission
    a.state.owned = False
    await a.scheduler.tick()
    a.upstream.park.assert_not_awaited()
    a.spawn.assert_not_awaited()
    assert "Waiting for memory" in a.scheduler.reason


async def test_a_request_during_parking_restores_without_starting_work(admission):
    a = admission
    a.state.busy = True
    await a.scheduler.tick()
    a.upstream.park.assert_awaited_once()
    a.scheduler.restore.assert_awaited_once()
    a.spawn.assert_not_awaited()


def test_owned_process_ram_is_not_reclaimable_discrete_vram(admission, monkeypatch):
    seen = []

    def fit(_config, _calibration, sample, _history):
        seen.append(sample)
        return dict(max_sequence=529)

    monkeypatch.setattr(sizing, "choose_size", fit)
    a = admission
    a.scheduler.memory_wait(a.scheduler.config, a.scheduler.store, a.busy, 6 * GB)
    assert seen[0].available == 176 * GB
    assert seen[0].vram[0].memory_free == 11 * GB


def test_vllm_ownership_requires_a_live_supervised_process(config):
    from songe.upstream.vllm import VLLM

    server = VLLM(config)
    assert not server.owns_server()
    server.supervisor = SimpleNamespace(process=SimpleNamespace(returncode=None))
    assert server.owns_server()
    server.supervisor.process.returncode = 1
    assert not server.owns_server()
    server.supervisor.process = None
    assert not server.owns_server()


async def test_training_that_fits_beside_serving_keeps_the_server(admission):
    a = admission
    a.state.roomy = True
    await a.scheduler.tick()
    a.upstream.park.assert_not_awaited()
    a.spawn.assert_awaited_once()
    a.scheduler.restore.assert_not_awaited()
    await a.scheduler.guard_task
    a.scheduler.worker_err.close()


async def test_an_inflight_request_prevents_parking(admission):
    a = admission
    a.scheduler.in_flight["base"] = 1
    await a.scheduler.tick()
    a.upstream.park.assert_not_awaited()
    a.spawn.assert_not_awaited()
