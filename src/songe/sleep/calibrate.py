import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

from ..config import Config, data_dir
from ..log import Store
from ..storage import write_json


def full_length_sampler(backend):
    """Measure the requested response budget even when the model emits EOS."""
    return getattr(backend, "sample_full_length", backend.sample)


def costs(row, accumulation, response_tokens):
    """Measured optimizer/score costs, for slice planning and display only."""
    step = (
        row["step_seconds"]
        * accumulation
        / row.get("accumulation", 1)
        * max(
            1,
            response_tokens
            / row.get("sample_max_tokens", row.get("response_tokens", response_tokens)),
        )
    )
    # Legacy measurements without a forward pass can size optimizer units,
    # but do not supply a scoring ETA.
    score = (
        response_tokens / row["generation_tps"] + row["forward_seconds"]
        if "forward_seconds" in row
        else 0
    )
    return step, score


def derive(
    rows,
    free_gb,
    accumulation=4,
    response_tokens=128,
    *,
    device_free_gb=float("inf"),
):
    usable = [
        r
        for r in rows
        if r.get("step_seconds", 0) > 0
        and r.get(
            "host_peak_bytes",
            r.get("phase_peak_memory_gb", r.get("peak_memory_gb", 0)) * 1e9,
        )
        <= free_gb * 1e9
        and r.get("device_peak_bytes", 0) <= device_free_gb * 1e9
    ]
    if not usable:
        raise ValueError("No sequence length fits the measured memory budget")
    from .sizing import dimensions

    full_response = [r for r in usable if dimensions(r)[1] >= response_tokens]
    row = max(full_response or usable, key=dimensions)
    response_tokens = row.get(
        "response_tokens", min(response_tokens, row["sequence"] - 1)
    )
    step_seconds, score_seconds = costs(row, accumulation, response_tokens)
    return {
        "max_sequence": row["sequence"],
        "response_tokens": response_tokens,
        "token_chunk": min(row.get("token_chunk", 1), response_tokens),
        "accumulation": accumulation,
        "calibrated_step_seconds": step_seconds,
        "calibrated_score_seconds": score_seconds,
        "calibrated_peak_gb": row.get(
            "host_peak_bytes",
            row.get("phase_peak_memory_gb", row.get("peak_memory_gb", 0)) * 1e9,
        )
        / 1e9,
        "calibrated_host_gb": row.get(
            "host_peak_bytes",
            row.get("phase_peak_memory_gb", row.get("peak_memory_gb", 0)) * 1e9,
        )
        / 1e9,
        "calibrated_device_gb": row.get("device_peak_bytes", 0) / 1e9,
        "calibration_available": True,
    }


def calibrate(config, root, lengths=(256, 512, 1024, 2048)):
    """Public entry always isolates the allocation-heavy calibration."""
    from ..memory import (
        MemoryPressure,
        TrainingPlatform,
        guarded_run,
        record_memory_stop,
    )
    from ..platform import current
    from ..telemetry import configure

    configure(root)
    config.save(root)
    store = Store(root).scoped(config.model_key) if config.model_key else Store(root)
    from .sizing import PressureHistory

    history = PressureHistory(store.get("memory_pressure_history", {}))
    first_sample = True

    def observe(sample):
        nonlocal first_sample
        if first_sample or getattr(sample, "paging_noise", None):
            store.set("last_memory_baseline", asdict(sample))
            first_sample = False
        history.observe(sample)
        store.set("memory_pressure_history", history.data)

    try:
        result = guarded_run(
            [
                sys.executable,
                "-m",
                "songe.sleep.calibrate",
                "--data-dir",
                str(root),
                "--lengths",
                ",".join(map(str, lengths)),
                "--child",
                *(["--model-key", config.model_key] if config.model_key else []),
            ],
            platform=TrainingPlatform(current(), config),
            on_sample=observe,
            pressure_data=history.data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode:
            from ..telemetry import failure_hint, log_child_stderr

            log_child_stderr(getattr(result, "stderr", None))
            if not record_buffer_ceiling(store, getattr(result, "stderr", None)):
                raise RuntimeError(failure_hint("Calibration child", root))
            if not store.get("calibration", {}).get("rows"):
                return []
    except MemoryPressure as exc:
        record_memory_stop(store, exc, calibration=True)
        # Completed small configurations remain usable when a larger probe
        # reaches pressure. The guard has already stopped the allocating child.
        if not store.get("calibration", {}).get("rows"):
            raise
    finally:
        collect_calibration(root, store)
    if store.get("disk_wait"):
        return []
    calibrated = (
        Config.for_model(root, config.model_key)
        if config.model_key
        else Config.load(root)
    )
    # A pressure stop may leave only the smaller completed measurements. Publish
    # their compatible dimensions together, after the allocating child exits.
    saved = store.get("calibration", {})
    if saved.get("budget"):
        for key in derive_keys():
            if key in saved["budget"]:
                setattr(calibrated, key, saved["budget"][key])
        calibrated.save(root)
    for key in derive_keys():
        setattr(config, key, getattr(calibrated, key))
    return (
        store.get("calibration", {}).get("rows")
        or json.loads((root / "calibration.json").read_text(encoding="utf-8"))["rows"]
    )


def derive_keys():
    # Geometry is user policy. Measurements describe slices, and must never
    # replace the limits that subsequent idle gaps are allowed to explore.
    return (
        "calibrated_step_seconds",
        "calibrated_score_seconds",
        "calibrated_peak_gb",
        "calibrated_host_gb",
        "calibrated_device_gb",
        "calibration_available",
    )


def probe_sizes(policy, minimum, lengths, target, rows, failures):
    """Resume at the last geometry; bisect only absolute capacity failures.

    A length counts only with a whole answer in it (coverage, can_train), so
    below a failing one the shortest length that holds a whole answer comes
    first, and the bisection starts from there. From the shortest prompt it
    tried (43 + 1024) // 2 = 533 tokens, 490 of them answer where training
    uses 512: that row never counted, nothing was left to try, and the model
    was loaded and measured again in every idle gap without ever training."""

    from .sizing import dimensions

    done = {dimensions(r) for r in rows + failures}
    last = max((r["sequence"] for r in rows), default=minimum)
    boundary = min(
        (
            r["sequence"]
            for r in failures
            if dimensions(r)[1] <= policy.response_tokens and dimensions(r)[2] == 1
        ),
        default=None,
    )
    if boundary is not None:
        low = max(
            (
                r["sequence"]
                for r in rows
                if dimensions(r)[1] == policy.response_tokens
                and dimensions(r)[2] == 1
                and r["sequence"] < boundary
            ),
            default=0,
        )
        from .calibration_state import close_enough, whole_answer

        whole = whole_answer(policy, minimum)
        if low:
            lengths = [] if close_enough(low, boundary) else [(low + boundary) // 2]
        else:
            lengths = [whole] if whole < boundary else []
    else:
        lengths = sorted({minimum, *lengths, target, last})
        lengths = [
            n
            for n in lengths
            if last <= n <= max(target, last) and n <= policy.max_sequence
        ]
    for length in lengths:
        response = min(policy.response_tokens, length - minimum + 1)
        chunk_full = min(policy.token_chunk, response)
        # Fallback geometries are memory probes at one micro-batch. The real
        # training geometry is measured once with its accumulation, so its
        # peak includes whatever serial accumulation actually retains.
        for r, chunk, batch in sorted(
            {
                (1, 1, 1),
                (response, 1, 1),
                (response, chunk_full, policy.accumulation),
            }
        ):
            size = (length, r, chunk, batch)
            if size in done or chunk > r:
                continue
            # A larger chunk cannot rescue an absolute smallest-chunk failure.
            if any(
                all(a >= b for a, b in zip(size[:3], dimensions(f)[:3], strict=True))
                for f in failures
            ):
                continue
            yield size


def save_progress(config, store, saved, target, pool):
    from .calibration_state import progress

    before = (store.get("calibration_progress") or {}).get("measured_sequence")
    saved["progress"] = progress(config, saved, target, pool)
    measured = saved["progress"].get("measured_sequence")
    if measured and measured != before:
        store.event(
            "measure",
            f"{measured} of {saved['progress'].get('target_sequence') or measured} tokens fit",
        )
    write_json(store.root / "calibration.json", saved)
    store.set("calibration", saved)
    store.set("calibration_progress", saved["progress"])


def release_fitting_unfit(config, store, saved):
    """Re-judge earlier "never fits" verdicts under today's measurements.

    A verdict made mid-calibration, or by an older estimator, removed the
    sample from scoring. Any that fit now go back to be scored."""
    from .samples import SampleAdmission

    unfit = store.get("unfit_samples", {}) or {}
    if not unfit or not saved:
        return 0
    admission = SampleAdmission(config, None, saved, store, None)
    keep, released = {}, []
    for key, entry in unfit.items():
        required = entry.get("required_sequence")
        if required is not None and admission.never_fit(required) is None:
            released.append(entry)
        else:
            keep[key] = entry
    if released:
        store.release_unfit(keep, released)
    return len(released)


def mark_capacity_samples(config, store, saved):
    from ..steps import revision_id
    from .calibration_state import sample_pool
    from .samples import SampleAdmission

    release_fitting_unfit(config, store, saved)
    admission = SampleAdmission(config, None, saved, store, None)
    lengths = {
        (s["id"], s["revision"]): s["required_sequence"]
        for s in saved.get("samples", [])
    }
    for step in sample_pool(store, config):
        if step.get("split") == "heldout":
            continue  # Gate forwards do not use the student backprop limit.
        required = lengths.get((step["id"], revision_id(step)))
        reason = admission.never_fit(required) if required is not None else None
        if reason and not admission.known_unfit(step):
            entry = {
                "id": step["id"],
                "revision": revision_id(step),
                "required_sequence": required,
                "reason": reason,
            }
            store.mark_unfit(admission.key(step), entry, step)


def absolute_capacity(config, total):
    """The most this machine can ever give one process, whatever else runs."""
    return min(total * config.memory_fraction, total * 0.9)


BUFFER_CEILING = re.compile(
    rb"Attempting to allocate (\d+) bytes which is greater than the maximum"
    rb" allowed buffer size"
)


def record_buffer_ceiling(store, stderr):
    """Metal refuses any single buffer above a fixed device size. The size
    being measured can never fit, however much memory is free: it is a
    capacity limit, and measuring continues with the smaller sizes."""
    from .calibration_state import policy_key

    match = BUFFER_CEILING.search(stderr or b"")
    saved = store.get("calibration", {})
    size = saved.get("in_progress")
    state = saved.get("progress") or {}
    if not match or not size or not state.get("target_sequence"):
        return False
    config = (
        Config.for_model(store.root, store.model_key)
        if store.model_key
        else Config.load(store.root)
    )
    if state.get("policy") != policy_key(config):
        return False
    kind = size.get("kind", "sequence")
    probe = {k: v for k, v in size.items() if k not in {"kind", "phase"}}
    requested = int(match[1])
    failed = probe | {"host_peak_bytes": requested, "device_peak_bytes": requested}
    failures = saved.setdefault(
        "teacher_limits" if kind == "teacher" else "capacity_limits", []
    )
    if failed not in failures:
        failures.append(failed)
    saved.pop("in_progress", None)
    save_progress(config, store, saved, state["target_sequence"], state["pool"])
    mark_capacity_samples(config, store, saved)
    store.event(
        "measure",
        f"{probe.get('sequence', '?')} tokens exceed this GPU's largest buffer"
        " · measuring smaller sizes",
    )
    return True


def count_teacher_try(saved):
    """An asked teacher length (teacher_wanted) whose measuring failed or was
    stopped by the memory guard: counted, so it is not asked without end.
    An interruption (the agent came back, battery, heat) is not a failure
    and is not counted."""
    size = saved.get("in_progress") or {}
    length = size.get("teacher_sequence")
    if size.get("kind") != "teacher" or length not in saved.get("teacher_wanted", []):
        return False
    tries = saved.setdefault("teacher_tries", {})
    tries[str(length)] = tries.get(str(length), 0) + 1
    return True


def record_capacity_stop(store, saved):
    """Only total capacity is permanent. A stop the probe caused while other
    apps held memory says what the size costs, not that it never fits: the
    size is held until that much memory is free again.

    One that filled the graphics card is held by what the card had free
    (still_held). By system memory it was free again at once: with a
    conversation too long for a 12 GB card the same size was tried in every
    idle gap, the model loaded for it each time, and nothing ever trained.
    While nothing measured can train there is no smaller size to go on with,
    and one that failed alone on the card is not held: a game that took 7 GB
    for ten minutes would have kept a whole card from learning for a day."""
    from .calibration_state import can_train, policy_key

    if count_teacher_try(saved):
        store.set("calibration", saved)
    size = saved.get("in_progress")
    state = saved.get("progress") or {}
    if saved.get("loading"):
        # Also with rows: those of settings since changed (an update) are only
        # dropped once the new load is through.
        record_load_stop(store, saved)
        return
    if not size or not state.get("target_sequence"):
        return
    config = (
        Config.for_model(store.root, store.model_key)
        if store.model_key
        else Config.load(store.root)
    )
    if state.get("policy") != policy_key(config):
        return
    stop = saved.get("memory_stop") or {}
    reason = stop.get("stop_reason") or {}
    observed = reason.get("observed") or {}
    own_bytes = observed.get("tree_rss_bytes") or 0
    total = stop.get("total", 0)
    card = full_card(reason)
    if not card and (not total or not own_bytes):
        return
    kind = size.get("kind", "sequence")
    probe = {k: v for k, v in size.items() if k not in {"kind", "phase", "alone"}}
    # The probe accounts for the whole drop from the headroom it started with.
    drop = (reason.get("baseline") or {}).get("available", 0) - observed.get(
        "available", 0
    )
    if any(c.get("memory_total") == total for c in observed.get("vram") or []):
        # A card without memory of its own (memory.shares_system_memory):
        # what the probe put there is gone from `available`, not in its RSS.
        own_bytes = max(own_bytes, drop)
    if (
        card
        and size.get("phase") in CARD_PHASES
        and (not size.get("alone") or can_train(config, saved))
    ):
        hold(saved, probe | {
            "kind": kind,
            "needed_bytes": own_bytes,
            "card_free_bytes": card,
            "alone": bool(size.get("alone")),
            "at": time.time(),
        })
    elif card:
        return
    elif own_bytes > absolute_capacity(config, total):
        key = "teacher_limits" if kind == "teacher" else "capacity_limits"
        failed = probe | {"host_peak_bytes": own_bytes, "device_peak_bytes": 0}
        failures = saved.setdefault(key, [])
        if failed not in failures:
            failures.append(failed)
    elif size.get("phase") in SIZED_PHASES and 0 < drop <= 2 * own_bytes:
        # Loading, export and evaluation cost the same at every size; a stop
        # there has nothing to shrink and simply retries later. A sized
        # probe that caused at least half the drop holds the size until the
        # whole drop is free again (live: a 4096 stop while paging recorded
        # nothing and was probed again); measuring then completes at the
        # largest size that fit. Something else taking most of it: a retry.
        hold(saved, probe | {"kind": kind, "needed_bytes": max(own_bytes, drop)})
    else:
        return
    saved.pop("in_progress", None)
    save_progress(config, store, saved, state["target_sequence"], state["pool"])
    mark_capacity_samples(config, store, saved)


def hold(saved, entry):
    """Leave a size memory stopped alone for now (still_held), and count it."""
    from .calibration_state import held_key

    held = saved.setdefault("held", [])
    if entry.get("card_free_bytes"):
        # The longer sizes the card had no room for wait for this one, and are
        # over with it: a day later each ended on its own, and the model was
        # loaded for a size that the next one still held.
        for h in held:
            if h.get("card_free_bytes"):
                h["at"] = entry["at"]
    held.append(entry)
    retries = saved.setdefault("held_retries", {})
    retries[held_key(entry)] = retries.get(held_key(entry), 0) + 1


# What a stop while loading recorded holds this long at most: the model's
# settings or the packages may have changed since, and only a load can tell.
LOAD_STOP_SECONDS = 86400


def record_load_stop(store, saved):
    """Stopped before its first probe, while loading the model: every try
    loads the same model, so one with no more memory free is stopped the same
    way. Live, on a 24 GB Mac with about 9 GB free, that was three tries of
    an 8 GB model in four minutes, two at critical pressure. What the load
    reached is kept, and measuring waits until that much is free, or for
    LOAD_STOP_SECONDS (_measure)."""
    stop = saved.get("memory_stop") or {}
    reason = stop.get("stop_reason") or {}
    observed = reason.get("observed") or {}
    own_bytes = observed.get("tree_rss_bytes") or 0
    drop = (reason.get("baseline") or {}).get("available", 0) - observed.get(
        "available", 0
    )
    # As for a held size: only when the load caused at least half the drop.
    if own_bytes and 0 < drop <= 2 * own_bytes:
        # What else went may be another program's, which the next load does not
        # need: at first only the load's own memory is waited for. A load that
        # this let through and that was stopped again needed the whole drop.
        again = "load_stopped_bytes" in saved
        saved["load_stopped_bytes"] = int(max(own_bytes, drop) if again else own_bytes)
        saved["load_stopped_at"] = time.time()
        store.set("calibration", saved)


# Phases whose memory grows with the probed length.
SIZED_PHASES = {"teacher", "train"}
# On the card a probe's check can be what takes the most: it holds a second
# model beside the one that trained, and reads and answers at the probed
# length too.
CARD_PHASES = SIZED_PHASES | {"evaluate"}


def full_card(reason):
    """What the graphics cards had free before a run that one of them ended
    by running full; None when it was no card. (The guard calls a card with
    nothing left "critical_pressure".)"""
    cards = (reason.get("observed") or {}).get("vram") or []
    before = (reason.get("baseline") or {}).get("vram") or []
    full = reason.get("rule") == "device_exhausted" or any(
        card.get("memory_free", 1) <= 0 for card in cards
    )
    return sum(card.get("memory_free", 0) for card in before) or None if full else None


def card_stop(saved, exc, config):
    """The memory stop that an accelerator's out-of-memory error is while a
    size is measured, or None. As an error it ended a pressed Deep Dream, and
    an automatic one tried the same size again after ever longer waits; as a
    stop, the size is held and the smaller ones stand. While nothing measured
    can train there is no smaller one (record_capacity_stop), and a model
    that could not even be loaded is no size at all, also when an interrupted
    run left one in progress: both stay the error that says what to do."""
    from ..memory import MemoryPressure, saved_sample, stopped_sample
    from .calibration_state import can_train

    size, before = saved.get("in_progress") or {}, saved.get("memory_baseline")
    if not (
        device_full(exc)
        and not saved.get("loading")
        and saved.get("rows")
        and (not size.get("alone") or can_train(config, saved))
        and size.get("phase") in CARD_PHASES
        and (before or {}).get("vram")
    ):
        return None
    before = saved_sample(before)
    return MemoryPressure(stopped_sample(before, "device_exhausted", baseline=before))


def _calibrate(config, root, lengths):
    from ..platform.locking import acquire

    with (root / "worker.lock").open("a+", encoding="utf-8") as lease:
        acquire(lease)
        from ..artifacts.storage import admit_storage, collect_scratch
        from ..platform import current

        store = (
            Store(root).scoped(config.model_key) if config.model_key else Store(root)
        )
        collect_calibration(root, store, leased=True)
        collect_scratch(store)
        admit_storage(config, store, current(), calibration=True)
        saved = store.get("calibration") or {}
        if saved.pop("loading", None):
            # Left by a load that ended without measuring. A stop from here to
            # the next load (a GGUF's conversion) is not that load's.
            store.set("calibration", saved)
        if config.model_key:
            from ..models.registry import prepare

            prepare(config, Store(root).scoped(config.model_key), current())
        return _measure(config, root, lengths)


def collect_calibration(root, store, *, leased=False):
    """Remove this installation's abandoned calibration files under its lease."""
    import shutil

    from ..platform.locking import acquire

    if not leased:
        with (root / "worker.lock").open("a+", encoding="utf-8") as lease:
            try:
                acquire(lease)
            except BlockingIOError:
                return
            return collect_calibration(root, store, leased=True)
    from ..artifacts.storage import artifact_roots

    for old in (
        old
        for directory in artifact_roots(root)
        for old in directory.glob("calibration-*")
    ):
        marker = old / "songe_calibration.json"
        if old.is_symlink() or not marker.is_file():
            continue
        try:
            identity = json.loads(marker.read_text(encoding="utf-8")).get(
                "installation_id"
            )
        except (ValueError, OSError):
            continue
        if identity == store.get("installation_id"):
            shutil.rmtree(old)


def _measure(config, root, lengths):
    from ..backends import choose
    from ..memory import TrainingPlatform, admit
    from ..platform import Rooted, current
    from ..schedule import probe
    from .calibration_state import (
        bounded,
        bracket,
        can_train,
        measure_pool,
        policy_key,
        still_held,
    )
    from .fuse import candidate_kind, evaluation_model, export_candidate
    from .measurement import Meter
    from .prompts import paired_prompts
    from .sizing import PressureHistory

    policy = replace(config)
    store = Store(root).scoped(config.model_key) if config.model_key else Store(root)
    from .prompts import serve_as, served_switches

    serve_as(served_switches(store))  # sizes are measured on the prompts trained on
    collect_calibration(root, store, leased=True)
    platform = Rooted(TrainingPlatform(current(), policy), root)
    hardware = probe(platform)
    if not hardware.available:
        raise ValueError(
            "Hardware probes are unavailable; calibration requires live memory telemetry"
        )
    saved = store.get("calibration") or {}
    previous_policy = (saved.get("progress") or {}).get("policy")
    if saved.get("model", policy.model) != policy.model:
        saved = {}
    elif previous_policy and previous_policy != policy_key(policy):
        # Measured under other settings (an update changed them). What a stop
        # while loading said of this model holds as before.
        saved = {k: saved[k] for k in ("load_stopped_bytes", "load_stopped_at") if k in saved}
    rows = [
        r
        for r in saved.get("rows", [])
        if "host_peak_bytes" in r and "device_peak_bytes" in r
    ]
    failures = saved.get("capacity_limits", [])
    history = PressureHistory(store.get("memory_pressure_history", {}))
    baseline = admit(platform, 0, 0, pressure_data=history.data)
    margin = history.margin_for(baseline)
    # A held size is tried again once what it needs is free.
    saved["held"] = [
        h for h in saved.get("held", []) if still_held(h, baseline, margin)
    ]
    previous_memory = saved.get("memory_baseline") or {}
    if previous_memory and (
        previous_memory.get("total") != baseline.total
        or [
            (a.get("kind"), a.get("memory_total"))
            for a in previous_memory.get("vram", [])
        ]
        != [(a.kind, a.memory_total) for a in baseline.vram]
    ):
        saved, rows, failures = {}, [], []
    smallest = saved.get("minimum_sequence")
    holding = held(saved, "sequence")
    if smallest and holding and not can_train(policy, {"rows": rows}):
        # With nothing measured yet that can train, the sizes left to probe
        # below a held one depend only on the smallest prompt this tokenizer
        # allows (saved by the last run), not on the pool's target. When none
        # is left (bounded), loading the model (8 GB for a 4B in bf16) only
        # finds that out: live, 6 of 22 such loads on a 24 GB Mac were stopped
        # by the memory guard, 3 at critical pressure.
        if bounded(policy, saved, *bracket(policy, rows, failures + holding)):
            raise waiting_for_held(saved, baseline, margin)
    stopped = saved.get("load_stopped_bytes")
    recent = 0 <= time.time() - saved.get("load_stopped_at", 0) < LOAD_STOP_SECONDS
    if stopped and recent and stopped + margin > baseline.available:
        # The last try was stopped while loading (record_load_stop); with no
        # more memory free, this one would be stopped the same way.
        raise waiting_for_memory(stopped, baseline, margin)
    # A stop from here to the first save_progress is the load's.
    store.set("calibration", (store.get("calibration") or {}) | {"loading": True})
    # Python 3.11/3.12's Windows monotonic clock can round short probes to zero.
    # Use the high-resolution performance counter for measured phase costs.
    loading = time.perf_counter()
    backend_type = choose(policy, platform)
    with Meter(platform, baseline, interval=policy.guard_min_interval) as load_meter:
        backend = backend_type(
            replace(policy, response_tokens=1, token_chunk=1, accumulation=1),
            lambda: None,
        )
    load_seconds = time.perf_counter() - loading
    backend.prepare()
    smallest_step = {
        "id": "calibration",
        "conversation": "calibration",
        "split": "train",
        "context": [{"role": "user", "content": "Read."}],
        "hindsight": [{"role": "user", "content": "Be concise."}],
        "tools": [],
    }
    prompts = paired_prompts(
        backend.tokenizer,
        smallest_step,
        replace(policy, response_tokens=1, hindsight_tokens=1),
        check_length=False,
    )
    # The smallest useful context is measured from this tokenizer's real template.
    minimum = len(prompts[0]) + 1
    # Summaries are frozen-base forwards too. Their memory is measured, cached,
    # and included in the admission envelope alongside teacher/train/export.
    with Meter(platform, baseline, backend, policy.guard_min_interval) as summarizing:
        samples, target, pool = measure_pool(policy, store, backend.tokenizer)
    teacher_target = max((s["teacher_sequence"] for s in samples), default=0)
    backend.sample = full_length_sampler(backend)
    # Explicit calibration without experience still measures the requested
    # grid. With experience, its intact token distribution sets the goal.
    target = target or max(
        (n for n in lengths if n <= policy.max_sequence), default=minimum
    )
    target = max(minimum, target)
    kind = candidate_kind(policy, platform)
    saved = saved | {
        "model": policy.model,
        "artifact_kind": kind,
        "rows": rows,
        "capacity_limits": failures,
        "samples": samples,
        "teacher_target_sequence": teacher_target,
        "minimum_sequence": minimum,
        "hardware": hardware.dict(),
        "memory_baseline": asdict(baseline),
    }
    for key in ("load_stopped_bytes", "load_stopped_at"):
        saved.pop(key, None)  # this load got through
    save_progress(policy, store, saved, target, pool)
    if saved["progress"]["complete"]:
        # Existing measurements may already cover a changed pool. Learn its
        # lengths and record impossible revisions without repeating GPU work.
        saved["budget"] = derive(
            rows,
            baseline.total * policy.memory_fraction / 1e9,
            policy.accumulation,
            policy.response_tokens,
            device_free_gb=min(
                (a.memory_total / 1e9 for a in baseline.vram), default=float("inf")
            ),
        )
        save_progress(policy, store, saved, target, pool)
        mark_capacity_samples(policy, store, saved)
        for key in derive_keys():
            setattr(config, key, saved["budget"][key])
        config.save(root)
        return rows
    phases = {"load": load_meter.result(), "summary": summarizing.result()}
    from ..artifacts.storage import admit_storage, artifact_root

    admit_storage(policy, store, platform, calibration=True)
    with tempfile.TemporaryDirectory(
        prefix="calibration-", dir=artifact_root(policy, store)
    ) as directory:
        work = Path(directory)
        write_json(
            work / "songe_calibration.json",
            {"installation_id": store.get("installation_id")},
        )
        artifact = work / ("artifact.gguf" if kind.startswith("gguf-") else "artifact")
        room = card_room(platform)
        while size := next(
            probe_sizes(
                policy,
                minimum,
                lengths,
                target,
                [r for r in rows],
                failures + held(saved, "sequence"),
            ),
            None,
        ):
            length, response, chunk, batch = size
            saved["in_progress"] = dict(
                zip(
                    ("sequence", "response_tokens", "token_chunk", "accumulation"),
                    size,
                    strict=True,
                )
            ) | {"kind": "sequence", "phase": "setup"}

            def phase(name):
                saved["in_progress"]["phase"] = name
                save_progress(policy, store, saved, target, pool)

            phase("setup")
            # Each size is measured on its own. Blocks the last one freed stay
            # with the allocator and the card counts them as used: live (RTX
            # 5070 Ti, qwen3:4b), 511 tokens took 7.9 GB as the third size of
            # a run and 509 tokens 9.5 GB as the eighth.
            gc.collect()
            release_cached_device_memory()
            saved["in_progress"]["alone"] = alone(platform, room)
            admit(
                platform,
                0,
                0,
                pressure_data=store.get("memory_pressure_history", {}),
            )
            backend.reset_peak_memory()
            backend.config = replace(
                policy,
                max_sequence=length,
                response_tokens=response,
                token_chunk=chunk,
                accumulation=batch,
                hindsight_tokens=1,
                # Two optimizer updates are measured, not a Dream's passes.
                passes=1,
            )
            tokens = backend.tokenizer.encode(
                "Read this short local calibration passage. ",
                add_special_tokens=False,
            )
            prompt = (tokens * (length // len(tokens) + 1))[: length - response]
            # Construct a synthetic sample of the measured size. Production
            # samples are never shortened to fit this calibration geometry.
            low, high = 0, len(prompt)
            while low < high:
                mid = (low + high + 1) // 2
                trial = smallest_step | {
                    "context": [
                        {
                            "role": "user",
                            "content": backend.tokenizer.decode(prompt[:mid]),
                        }
                    ]
                }
                pair = paired_prompts(
                    backend.tokenizer, trial, backend.config, check_length=False
                )
                if len(pair[0]) + response <= length:
                    low = mid
                else:
                    high = mid - 1
            step = smallest_step | {
                "context": [
                    {
                        "role": "user",
                        "content": backend.tokenizer.decode(prompt[:low]),
                    }
                ]
            }
            student, teacher = paired_prompts(backend.tokenizer, step, backend.config)
            # Long real teachers are measured on their own ladder below, so
            # one long conversation cannot make every probe large.
            full_student, measured_teacher = student, teacher
            backend.reset_peak_memory()
            phase("teacher")
            with Meter(
                platform, baseline, backend, policy.guard_min_interval
            ) as teaching:
                y, _, stats = backend.sample(prompt, seed=7613)
                start = time.perf_counter()
                # Includes the full-context gate forward, conservatively.
                backend.compare(full_student, measured_teacher, y)
                forward = time.perf_counter() - start
                teaching.sample()
            backend.reset_peak_memory()
            phase("train")
            with Meter(
                platform, baseline, backend, policy.guard_min_interval
            ) as training:
                start = time.perf_counter()
                # Two optimizer updates measure both lazy optimizer allocation
                # and steady work, using the actual serial microbatch loop.
                training_work = work / "training"
                backend.train(
                    [step] * (2 * batch),
                    [],
                    training_work,
                    lambda *_: None,
                )
                step_seconds = (time.perf_counter() - start) / 2 + forward * batch
                training.sample()
                # Measurements need no resumable checkpoints after this row.
                if training_work.exists():
                    shutil.rmtree(training_work)
            row_phases = phases | {
                "teacher": teaching.result(),
                "train": training.result(),
            }
            if kind != "mlx-adapter" and "export" not in phases:
                backend.save(work / "adapter")
                settle(backend)
                phase("export")
                with Meter(
                    platform, baseline, backend, policy.guard_min_interval
                ) as exporting:
                    export_candidate(
                        policy,
                        kind,
                        work / "adapter",
                        artifact,
                        platform,
                        lambda: None,
                    )
                phases["export"] = exporting.result()
                row_phases["export"] = phases["export"]
            if kind in {"mlx-fused", "gguf-full"}:
                settle(backend)
                phase("evaluate")
                with Meter(
                    platform, baseline, backend, policy.guard_min_interval
                ) as evaluating:
                    model = evaluation_model(
                        policy, kind, artifact, platform, lambda: None
                    )
                    fused = backend_type(
                        replace(backend.config, model=str(model)),
                        lambda: None,
                        train=False,
                    )
                    fused.sample = full_length_sampler(fused)
                    fused.kl_from(backend, student, teacher, y)
                    fused.sample(student, seed=7613)
                    evaluating.sample()
                    del fused
                    gc.collect()
                row_phases["fused_evaluation"] = evaluating.result()
            row = {
                "sequence": length,
                "response_tokens": response,
                "token_chunk": chunk,
                "accumulation": batch,
                "load_seconds": load_seconds,
                "student_prompt_tokens": len(student),
                "teacher_prompt_tokens": len(measured_teacher),
                "teacher_sequence": len(measured_teacher) + response,
                "sample_max_tokens": response,
                "generation_tps": stats.generation_tps,
                "prefill_tps": stats.prompt_tps,
                "step_seconds": step_seconds,
                "forward_seconds": forward,
                "peak_memory_gb": backend.peak_memory() / 1e9,
                "phase_peaks": row_phases,
                **{
                    resource + "_peak_bytes": max(
                        p[resource + "_peak_bytes"] for p in row_phases.values()
                    )
                    for resource in ("host", "device")
                },
            }
            absolute_host = absolute_capacity(policy, baseline.total)
            if row["host_peak_bytes"] > absolute_host or any(
                row["device_peak_bytes"] > a.memory_total for a in baseline.vram
            ):
                # Total capacity is evidence. Today's available RAM, paging,
                # battery and traffic are transient and never create a bound.
                failures.append(row)
            else:
                rows.append(row)
                saved["budget"] = derive(
                    rows,
                    min(
                        absolute_host / 1e9,
                        hardware.total_gb * policy.memory_fraction,
                    ),
                    policy.accumulation,
                    policy.response_tokens,
                    device_free_gb=min(
                        (a.memory_total / 1e9 for a in baseline.vram),
                        default=float("inf"),
                    ),
                )
            saved.pop("in_progress", None)
            save_progress(policy, store, saved, target, pool)
            print(json.dumps(row), flush=True)
    if not rows:
        if held(saved, "sequence"):
            # Every size left is held until the memory it needs is free again
            # (record_capacity_stop): a wait, not something this model cannot
            # do. As a ValueError it was kept as the model's capability error,
            # and the same one on the next try marked it unsupported for good.
            raise waiting_for_held(saved, baseline, margin)
        raise ValueError("max_sequence cannot fit this tokenizer's prompts")
    measure_teachers(
        policy, store, saved, backend, platform, baseline, target, pool, teacher_target, room
    )
    mark_capacity_samples(policy, store, saved)
    for key in derive_keys():
        if key in saved.get("budget", {}):
            setattr(config, key, saved["budget"][key])
    config.save(root)
    return rows


def card_room(platform):
    """What the graphics cards have free now."""
    from ..memory import snapshot

    return sum(card.memory_free for card in getattr(snapshot(platform), "vram", ()))


def alone(platform, room):
    """Whether the card has as much free for the next size as it had for the
    first (`room`): what does not fit then did not meet what earlier sizes
    left there (still_held)."""
    return card_room(platform) >= room - 2e8


def held(saved, kind):
    return [h for h in saved.get("held", []) if h.get("kind") == kind]


def waiting_for_held(saved, baseline, margin):
    sizes = held(saved, "sequence")
    if card := [h["card_free_bytes"] for h in sizes if h.get("card_free_bytes")]:
        return waiting_for_memory(0, baseline, margin, min(card))
    return waiting_for_memory(min(h["needed_bytes"] for h in sizes), baseline, margin)


def waiting_for_memory(need, baseline, margin, card=0):
    """A memory stop like the guard's, so the child exits with MEMORY_EXIT and
    the scheduler waits and tries again as after one. As an error it counted
    as failed measuring: retries up to a day apart however much memory was
    free by then, and a pressed Deep Dream that "did not finish"."""
    from ..memory import MemoryPressure, stopped_sample

    prediction = {"peak_bytes": need, "device_peak_bytes": card, "margin_bytes": margin}
    wait = MemoryPressure(
        stopped_sample(
            baseline, "admission_prediction", baseline=baseline, prediction=prediction
        )
    )
    wait.args = (
        f"measuring waits for more than {card / 1e9:.1f} GB free on the graphics card"
        if card
        else f"measuring waits for {need / 1e9:.1f} GB of free memory",
    )
    return wait


def next_teacher(saved, teacher_target):
    """Double the measured teacher length toward the longest real one; bisect
    below a total-capacity limit or a size held for lack of free memory."""
    from .calibration_state import close_enough, teacher_measured, teacher_wanted

    wanted = teacher_wanted(saved)
    if wanted:
        return wanted[0]
    measured = teacher_measured(saved)
    if measured >= teacher_target:
        return None
    bound = min(
        (
            r["teacher_sequence"]
            for r in saved.get("teacher_limits", []) + held(saved, "teacher")
        ),
        default=None,
    )
    if bound is None:
        return min(teacher_target, max(2 * measured, measured + 1))
    if close_enough(measured, bound):
        return None
    return min(teacher_target, (measured + bound) // 2)


def measure_teachers(
    policy, store, saved, backend, platform, baseline, target, pool, teacher_target, room=0
):
    """Frozen gate forwards over long real conversations, measured on their
    own: samples whose teacher does not fit today's free memory wait."""
    from .measurement import Meter

    tokens = backend.tokenizer.encode(
        "Read this short local calibration passage. ", add_special_tokens=False
    )
    y = (tokens * (policy.response_tokens // len(tokens) + 1))[: policy.response_tokens]
    while length := next_teacher(saved, teacher_target):
        release_cached_device_memory()
        saved["in_progress"] = {
            "teacher_sequence": length,
            "kind": "teacher",
            "phase": "teacher",
            "alone": alone(platform, room),
        }
        save_progress(policy, store, saved, target, pool)
        prompt = (tokens * (length // len(tokens) + 1))[: max(1, length - len(y))]
        backend.reset_peak_memory()
        start = time.perf_counter()
        with Meter(platform, baseline, backend, policy.guard_min_interval) as meter:
            backend.teacher_hidden(prompt, y)
            meter.sample()
        result = meter.result()
        row = {
            "teacher_sequence": length,
            "seconds": time.perf_counter() - start,
            "host_peak_bytes": result["host_peak_bytes"],
            "device_peak_bytes": result["device_peak_bytes"],
        }
        getattr(backend, "release", lambda: None)()
        if row["host_peak_bytes"] > absolute_capacity(policy, baseline.total) or any(
            row["device_peak_bytes"] > a.memory_total for a in baseline.vram
        ):
            saved.setdefault("teacher_limits", []).append(row)
        else:
            saved.setdefault("teacher_rows", []).append(row)
        saved.pop("in_progress", None)
        save_progress(policy, store, saved, target, pool)
        print(json.dumps(row), flush=True)


def release_cached_device_memory():
    """Give the accelerator back the blocks this process's PyTorch allocator
    keeps but no longer uses. The card counts them as used, so a phase's
    measured extra was refused room this process held for nothing: live
    (Windows, RTX 5070 Ti 12 GB, qwen3:4b) the check found 5.36 GB free
    against 6.03 GB for its fused evaluation, and a fresh worker at the same
    step a minute later held 4.9 GB of the card instead of 6.8 and went on."""
    torch = sys.modules.get("torch")  # not imported here only to ask
    if torch is None:
        return
    for kind in ("cuda", "xpu"):
        try:
            accelerator = getattr(torch, kind)
            if accelerator.is_initialized():
                accelerator.empty_cache()
        except Exception:  # noqa: BLE001 - nothing given back; the admission decides
            pass


def settle(backend):
    """Before a part that is let in with what it adds to the loaded model
    (admit_phase). Counted from the most the part before it had taken, the
    check of the new version added nothing to the card in 10 of the 11 sizes
    measured on a 12 GB one, and 3 GB too little to the memory of a Mac."""
    gc.collect()
    release_cached_device_memory()
    getattr(backend, "release", lambda: None)()
    backend.reset_peak_memory()


def admit_phase(config, store, platform, phase):
    """Reserve the measured *additional* resources while the trunk is resident."""
    from ..memory import admit
    from .sizing import cost_model, predict

    release_cached_device_memory()
    rows = (store.get("calibration") or {}).get("rows", [])
    phases = [
        r | r["phase_peaks"][phase] for r in rows if phase in r.get("phase_peaks", {})
    ]
    size = (
        config.max_sequence,
        config.response_tokens,
        config.token_chunk,
        config.accumulation,
    )

    def extra(resource):
        model = cost_model(phases, resource)
        return (
            predict(model, size)
            if model
            else max((r[resource] for r in phases), default=0)
        )

    host = extra("extra_host_bytes")
    device = extra("extra_device_bytes")
    return admit(
        platform, host, device, pressure_data=store.get("memory_pressure_history", {})
    )


def device_full(exc):
    """The accelerator had no room for the model (torch.OutOfMemoryError, or
    the CUDA/HIP allocator's message), as when the user's model server holds
    most of the card. Not the host memory guard's stop."""
    return type(exc).__name__ == "OutOfMemoryError" or " out of memory" in str(exc).lower()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--child", action="store_true")
    p.add_argument("--model-key")
    p.add_argument("--lengths", default="256,512,1024,2048")
    args = p.parse_args()
    from ..telemetry import configure

    configure(args.data_dir)
    store = Store(args.data_dir)
    scoped = store.scoped(args.model_key) if args.model_key else store
    scoped.set("child_error", None)
    config = None
    try:
        config = (
            Config.for_model(args.data_dir, args.model_key)
            if args.model_key
            else Config.load(args.data_dir)
        )
        (_calibrate if args.child else calibrate)(
            config, args.data_dir, tuple(int(v) for v in args.lengths.split(","))
        )
    except Exception as exc:
        from ..artifacts.storage import StorageWait
        from ..memory import MemoryPressure, record_memory_stop
        from ..telemetry import failure_hint
        from ..wording import DEVICE_FULL

        if isinstance(exc, StorageWait):
            scoped.set("disk_wait", str(exc))
            return
        # The size being measured exceeds the device's largest buffer: that
        # is its capacity, so the smaller measured sizes stand.
        if args.child and record_buffer_ceiling(scoped, str(exc).encode()):
            return
        saved = scoped.get("calibration") or {}
        if args.child and config and (stop := card_stop(saved, exc, config)):
            record_memory_stop(scoped, stop, calibration=True)
            raise stop from exc
        if count_teacher_try(saved):
            scoped.set("calibration", saved)
        if isinstance(exc, MemoryPressure):
            # A wait, not an error to show. The scheduler says why it holds
            # from the last stop, and the guard's is not this one.
            scoped.set("last_memory_stop", asdict(exc.memory) | {"stop_reason": exc.reason})
            raise
        scoped.set(
            "child_error",
            DEVICE_FULL if device_full(exc) else failure_hint("Calibration", args.data_dir),
        )
        # A capability error (the architecture cannot train) is final. Anything
        # environmental (files mid-upgrade, servers, IO) is retried by the
        # scheduler before the model is marked unsupported. A ValueError is
        # final only when the next try raises the same one: a load setting
        # transformers refuses (live: a 4-bit request on an FP8 checkpoint)
        # is fixed by an update, and one such error marked the model
        # unsupported for good.
        if args.model_key and isinstance(exc, (ValueError, NotImplementedError)):
            from ..models.registry import support

            line = (str(exc).splitlines() or [type(exc).__name__])[0][:300]
            again = scoped.get("capability_error") == line
            scoped.set("capability_error", line)
            if isinstance(exc, NotImplementedError) or again:
                support(Store(args.data_dir), args.model_key, "unsupported", line)
        raise
    else:
        scoped.set("capability_error", None)


if __name__ == "__main__":
    from songe.telemetry import diagnostic_main

    diagnostic_main(main)
