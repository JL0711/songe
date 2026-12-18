"""Fake libraries and volumes only; no servers, runtimes, or user models."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from songe.artifacts import storage
from songe.config import Config
from songe.log import Store
from songe.models import ModelRef, registry
from songe.platform import Accel, Memory
from songe.storage import write_json

GB = 10**9


@pytest.fixture
def volumes(tmp_path, monkeypatch):
    internal, external = tmp_path / "internal", tmp_path / "external"
    internal.mkdir()
    external.mkdir()
    free = {internal: 900_000_000, external: 46 * GB}

    def volume(path):
        path = Path(path).resolve()
        return external if path.is_relative_to(external) else internal

    monkeypatch.setattr(storage, "volume", volume)
    monkeypatch.setattr(
        storage.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=free[volume(path)]),
    )
    store = Store(internal / "data")
    library = external / "local-llm/models"
    library.mkdir(parents=True)
    model = library / "publisher/base"
    model.mkdir(parents=True)
    (model / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"fake weights")
    config = Config(
        model=str(model),
        models_dir=str(library),
        backend="torch",
        artifact_kind="mlx-fused",
        base_identifier="fixture",
        model_ref={
            "upstream": "lmstudio",
            "serving_id": "fixture",
            "path": str(model),
            "format": "safetensors",
            "architecture": "llama",
        },
    )
    return internal, external, free, store, config


def test_preflight_sums_shared_volumes_and_checks_each_target(volumes):
    internal, external, free, _, _ = volumes
    with pytest.raises(storage.DiskSpace) as failure:
        storage.preflight(
            [(internal / "new", 2 * GB), (internal / "other", 1_200_000_000)]
        )
    assert str(failure.value) == f"Needs 3.2 GB free on {internal}; 0.9 GB available"
    storage.preflight([(external / "new", 3_200_000_000)])
    with pytest.raises(storage.DiskSpace, match=re.escape(str(internal))):
        storage.preflight([(external, 3_200_000_000), (internal, GB)])
    free[external] = GB
    with pytest.raises(storage.DiskSpace, match=re.escape(str(external))):
        storage.preflight([(external, 3_200_000_000), (internal, 1)])


@pytest.mark.parametrize("upstream", ["lmstudio", "ollama", "mlx", "vllm", "llamacpp"])
def test_artifact_volume_and_owned_cleanup(volumes, upstream):
    _, external, _, store, config = volumes
    config.upstream = upstream
    if upstream == "ollama":
        config.ollama_models_dir = config.models_dir
    scratch = storage.artifact_root(config, store)
    assert scratch.is_relative_to(external)
    if upstream in {"lmstudio", "ollama"}:
        assert not scratch.is_relative_to(Path(config.models_dir))
    assert (scratch / storage.MARKER).is_file()
    assert list(storage.artifact_roots(store.root)) == [store.root, scratch]
    assert store.path.parent == store.root
    (scratch / "large").write_text("ours", encoding="utf-8")
    foreign = scratch.with_name(".songe-foreign")
    foreign.mkdir()
    (foreign / "private").write_text("user", encoding="utf-8")
    storage.purge_roots(store)
    assert not scratch.exists()
    assert (foreign / "private").read_text(encoding="utf-8") == "user"
    assert Path(config.model).exists()
    assert store.path.exists()


def test_unmarked_collision_and_replaced_marker_are_preserved(volumes):
    _, _, _, store, config = volumes
    target = storage.artifact_root(config, store, create=False)
    target.mkdir()
    (target / "user").write_text("keep", encoding="utf-8")
    with pytest.raises(OSError, match="not owned"):
        storage.artifact_root(config, store)
    write_json(store.root / "artifact-roots.json", [str(target)])
    storage.purge_roots(store)
    assert (target / "user").read_text(encoding="utf-8") == "keep"


def test_conversion_and_lmstudio_publication_use_unindexed_volume(volumes, monkeypatch):
    from songe.models import convert
    from songe.platform import Rooted
    from songe.sleep import fuse

    _, _, _, store, config = volumes
    scratch = storage.artifact_root(config, store)
    source = Path(config.model).parent / "base.gguf"
    source.write_bytes(b"fake gguf")
    ref = ModelRef("lmstudio", "fixture", "gguf", source, "llama")
    monkeypatch.setattr(convert, "read_gguf", lambda p: SimpleNamespace(parameters=100))
    platform = Rooted(SimpleNamespace(name="test"), store.root)

    def converting(argv, **kwargs):
        out = Path(argv[-1])
        assert out.is_relative_to(scratch)
        assert not out.is_relative_to(Path(config.models_dir))
        (out / "config.json").write_text("{}", encoding="utf-8")
        (out / "model.safetensors").write_bytes(b"dense")

    converted = convert.trainable_base(
        ref, "torch", platform, runner=converting, artifact_directory=scratch
    )
    assert converted.is_relative_to(scratch / "models")
    work = scratch / "versions/night-1"
    work.mkdir(parents=True)
    write_json(
        work / "songe_work.json", {"installation_id": store.get("installation_id")}
    )
    adapter = work / "adapter"
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"adapter")
    destination = Path(config.models_dir) / "songe/candidate"

    def fusing(argv, **kwargs):
        out = Path(argv[argv.index("--save-path") + 1])
        assert out.is_relative_to(scratch)
        assert not destination.exists()
        assert not any(Path(config.models_dir).rglob("songe_fusing.json"))
        (out / "model.safetensors").write_bytes(b"fused")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(fuse, "guarded_run", fusing)
    assert (
        fuse.export_candidate(
            config, "mlx-fused", adapter, destination, platform, lambda: None
        )
        == destination
    )
    assert (destination / "model.safetensors").read_bytes() == b"fused"
    assert not any(scratch.glob(".candidate-*"))
    from songe.upstream.cleanup import purge_library

    purge_library(config, store)
    assert not destination.exists()
    assert Path(config.model).exists()


def test_calibration_staging_and_abandoned_cleanup_are_external(volumes, monkeypatch):
    from songe import backends, platform
    from songe.sleep import calibrate, measurement
    from tests.test_learning import Tokenizer

    _, _, _, store, config = volumes
    scratch = storage.artifact_root(config, store)
    config.artifact_kind = "mlx-adapter"
    config.response_tokens = config.token_chunk = config.accumulation = 1
    hardware = SimpleNamespace(
        name="test",
        memory=lambda: Memory(24 * GB, 20 * GB),
        accelerators=lambda: [],
        on_ac_power=lambda: True,
        idle_seconds=lambda: None,
        thermal=lambda: None,
    )
    monkeypatch.setattr(platform, "current", lambda: hardware)
    monkeypatch.setattr(measurement, "process_tree_bytes", lambda *a: 100)
    calls = []

    class Backend:
        def __init__(self, config, check):
            self.config, self.tokenizer = config, Tokenizer()

        def prepare(self):
            pass

        def reset_peak_memory(self):
            pass

        def peak_memory(self):
            return 100

        def sample(self, *a, **kw):
            return [1], "Read", SimpleNamespace(generation_tps=10, prompt_tps=20)

        def compare(self, *a):
            pass

        def train(self, pool, anchors, work, progress):
            calls.append(work)
            assert work.is_relative_to(scratch)
            assert (work.parent / "songe_calibration.json").is_file()
            work.mkdir()
            (work / "checkpoint").write_text("temporary", encoding="utf-8")

    monkeypatch.setattr(backends, "choose", lambda *a: Backend)
    assert calibrate._calibrate(config, store.root, ())
    assert calls and not any(scratch.glob("calibration-*"))
    for name, identity in [("own", store.get("installation_id")), ("foreign", "other")]:
        work = scratch / ("calibration-" + name)
        work.mkdir()
        write_json(work / "songe_calibration.json", {"installation_id": identity})
    calibrate.collect_calibration(store.root, store)
    assert not (scratch / "calibration-own").exists()
    assert (scratch / "calibration-foreign").exists()


def test_forget_cleans_external_evidence_and_keeps_served_weights(volumes):
    from songe.api import forget_experience

    _, _, _, store, config = volumes
    config.save(store.root)
    scratch = storage.artifact_root(config, store)
    night = store.night(None)
    work = scratch / f"versions/night-{night}"
    adapter = work / "adapter"
    adapter.mkdir(parents=True)
    write_json(
        work / "songe_work.json",
        {"night": night, "installation_id": store.get("installation_id")},
    )
    (adapter / "weights").write_text("retained", encoding="utf-8")
    (work / "snapshot.json").write_text("private evidence", encoding="utf-8")
    store.add_version(
        {
            "id": "night-1",
            "night": night,
            "created": 1,
            "identifier": "songe/test",
            "artifact": str(adapter),
            "adapter": str(adapter),
            "training_adapter": str(adapter),
        }
    )
    store.swap("night-1", None)
    forget_experience(store)
    assert not (work / "snapshot.json").exists()
    assert (adapter / "weights").read_text(encoding="utf-8") == "retained"
    assert Path(config.model).exists()


def test_the_copy_an_accepted_update_was_checked_from_is_not_kept(volumes):
    """The converted copy of an export is as large as the base (8 GB for a 4B
    model). It stayed as long as that version was in use, and the next Dream
    waited for disk space."""
    from songe.config import training_fingerprint
    from songe.schedule import base_fingerprint
    from songe.sleep.cleanup import collect_work

    _, _, _, store, config = volumes
    identity = store.get("installation_id")

    def work(status):
        record = {
            "generation": store.get("candidate_generation"),
            "configuration": training_fingerprint(config),
            "expected": store.get("current"),
            "base_fingerprint": base_fingerprint(config),
            "environment": store.get("environment_fingerprint"),
        }
        night = store.night(None, status=status, record=record)
        folder = store.root / f"versions/night-{night}"
        (folder / "adapter").mkdir(parents=True)
        (folder / "adapter/weights").write_text("learned", encoding="utf-8")
        write_json(
            folder / "songe_work.json", {"night": night, "installation_id": identity}
        )
        return night, folder

    def converted(name, source, kind="gguf"):
        copy = store.root / "models" / name
        copy.mkdir(parents=True)
        (copy / "model.safetensors").write_text("dense", encoding="utf-8")
        write_json(
            copy / "songe_conversion.json",
            {"source": str(source), "kind": kind, "installation_id": identity},
        )
        return copy

    def export(artifact, adapter):
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("served", encoding="utf-8")
        write_json(
            artifact.with_name(artifact.name + ".songe_owned.json"),
            {"installation_id": identity, "adapter": str(adapter)},
        )
        return artifact

    def version(night, artifact, adapter):
        store.add_version(
            {
                "id": f"night-{night}",
                "night": night,
                "created": night,
                "identifier": f"songe/test-{night}",
                "artifact": str(artifact),
                "adapter": str(adapter),
                "training_adapter": str(adapter),
                "kind": "gguf-full",
            }
        )

    served = Path(config.models_dir) / "publisher/base/base.gguf"
    served.write_text("the base as served", encoding="utf-8")
    base = converted("base-bf16", served)
    config.model = str(base)
    first, one = work("accepted")
    here = export(one / "scale-1.0-artifact.gguf", one / "adapter")
    version(first, here, one / "adapter")
    second, two = work("accepted")
    library = Path(config.models_dir) / config.publisher
    there = export(library / "test-night-2-scale-1.0.gguf", two / "adapter")
    version(second, there, two / "adapter")
    store.swap(f"night-{second}", None)
    checked = {
        "in the data folder": converted("one-bf16", here),
        "of that copy": converted("one-mlx", store.root / "models/one-bf16", "mlx"),
        "in the model library": converted("two-bf16", there),
    }
    # A check that was interrupted goes on from here, and reads its copy again.
    _, three = work("interrupted")
    going_on = converted("three-bf16", three / "scale-1.0-artifact.gguf")

    collect_work(store, config, protected={f"night-{first}"})
    assert not [where for where, copy in checked.items() if copy.exists()]
    assert here.is_file() and there.is_file()
    assert (one / "adapter/weights").is_file() and (two / "adapter/weights").is_file()
    assert base.is_dir() and served.is_file()
    assert going_on.is_dir()


def test_a_moved_data_folder_keeps_the_adapters_its_versions_name(volumes):
    """The versions name their adapters by full path. Where the data folder was
    moved none is found under it, and the cleanup removed the work folder with
    the adapter of the version in use."""
    from songe.sleep.cleanup import collect_work

    _, _, _, store, config = volumes
    old = store.root.parent / "before-the-move" / store.root.name
    night = store.night(None, status="accepted", record={})
    work = store.root / f"versions/night-{night}"
    (work / "adapter").mkdir(parents=True)
    (work / "adapter/weights").write_text("learned", encoding="utf-8")
    write_json(
        work / "songe_work.json",
        {"night": night, "installation_id": store.get("installation_id")},
    )
    adapter = old / f"versions/night-{night}/adapter"
    store.add_version(
        {
            "id": f"night-{night}",
            "night": night,
            "created": night,
            "identifier": f"songe/test-{night}",
            "artifact": str(old / f"versions/night-{night}/artifact"),
            "adapter": str(adapter),
            "training_adapter": str(adapter),
            "kind": "mlx-fused",
        }
    )
    store.swap(f"night-{night}", None)
    collect_work(store, config)
    assert (work / "adapter/weights").read_text(encoding="utf-8") == "learned"


def test_init_explicit_model_never_converts_or_calibrates(volumes, monkeypatch):
    from songe import agents, cli, models, platform
    from songe.backends import install
    from songe.models import discovery
    from songe.sleep import calibrate
    from songe.upstream import lmstudio

    _, _, _, store, config = volumes
    hardware = SimpleNamespace(
        accelerators=lambda: [Accel("cuda", "fake")],
        service=lambda: SimpleNamespace(available=lambda: True),
    )
    monkeypatch.setattr(platform, "current", lambda: hardware)
    monkeypatch.setattr(cli, "detect_agent_binding", lambda: ("", ""))
    monkeypatch.setattr(lmstudio, "find_lms", lambda: "fake-lms")
    monkeypatch.setattr(
        discovery, "lmstudio_downloads", lambda: Path(config.models_dir)
    )
    ref = ModelRef(**(config.model_ref | {"path": Path(config.model)}))
    monkeypatch.setattr(discovery, "lmstudio", lambda **kw: [ref])
    monkeypatch.setattr(discovery, "loaded_lmstudio", lambda refs, *a: refs)
    monkeypatch.setattr(install, "plan", lambda *a: [])
    monkeypatch.setattr(install, "conversion_plan", lambda *a: [])
    monkeypatch.setattr(cli.shutil, "which", lambda *a: None)
    monkeypatch.setattr(agents, "proposed", lambda *a, **kw: [])
    monkeypatch.setattr(cli, "finish_initialization", lambda *a: None)

    def forbidden(*a, **kw):
        raise AssertionError("init must defer heavy model work to the first idle gap")

    monkeypatch.setattr(calibrate, "calibrate", forbidden)
    monkeypatch.setattr(calibrate, "_calibrate", forbidden)
    monkeypatch.setattr(models, "trainable_base", forbidden)
    assert (
        cli.main(
            [
                "--data-dir",
                str(store.root),
                "init",
                "--model",
                config.model,
                "--upstream",
                "lmstudio",
                "--yes",
            ]
        )
        == 0
    )
    saved = Config.load(store.root)
    assert not saved.calibration_available
    assert registry.entries(store)[0]["support"] == "pending"
    assert not (store.root / "calibration.json").exists()


async def test_first_idle_gap_preflights_then_measures_and_retries(
    volumes, monkeypatch
):
    from songe import schedule
    from songe.api import snapshot
    from tests.test_schedule import good

    _, external, free, store, config = volumes
    config.save(store.root)
    registry.migrate(config, store)
    hardware = SimpleNamespace(
        name="test",
        memory=lambda: Memory(24 * GB, 20 * GB),
        accelerators=lambda: [Accel("cuda", "fake", 8 * GB, 8 * GB)],
        keep_awake=lambda pid: None,
    )
    parked, launched = [], []

    async def park(on_snapshot):
        parked.append(True)
        on_snapshot([])

    scheduler = schedule.ModelScheduler(
        config, store, SimpleNamespace(park=park), hardware
    )
    scheduler.last_traffic -= 2000
    monkeypatch.setattr(schedule, "probe", lambda *a: good())
    monkeypatch.setattr(schedule, "guard", lambda *a, **kw: None)
    monkeypatch.setattr(
        storage, "phase_requirements", lambda *a, **kw: [(external, 3_200_000_000)]
    )

    async def spawn(*args, **kwargs):
        launched.append(args)
        return SimpleNamespace(pid=12345, returncode=None)

    monkeypatch.setattr(schedule.asyncio, "create_subprocess_exec", spawn)
    free[external] = 900_000_000
    await scheduler.tick()
    assert not parked and not launched
    assert scheduler.reason == f"Needs 3.2 GB free on {external}; 0.9 GB available"
    assert (
        snapshot(config, store, scheduler, live=True)["models"][0]["reason"]
        == scheduler.reason
    )
    assert registry.entries(store)[0]["support"] == "pending"
    free[external] = 46 * GB
    await scheduler.tick()
    assert len(launched) == 1 and "songe.sleep.calibrate" in launched[0]
    assert scheduler.calibrating
    assert store.get("disk_wait") is None
    await scheduler.guard_task


@pytest.mark.parametrize("answer", ["not read", "read", "check failed"])
async def test_a_gguf_nothing_here_can_train_does_not_wait_for_disk(
    volumes, monkeypatch, answer
):
    """Live (Windows, fresh install): deepseek-coder-v2:16b, a deepseek2 GGUF
    transformers does not read, was "Not supported yet · deepseek2" in
    `songe models`, yet its Deep Dream waited for 163.8 GB of free disk to
    convert it ("Free up disk space"): a conversion that could never run.
    Whether it can train is asked first, from the file. An answer that says
    nothing (it reads, no torch to tell, the check failed) waits as before."""
    pytest.importorskip("gguf")
    from songe import schedule
    from songe.api import snapshot
    from songe.models import convert
    from songe.wording import gguf_untrainable, model_problem, status_lines
    from tests.crossplatform_helpers import write_gguf
    from tests.test_schedule import good

    _, external, free, store, config = volumes
    source = write_gguf(
        Path(config.models_dir) / "deepseek-coder-v2-16b.gguf", architecture="deepseek2"
    )
    config.model = str(source)
    config.model_ref |= {"path": str(source), "format": "gguf", "architecture": "deepseek2"}
    config.save(store.root)
    registry.migrate(config, store)
    model = registry.entries(store)[0]["id"]
    hardware = SimpleNamespace(
        name="test",
        memory=lambda: Memory(24 * GB, 20 * GB),
        accelerators=lambda: [Accel("cuda", "fake", 8 * GB, 8 * GB)],
        keep_awake=lambda pid: None,
    )
    scheduler = schedule.ModelScheduler(config, store, SimpleNamespace(), hardware)
    scheduler.last_traffic -= 2000
    monkeypatch.setattr(schedule, "probe", lambda *a: good())
    monkeypatch.setattr(
        storage, "phase_requirements", lambda *a, **kw: [(external, 163_800_000_000)]
    )
    free[external] = 113_400_000_000
    launched, asked = [], []

    async def spawn(*args, **kwargs):
        launched.append(args)

    monkeypatch.setattr(schedule.asyncio, "create_subprocess_exec", spawn)
    run = subprocess.run

    def child(argv, **kwargs):
        if argv[-1] != str(source):
            return run(argv, **kwargs)
        # The child that asks transformers about the file: torch stays out
        # of the service's own process.
        asked.append(argv[0])
        codes = {"not read": convert.UNREADABLE, "read": 0, "check failed": 1}
        return SimpleNamespace(returncode=codes[answer])

    monkeypatch.setattr(subprocess, "run", child)
    store.set("requested_model", model)  # Dream pressed on its page
    store.set("requested_sleep", True)
    await scheduler.tick()
    assert not launched
    row = registry.find(store, model)
    status = dict(status_lines(snapshot(config, store, scheduler, live=True)))
    if answer != "not read":
        assert row["support"] == "pending"
        assert scheduler.reason == f"Needs 163.8 GB free on {external}; 113.4 GB available"
        assert status["now"].startswith("Waiting for disk space")
        return
    assert row["support"] == "unsupported"
    assert row["reason"] == gguf_untrainable("deepseek2")
    assert asked == [sys.executable]  # once, before any disk was asked for
    assert store.scoped(model).get("disk_wait") is None
    assert "disk" not in (status["now"] + status["next"]).lower()
    assert "disk" not in str(await scheduler.sleep_wait())
    listed = snapshot(config, store, scheduler, live=True)["models"][0]
    assert model_problem(listed) == (
        "Songe cannot train deepseek2 from a GGUF file · it keeps teaching it with notes."
    )
    # The pressed Deep Dream ends in the note saying why, its request used up.
    assert store.scoped(model).get("dream_stopped")["detail"] == row["reason"]
    assert store.get("requested_model") is None and not store.get("requested_sleep")


@pytest.mark.parametrize(
    "module,args",
    [
        ("songe.sleep.calibrate", ["--child"]),
        ("songe.sleep.worker", ["--child"]),
        ("songe.models.worker", ["gguf", "missing.gguf", "missing-out"]),
    ],
)
def test_child_traceback_is_only_in_log(tmp_path, module, args):
    root = tmp_path / "data"
    root.mkdir()
    # Fail before any model or hardware work.
    (root / "config.toml").write_text("upstream_timeout = -1\n", encoding="utf-8")
    argv = [sys.executable, "-m", module, *args]
    if module != "songe.models.worker":
        argv += ["--data-dir", str(root)]
    else:
        # Argument validation fails before importing torch or loading weights.
        argv = [
            sys.executable,
            "-c",
            "from songe.telemetry import diagnostic_main; "
            "from songe.models.worker import convert; "
            "diagnostic_main(lambda: convert('mlx', None, None))",
        ]
    env = os.environ | {"SONGE_DIAGNOSTICS_DIR": str(root)}
    if module == "songe.models.worker":
        argv[-1] = "import sys; sys.platform='linux'; " + argv[-1]
    result = subprocess.run(argv, capture_output=True, env=env)
    assert result.returncode == 1
    assert b"Traceback" not in result.stderr + result.stdout
    assert b"songe doctor" in result.stderr
    log = (root / "songe.log").read_text(encoding="utf-8")
    assert "Traceback" in log
    assert "ValueError" in log or "RuntimeError" in log


def test_measured_tensor_budget_uses_artifact_and_database_volumes(volumes):
    _, external, free, store, config = volumes
    model = Path(config.model)
    header = json.dumps(
        {
            "layer.weight": {
                "dtype": "BF16",
                "shape": [40000, 40000],
                "data_offsets": [0, 3_200_000_000],
            }
        }
    ).encode()
    (model / "model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header
    )
    config.model_ref["format"] = "mlx"
    dense, adapter = storage.tensor_sizes(model, config.rank)
    assert dense == 3_200_000_000
    assert adapter == config.rank * 80000 * 4
    requirements = storage.phase_requirements(
        config, store, SimpleNamespace(), calibration=True
    )
    assert requirements[0][0].is_relative_to(external)
    assert requirements[0][1] >= dense + adapter
    assert (store.root, store.path.stat().st_size) in requirements
    storage.admit_storage(config, store, SimpleNamespace(), calibration=True)
    free[external] = 900_000_000
    with pytest.raises(storage.DiskSpace):
        storage.admit_storage(config, store, SimpleNamespace(), calibration=True)
    assert "GB free" in store.get("disk_wait")


def test_resumed_night_does_not_need_its_own_files_twice(volumes):
    _, external, free, store, config = volumes
    platform = SimpleNamespace()
    target, fresh = storage.phase_requirements(config, store, platform)[0]
    held = fresh // 2
    assert held
    work = storage.artifact_root(config, store) / "versions" / "night-1"
    work.mkdir(parents=True)
    with (work / "adapter.safetensors").open("wb") as file:
        file.truncate(held)
    night = store.night(None)
    store.night(night, status="running", record={"work": str(work)})
    free[external] = fresh - held
    assert storage.phase_requirements(config, store, platform)[0] == (target, fresh)
    with pytest.raises(storage.DiskSpace):
        storage.admit_storage(config, store, platform)
    store.night(night, status="interrupted")
    assert storage.phase_requirements(config, store, platform)[0] == (
        target,
        fresh - held,
    )
    storage.admit_storage(config, store, platform)
    # Calibration resumes no night.
    assert (
        storage.phase_requirements(config, store, platform, calibration=True)[0][1]
        == fresh
    )


def test_forget_removes_owned_external_cache_and_abandoned_staging(volumes):
    from songe.api import forget_experience

    _, _, _, store, config = volumes
    config.save(store.root)
    scratch = storage.artifact_root(config, store)
    for name in ["cache", ".converting-abandoned"]:
        directory = scratch / "models" / name
        directory.mkdir(parents=True)
        marker = "songe_conversion.json" if name == "cache" else "songe_converting.json"
        write_json(
            directory / marker,
            {"installation_id": store.get("installation_id"), "source": config.model},
        )
        (directory / "weights").write_text("discard", encoding="utf-8")
    forget_experience(store)
    assert not scratch.exists()
    assert Path(config.model).exists()
    assert store.path.exists()


def test_uninstall_purges_external_root_without_touching_library(volumes, monkeypatch):
    from songe import agents, cli, launchd

    _, _, _, store, config = volumes
    config.save(store.root)
    scratch = storage.artifact_root(config, store)
    (scratch / "large-artifact").write_text("ours", encoding="utf-8")
    monkeypatch.setattr(launchd, "remove", lambda *a, **kw: None)
    monkeypatch.setattr(agents, "restore", lambda *a: [])
    monkeypatch.setattr(cli.LocalClient, "control", lambda *a, **kw: None)
    assert (
        cli.main(["--data-dir", str(store.root), "uninstall", "--purge", "--yes"]) == 0
    )
    assert not scratch.exists() and not store.root.exists()
    assert Path(config.model).exists()


def test_publication_rejects_cross_volume_staging_before_work(volumes, monkeypatch):
    from songe.sleep import fuse

    internal, external, _, _, config = volumes
    monkeypatch.setattr(
        fuse, "guarded_run", lambda *a, **kw: pytest.fail("must not launch")
    )
    with pytest.raises(storage.StorageWait, match="share a volume"):
        fuse.fuse(
            config, internal / "adapter", external / "candidate", scratch=internal
        )
    assert not (external / "candidate").exists()


def test_purge_keeps_files_songe_did_not_create(tmp_path, monkeypatch):
    from songe import agents, cli, launchd

    root = tmp_path / "shared"
    Store(root)
    Config(upstream="lmstudio").save(root)
    (root / "versions").mkdir()
    (root / "versions" / "night-1").mkdir()
    (root / "my-model.gguf").write_bytes(b"user weights")
    monkeypatch.setattr(launchd, "remove", lambda *a, **k: None)
    monkeypatch.setattr(agents, "restore", lambda root: [])
    monkeypatch.setattr(cli.LocalClient, "control", lambda *a, **k: None)

    async def nothing(*args):
        return None

    monkeypatch.setattr("songe.upstream.cleanup.purge", nothing)
    assert cli.main(["--data-dir", str(root), "uninstall", "--purge", "--yes"]) == 0
    assert sorted(p.name for p in root.iterdir()) == ["my-model.gguf"]


def test_purge_keeps_the_models_that_are_the_users_whatever_the_folder_is_called(
    tmp_path, monkeypatch
):
    """LM Studio's library in a folder called models, and Ollama's own folder
    (blobs, manifests), are not Songe's to delete."""
    from songe import agents, cli, launchd
    from songe.storage import foreign_entries

    ollama = tmp_path / "ollama-models"
    for name in ("blobs", "manifests"):
        (ollama / name).mkdir(parents=True)
        (ollama / name / "model").write_bytes(b"user weights")
    assert foreign_entries(ollama) == ["blobs", "manifests"]  # init refuses it
    root = tmp_path / "AI"
    library = root / "models"
    (library / "publisher/model").mkdir(parents=True)
    (library / "publisher/model/weights.gguf").write_bytes(b"user weights")
    Store(root)
    Config(upstream="lmstudio", models_dir=str(library)).save(root)
    (root / "versions").mkdir()
    monkeypatch.setattr(launchd, "remove", lambda *a, **k: None)
    monkeypatch.setattr(agents, "restore", lambda root: [])
    monkeypatch.setattr(cli.LocalClient, "control", lambda *a, **k: None)
    assert cli.main(["--data-dir", str(root), "uninstall", "--purge", "--yes"]) == 0
    assert sorted(p.name for p in root.iterdir()) == ["models"]
    assert (library / "publisher/model/weights.gguf").read_bytes() == b"user weights"
    other = tmp_path / "AI-2"
    Store(other)
    Config(upstream="ollama", ollama_models_dir=str(other)).save(other)
    for name in ("blobs", "manifests"):
        (other / name).mkdir()
        (other / name / "model").write_bytes(b"user weights")
    assert cli.main(["--data-dir", str(other), "uninstall", "--purge", "--yes"]) == 0
    assert sorted(p.name for p in other.iterdir()) == ["blobs", "manifests"]


def test_init_refuses_a_directory_with_other_files(tmp_path, capsys):
    from songe import cli

    root = tmp_path / "AI"
    root.mkdir()
    (root / "notes.txt").write_text("mine")
    assert cli.main(["--data-dir", str(root), "init", "--yes"]) != 0
    assert "choose an empty or new --data-dir" in capsys.readouterr().err
    assert sorted(p.name for p in root.iterdir()) == ["notes.txt"]


def test_a_4bit_base_budgets_8bit_fused_candidates(tmp_path):
    from songe.artifacts.storage import preserving_fuse

    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"quantization": {"bits": 4}}))
    assert preserving_fuse(model)
    (model / "config.json").write_text(json.dumps({"quantization": {"bits": 8}}))
    assert not preserving_fuse(model)
    assert not preserving_fuse(tmp_path / "missing")


def test_fuse_output_of_a_stopped_measuring_run_is_collected(tmp_path):
    from songe.artifacts.storage import collect_scratch
    from songe.log import Store
    from songe.storage import write_json

    root = tmp_path / "data"
    store = Store(root)
    gone = root / "calibration-x"  # the measuring run's folder, already removed
    orphan = root / ".artifact-abc"
    kept = root / ".other-abc"
    for path in (orphan, kept):
        path.mkdir(parents=True)
        (path / "model.safetensors").write_bytes(b"partial")
        write_json(
            path / "songe_fusing.json",
            {
                "base": "m",
                "adapter": str(gone / "adapter"),
                "destination": str(gone / "artifact"),
            },
        )
    outside = root / ".artifact-out"
    outside.mkdir()
    write_json(
        outside / "songe_fusing.json",
        {
            "base": "m",
            "adapter": str(tmp_path / "elsewhere/adapter"),
            "destination": str(tmp_path / "elsewhere/artifact"),
        },
    )
    collect_scratch(store)
    assert not orphan.exists()
    # A name that does not match its destination, or one aimed outside our
    # folder, is never touched.
    assert kept.exists() and outside.exists()


def test_disk_admission_leaves_a_reserve(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from songe.artifacts import storage as disk

    usage = SimpleNamespace(total=100 * GB, free=10 * GB)
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda path: usage)
    disk.preflight([(tmp_path, 9 * GB)])  # 9 + 1 GB reserve fits in 10
    with pytest.raises(disk.DiskSpace) as stopped:
        disk.preflight([(tmp_path, 9.5 * GB)])
    assert "Needs 10.5 GB" in str(stopped.value)
    usage.total = 2000 * GB  # the reserve never exceeds 2 GB
    disk.preflight([(tmp_path, 7.9 * GB)])
    disk.preflight([(tmp_path, 0)])  # nothing needed, nothing reserved


async def test_measuring_keeps_room_for_swap_on_the_startup_disk(volumes, monkeypatch):
    """Live #68: while measuring, macOS swap took the startup disk from 9 GB
    free to 3 GB. Work does not start without room for swap to grow, and a
    run is stopped, saying why, when swap fills the disk."""
    from songe import schedule
    from songe.api import snapshot
    from songe.wording import status_lines
    from tests.test_schedule import good

    internal, external, free, store, config = volumes
    config.save(store.root)
    registry.migrate(config, store)
    hardware = SimpleNamespace(
        name="test",
        memory=lambda: Memory(24 * GB, 20 * GB),
        accelerators=lambda: [Accel("cuda", "fake", 8 * GB, 8 * GB)],
        keep_awake=lambda pid: None,
        swap_volume=lambda: (internal / "vm", "the startup disk"),
    )

    async def park(on_snapshot):
        on_snapshot([])

    scheduler = schedule.ModelScheduler(config, store, SimpleNamespace(park=park), hardware)
    scheduler.last_traffic -= 2000
    monkeypatch.setattr(schedule, "probe", lambda *a: good())
    monkeypatch.setattr(schedule, "guard", lambda *a, **kw: None)
    monkeypatch.setattr(storage, "phase_requirements", lambda *a, **kw: [(external, GB)])
    launched, signals = [], []

    async def exited():
        return child.returncode

    child = SimpleNamespace(pid=12345, returncode=None, wait=exited)

    async def spawn(*args, **kwargs):
        launched.append(args)
        return child

    monkeypatch.setattr(schedule.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(schedule, "interrupt_group", signals.append)
    # Too little room for swap: measuring does not start, and says why.
    free[internal] = 5 * GB
    await scheduler.tick()
    assert not launched
    assert scheduler.reason == "Needs 8.0 GB free on the startup disk; 5.0 GB available"
    data = snapshot(config, store, scheduler, live=True)
    assert dict(status_lines(data))["now"] == (
        "Waiting for disk space · 8.0 GB needed on the startup disk · 5.0 GB free"
        " · retries automatically"
    )
    # Room again: it starts.
    free[internal] = 9 * GB
    await scheduler.tick()
    assert len(launched) == 1 and "songe.sleep.calibrate" in launched[0]
    await scheduler.guard_task
    # Swap grows while it measures: still room, it carries on.
    free[internal] = 5 * GB
    await scheduler.tick()
    assert not signals
    # Below the stop line: stopped, progress saved, and the reason kept.
    free[internal] = 3 * GB
    await scheduler.tick()
    assert signals == [child] and scheduler.interrupted_by == "the disk is almost full"
    child.returncode = -2
    await scheduler.tick()
    assert scheduler.process is None
    reason = registry.entries(store)[0]["reason"]
    assert reason == "Needs 4.0 GB free on the startup disk; 3.0 GB available"
    # It tries again once there is room to start.
    free[internal] = 9 * GB
    model = registry.entries(store)[0]["id"]
    store.scoped(model).set("last_attempt", 0)  # past the pause between runs
    await scheduler.tick()
    assert len(launched) == 2 and store.scoped(model).get("disk_wait") is None


def test_swap_grows_on_the_startup_disk_only_where_it_can_grow():
    from songe.platform.darwin import Darwin
    from songe.platform.linux import Linux
    from songe.platform.windows import Windows

    assert Darwin().swap_volume() == (Path("/private/var/vm"), "the startup disk")
    assert Linux().swap_volume() is None  # fixed-size swap cannot fill a disk
    drive = Windows(environ={"SystemDrive": "D:"}, kernel=object(), user=object())
    assert drive.swap_volume() == (Path("D:\\"), "the system drive")
    # A platform without a swap disk never blocks work.
    assert storage.swap_space(SimpleNamespace()) is None
