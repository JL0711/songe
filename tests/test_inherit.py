"""Import Previous Lessons: a model the user switches to can take the lessons
of their other models, by the user's press in the Deep Dream panel."""

import json

import pytest

from songe import inherit, lessons, quick
from songe.practice import pool
from songe.practice import store as practice
from songe.reading import store as reading
from tests.test_lesson_choices import COMMITS, READMES, scene
from tests.test_quick import add_signal

OLD, NEW = "org/granite-4.2-3b-MLX-4bit", "org/qwen3.8-27b"
TABS = "Indent Python with four spaces, never tabs."


@pytest.fixture(autouse=True)
def one_session_is_enough(config):
    config.quick_min_sessions = 1


def models(store):
    return store.scoped(OLD), store.scoped(NEW)


def learned(old):
    add_signal(old, "c1", COMMITS, exchanges={"1": 1}, session="s1")
    add_signal(old, "c2", COMMITS, exchanges={"2": 2}, session="s2")
    add_signal(old, "r1", READMES, exchanges={"3": 3}, session="s3")


def test_nothing_is_offered_without_another_models_lessons(config, store):
    old, new = models(store)
    assert inherit.offer(new) is None
    learned(new)
    assert inherit.offer(new) is None
    assert lessons.deep_lessons(new)["importable"] is None


def test_the_offer_lists_another_models_lessons_under_its_name(config, store):
    old, new = models(store)
    learned(old)
    scene(old, "c1")
    offered = inherit.offer(new)
    assert offered["lessons"] == 2
    [model] = offered["models"]
    assert model["model"] == OLD and model["name"] == "granite-4.2-3b"
    commits = next(lesson for lesson in model["lessons"] if lesson["text"] == COMMITS)
    assert commits["corrections"] == 2 and commits["scenes"] == 1 and commits["off"] is False
    # Offered only: nothing is copied until the user presses Import.
    assert reading.signals(new) == [] and lessons.deep_lessons(new)["lessons"] == []


def test_importing_copies_lessons_and_scenes_and_lists_them_by_model(config, store):
    old, new = models(store)
    learned(old)
    scene(old, "c1")
    scene(old, "r1")
    done = inherit.import_lessons(new)
    assert done == {"lessons": 2, "models": ["granite-4.2-3b"]}
    copied = {s["id"]: s for s in reading.signals(new)}
    assert set(copied) == {"c1", "c2", "r1"}
    assert all(s[inherit.FROM] == OLD for s in copied.values())
    # Its scenes come too, so they are not written again; this model trains them.
    assert len(practice.practice(new)) == 2
    assert practice.wanted(new, 1) == []
    assert {s["signal_id"] for s in pool.practice_steps(new, "train") + pool.practice_steps(new, "held_out")} == {"c1", "r1"}
    panel = lessons.deep_lessons(new)
    assert panel["on"] == 2 and {lesson["from"] for lesson in panel["lessons"]} == {"granite-4.2-3b"}
    # Imported, there is nothing left to offer, and the old model keeps its own.
    assert panel["importable"] is None and inherit.import_lessons(new)["lessons"] == 0
    assert len(reading.signals(old)) == 3 and len(practice.practice(old)) == 2
    assert new.get(inherit.HISTORY)[0]["from"] == OLD


def test_a_lesson_turned_off_there_is_offered_and_comes_over_off(config, store):
    old, new = models(store)
    learned(old)
    lessons.set_off(old, "r1", True)
    listed = {lesson["text"]: lesson for lesson in inherit.offer(new)["models"][0]["lessons"]}
    assert listed[READMES]["off"] is True and listed[COMMITS]["off"] is False
    inherit.import_lessons(new)
    assert lessons.off_ids(new) == {"r1"}
    panel = lessons.deep_lessons(new)
    assert panel["on"] == 1
    # Off like any of this model's own lessons: the user can turn it on.
    lessons.set_off(new, "r1", False)
    assert lessons.deep_lessons(new)["on"] == 2


def test_a_removed_preference_is_never_offered(config, store):
    old, new = models(store)
    learned(old)
    quick.quick_dream(old, config)
    commits = next(lesson for lesson in quick.active(old) if lesson["text"] == COMMITS)
    quick.remove(old, commits["id"])
    assert [lesson["text"] for lesson in inherit.offer(new)["models"][0]["lessons"]] == [READMES]
    # Removed on this model: not brought back from another either.
    other = store.scoped("org/third")
    add_signal(other, "t1", TABS, exchanges={"4": 4}, session="s4")
    assert any(m["model"] == "org/third" for m in inherit.offer(new)["models"])
    new.set(quick.KEY, quick.state(new) | {"removed": [TABS]})
    assert all(m["model"] != "org/third" for m in inherit.offer(new)["models"])


def test_what_this_model_already_has_is_not_offered_again(config, store):
    old, new = models(store)
    learned(old)
    add_signal(new, "mine", COMMITS + " ", exchanges={"9": 9}, session="s9")
    assert [lesson["text"] for lesson in inherit.offer(new)["models"][0]["lessons"]] == [READMES]


def test_a_lesson_on_two_models_is_offered_once_from_the_newest(config, store):
    old, new = models(store)
    learned(old)
    third = store.scoped("org/third")
    add_signal(third, "x1", COMMITS, exchanges={"7": 7}, session="s7")
    offered = inherit.offer(new)["models"]
    assert [m["model"] for m in offered] == ["org/third", OLD]
    assert [lesson["text"] for lesson in offered[0]["lessons"]] == [COMMITS]
    assert [lesson["text"] for lesson in offered[1]["lessons"]] == [READMES]
    inherit.import_lessons(new)
    assert lessons.deep_lessons(new)["on"] == 2


def test_the_users_wording_and_trained_lessons_come_over(config, store):
    old, new = models(store)
    learned(old)
    mine = "Commit messages follow Conventional Commits, with a body saying why."
    lessons.edit(old, "c1", mine)
    # Already trained into the old model: still a lesson for the new one.
    old.set("trained_signals", ["r1"])
    assert {lesson["text"] for lesson in inherit.offer(new)["models"][0]["lessons"]} == {mine, READMES}
    inherit.import_lessons(new)
    texts = {lesson["text"] for lesson in lessons.deep_lessons(new)["lessons"]}
    assert texts == {mine, READMES}


def test_held_out_choices_come_with_the_scenes(config, store):
    old, new = models(store)
    learned(old)
    scene(old, "c1")
    old.set(pool.EXTRA_HELD_OUT, ["c1", "elsewhere"])
    old.set(pool.EXTRA_HELD_OUT_SCENES, ["c1#v1", "elsewhere#v1"])
    inherit.import_lessons(new)
    assert new.get(pool.EXTRA_HELD_OUT) == ["c1"]
    assert new.get(pool.EXTRA_HELD_OUT_SCENES) == ["c1#v1"]
    assert [s["signal_id"] for s in pool.practice_steps(new, "held_out")] == ["c1"]


def test_the_primary_models_lessons_are_offered_to_another(config, store):
    store.set("primary_model", OLD)
    old, new = models(store)
    assert old.model_id == ""
    learned(old)
    offered = inherit.offer(new)["models"]
    assert offered[0]["model"] == OLD
    inherit.import_lessons(new)
    assert {s[inherit.FROM] for s in reading.signals(new)} == {OLD}
    # And the other way round: the primary model imports another's.
    add_signal(new, "n1", TABS, exchanges={"5": 5}, session="s5")
    assert [lesson["text"] for m in inherit.offer(old)["models"] for lesson in m["lessons"]] == [TABS]


async def test_the_panel_offers_and_the_control_imports(config, store):
    from types import SimpleNamespace

    import httpx

    from songe.models import registry
    from songe.proxy import create_app

    registry.migrate(config, store)
    for model in (OLD, NEW):
        registry.observe(config, store, model)
    old, new = models(store)
    learned(old)
    app = create_app(config, store, scheduler=SimpleNamespace(active_model=None))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        panel = inherit.offer(new)
        assert panel["lessons"] == 2
        later = (await client.post("/api/control", json={"action": "dismiss_import", "model": NEW})).json()
        assert later["ok"] and inherit.offer(new) is None
        new.set(inherit.DISMISSED, [])
        done = (await client.post("/api/control", json={"action": "import_lessons", "model": NEW})).json()
        assert done["ok"] and done["lessons"] == 2 and "granite-4.2-3b" in done["message"]
        again = (await client.post("/api/control", json={"action": "import_lessons", "model": NEW})).json()
        assert again["lessons"] == 0 and again["message"] == "Nothing to import"
    assert {lesson["from"] for lesson in lessons.deep_lessons(new)["lessons"]} == {"granite-4.2-3b"}


def test_forget_keeps_imported_lessons_off_and_without_quotes(config, store):
    old, new = models(store)
    learned(old)
    scene(old, "c1")
    inherit.import_lessons(new)
    add_signal(new, "own", TABS, exchanges={"9": 9}, session="s9")
    store.forget()
    # The other models' own lessons go; the imported ones stay, turned off.
    assert reading.signals(old) == []
    kept = {s["id"]: s for s in reading.signals(new)}
    assert set(kept) == {"c1", "c2", "r1"}
    assert all(s["forgotten"] and s[inherit.FROM] == OLD for s in kept.values())
    assert all(k in inherit.KEPT_FIELDS + ("forgotten",) for s in kept.values() for k in s)
    assert all("text" not in s and "exchanges" not in s for s in kept.values())
    assert lessons.off_ids(new) >= {"c1", "c2", "r1"}
    assert practice.practice(new) == []
    panel = lessons.deep_lessons(new)
    assert {lesson["text"] for lesson in panel["lessons"]} == {COMMITS, READMES}
    assert panel["on"] == 0 and all(lesson["off"] and lesson["forgotten"] for lesson in panel["lessons"])
    # Turned on again it stays listed, but is not practised: nothing to build it from.
    lessons.set_off(new, "c1", False)
    listed = next(lesson for lesson in lessons.deep_lessons(new)["lessons"] if lesson["text"] == COMMITS)
    assert listed["off"] is False and listed["forgotten"] is True
    assert lessons.deep_lessons(new)["on"] == 0 and practice.lesson_signals(new) == []


def test_not_now_hides_the_offer_until_a_new_lesson(config, store):
    old, new = models(store)
    learned(old)
    assert inherit.offer(new)["lessons"] == 2
    inherit.dismiss(new)
    assert inherit.offer(new) is None and lessons.deep_lessons(new)["importable"] is None
    # Another correction on a lesson offered then: still hidden.
    add_signal(old, "c3", COMMITS, exchanges={"4": 4}, session="s4")
    assert inherit.offer(new) is None
    # A lesson that was not offered then: the offer is back, with everything.
    add_signal(old, "t1", TABS, exchanges={"5": 5}, session="s5")
    assert inherit.offer(new)["lessons"] == 3
    # Hidden on one model only.
    assert inherit.offer(store.scoped("org/third"))["lessons"] == 3



def test_off_or_removed_on_any_model_holds_for_a_lesson_on_several(config, store):
    old, new = models(store)
    third = store.scoped("org/third")
    learned(old)
    lessons.set_off(old, "r1", True)
    # The same README lesson on a newer model, not turned off there: offered
    # once, from the newer model, and still off (the user's choice holds).
    add_signal(third, "r9", READMES, exchanges={"7": 7}, session="s7")
    offered = inherit.offer(new)["models"]
    assert offered[0]["model"] == "org/third"
    readme = next(lesson for m in offered for lesson in m["lessons"] if lesson["text"] == READMES)
    assert readme["off"] is True and sum(lesson["text"] == READMES for m in offered for lesson in m["lessons"]) == 1
    inherit.import_lessons(new)
    assert "r9" in lessons.off_ids(new)
    # Removed as a preference on the older model: not offered from the newer one either.
    other, newest = store.scoped("org/other"), store.scoped("org/newest")
    add_signal(other, "t1", TABS, exchanges={"20": 20}, session="s20")
    add_signal(newest, "t2", TABS, exchanges={"21": 21}, session="s21")
    other.set(quick.KEY, quick.state(other) | {"removed": [TABS]})
    assert inherit.offer(new) is None  # nothing else was left to offer


# ---- Already does this ----

MARK = "NOTE-MARK"


def marked_scene(store, signal_id, n=1, kept=1):
    row = {"id": f"{signal_id}#v{n}", "signal_id": signal_id, "messages": [{"role": "user", "content": f"task {signal_id}"}],
           "tools": [], "teacher_note": f"{MARK} {signal_id}"}
    with store.connect() as db:
        db.execute("INSERT INTO practice VALUES (?,?,?,?,?,NULL,0)",
                   (row["id"], store.model_id, signal_id, json.dumps(row), kept))


class FakeReader:
    """The new model: `answers` {signal id: (without note, with note)}; the
    judge picks `picks` {signal id: "taught" | "plain" | "both" | "neither"}."""

    def __init__(self, answers, picks=None):
        self.answers, self.picks, self.asked = answers, picks or {}, []

    def _signal(self, text):
        return next(sid for sid in self.answers if f"task {sid}" in text)

    async def reply(self, messages, **how):
        text = json.dumps(messages)
        sid = self._signal(text)
        self.asked.append(sid)
        plain, taught = self.answers[sid]
        return {"content": taught if MARK in text else plain, "tool_calls": [], "finished": True, "reasoned": False}

    async def ask(self, prompt, schema, name, max_tokens=None):
        sid = self._signal(prompt)
        plain, taught = self.answers[sid]
        pick = self.picks.get(sid, "taught")
        if pick in ("both", "neither"):
            return {"follows": pick}
        wanted = taught if pick == "taught" else plain
        first = min((prompt.find(plain), plain), (prompt.find(taught), taught))[1]
        return {"follows": "A" if wanted == first else "B"}


def imported_with_scenes(store):
    old, new = models(store)
    learned(old)
    add_signal(old, "u1", TABS, exchanges={"8": 8}, session="s8")
    for sid in ("c1", "r1", "u1"):
        for n in (1, 2):  # one scene alone never decides
            marked_scene(old, sid, n)
    inherit.import_lessons(new)
    return old, new


def test_scene_and_lesson_verdicts():
    assert inherit.scene_verdict(True, {"changes": ["after", "after"]}) == "needed"
    assert inherit.scene_verdict(False, {"changes": "same"}) == "already"
    assert inherit.scene_verdict(False, {"changes": ["before", "both"]}) == "already"
    assert inherit.scene_verdict(False, {"changes": ["after", "before"]}) == "unknown"
    assert inherit.scene_verdict(False, {"changes": ["neither", "neither"]}) == "unknown"
    assert inherit.scene_verdict(False, {"changes": "not both at the step"}) == "unknown"
    assert inherit.lesson_verdict(["already", "already"]) == "already"
    assert inherit.lesson_verdict(["already", "needed"]) == "needed"
    assert inherit.lesson_verdict(["already", "unknown"]) == "unknown"
    assert inherit.lesson_verdict([]) == "unknown"
    # At least 70% of the scenes, and at least two: 7 of 9 is, 3 of 5 is not.
    assert inherit.lesson_verdict(["already"] * 7 + ["needed"] * 2) == "already"
    assert inherit.lesson_verdict(["already"] * 3 + ["needed"] * 2) == "needed"
    assert inherit.lesson_verdict(["already"] * 2 + ["needed"]) == "needed"  # 67%
    assert inherit.lesson_verdict(["already"] * 7 + ["unknown"] * 3) == "already"
    assert inherit.lesson_verdict(["already"] * 6 + ["unknown"] * 4) == "unknown"
    assert inherit.lesson_verdict(["already"]) == "unknown"  # one scene never decides


async def test_an_imported_lesson_the_model_already_follows_is_not_trained(config, store):
    old, new = imported_with_scenes(store)
    reader = FakeReader({
        "c1": ("feat: add parser", "feat: add parser"),        # the same with the note: already
        "r1": ("A 200-line README", "A 25-line README"),       # the note helps: needed
        "u1": ("def f():\n\treturn 1", "def f():\n    return 1"),  # the judge is torn: unknown
    }, picks={"u1": "neither"})
    assert await inherit.check_imported(new, reader) == 3
    verdicts = {k: v["verdict"] for k, v in inherit.checks(new).items()}
    # A lesson is named by its signal with scenes (c1 of c1, c2).
    assert verdicts == {"c1": "already", "r1": "needed", "u1": "unknown"}
    assert inherit.already_known(new) == {"c1", "c2"}
    # Not practised, its scenes not trained, no new scenes written for it.
    assert "c1" not in {s["id"] for s in practice.lesson_signals(new)}
    trained = {s["signal_id"] for s in pool.practice_steps(new, "train") + pool.practice_steps(new, "held_out")}
    assert trained == {"r1", "u1"}
    assert all(s["id"] not in ("c1", "c2") for s, _ in practice.wanted(new, 3))
    panel = lessons.deep_lessons(new)
    commits = next(lesson for lesson in panel["lessons"] if lesson["text"] == COMMITS)
    assert commits["already"] is True and panel["on"] == 2
    # Checked once: asked again, nothing is asked of the model.
    reader.asked.clear()
    assert await inherit.check_imported(new, reader) == 0 and reader.asked == []
    # The old model trains it as before.
    assert "c1" in {s["id"] for s in practice.lesson_signals(old)}


async def test_this_models_own_correction_brings_the_lesson_back(config, store):
    old, new = imported_with_scenes(store)
    reader = FakeReader({sid: ("same", "same") for sid in ("c1", "r1", "u1")})
    await inherit.check_imported(new, reader)
    assert inherit.already_known(new) >= {"c1", "c2", "r1", "u1"}
    assert practice.lesson_signals(new) == []
    add_signal(new, "own", COMMITS, exchanges={"10": 10}, session="s10")
    assert {"c1", "c2", "own"} <= {s["id"] for s in practice.lesson_signals(new)}
    assert next(lesson for lesson in lessons.deep_lessons(new)["lessons"] if lesson["text"] == COMMITS)["already"] is False


async def test_only_imported_scenes_on_lessons_are_checked(config, store):
    old, new = models(store)
    learned(old)
    marked_scene(old, "c1", kept=0)  # dropped there: nothing to ask
    marked_scene(old, "r1")
    lessons.set_off(old, "r1", True)  # off: not trained, so not asked
    inherit.import_lessons(new)
    add_signal(new, "mine", TABS, exchanges={"9": 9}, session="s9")
    marked_scene(new, "mine")  # this model's own scene: kept by its own check
    reader = FakeReader({"c1": ("a", "b"), "r1": ("a", "b"), "mine": ("a", "b")})
    assert await inherit.check_imported(new, reader) == 0 and reader.asked == []


def test_quick_dream_puts_imported_preferences_in_the_prompt(config, store):
    old, new = models(store)
    always = "Always run tests with uv run pytest, never plain pytest."
    add_signal(old, "c1", COMMITS, exchanges={"1": 1}, session="s1", generality="always")
    add_signal(old, "r1", READMES, exchanges={"2": 2}, session="s2", generality="always")
    add_signal(old, "u1", always, exchanges={"3": 3}, session="s3", generality="always")
    lessons.set_off(old, "r1", True)
    inherit.import_lessons(new)
    # A lesson the check found the model already follows stays a preference:
    # the prompt is where the user's stated wishes are kept, whatever trains.
    new.set(inherit.CHECKS, {"c1": {"verdict": "already", "signals": ["c1"]}})
    quick.quick_dream(new, config)
    assert {lesson["text"] for lesson in quick.active(new)} == {COMMITS, always}
    # Kept through forget and turned on again: back in the prompt (not practised).
    store.forget()
    lessons.set_off(new, "u1", False)
    quick.quick_dream(new, config)
    assert [lesson["text"] for lesson in quick.active(new)] == [always]


async def test_a_dream_checks_imported_lessons_even_with_nothing_to_write(config, store, monkeypatch):
    """Live (granite-4.2-8b, 13 imported lessons): the import copied every
    scene, so no practice was wanted and nothing was unread; the scheduler
    skipped the model and the check never ran before training."""
    from songe.models import registry
    from tests.test_reading import scheduler_for

    config.learning = "dreams"
    registry.migrate(config, store)
    registry.observe(config, store, "learner")
    learner, old = store.scoped("learner"), store.scoped(OLD)
    learned(old)
    for sid in ("c1", "r1"):
        for n in range(1, config.practice_per_signal + 1):  # fully practised there
            marked_scene(old, sid, n)
    inherit.import_lessons(learner)
    assert practice.wanted(learner, config.practice_per_signal) == []
    assert inherit.to_check(learner)
    checked = []

    async def check_imported(store, reader, **kw):
        checked.append(store.model_key)
        return 0

    monkeypatch.setattr(inherit, "check_imported", check_imported)
    scheduler, _ = scheduler_for(config, store, monkeypatch, loaded=["learner"])
    await scheduler.read_sessions(practice=True, force=True, only="learner")
    assert checked == ["learner"]


async def test_the_check_keeps_its_evidence_for_the_panel_and_forget_deletes_it(config, store):
    old, new = imported_with_scenes(store)
    reader = FakeReader({
        "c1": ("feat: add parser", "feat: add parser"),
        "r1": ("A 200-line README", "A 25-line README"),
        "u1": ("def f():\n\treturn 1", "def f():\n    return 1"),
    }, picks={"u1": "neither"})
    await inherit.check_imported(new, reader)
    saved = inherit.checks(new)["c1"]
    assert len(saved["examples"]) == 2
    first = saved["examples"][0]
    assert first["verdict"] == "already" and first["judged"] == "same"
    assert first["without"] == "feat: add parser" and first["with"] == "feat: add parser"
    assert first["request"] == "task c1"
    # A lesson the note helps keeps its evidence too, the helped scenes first.
    assert inherit.checks(new)["r1"]["examples"][0]["judged"] == "with"
    # The panel: counts and examples on the lesson it left out, nothing on the others.
    panel = {lesson["text"]: lesson for lesson in lessons.deep_lessons(new)["lessons"]}
    assert panel[COMMITS]["check"]["scenes"] == 2 and panel[COMMITS]["check"]["already"] == 2
    assert panel[COMMITS]["check"]["examples"][0]["without"] == "feat: add parser"
    assert panel[READMES]["check"] is None and panel[TABS]["check"] is None
    # The examples quote practice scenes: forget deletes them with the scenes.
    store.forget()
    assert inherit.checks(new) == {}


def test_what_the_judge_found_in_one_word():
    assert inherit.judged({"changes": "same"}) == "same"
    assert inherit.judged({"changes": "what the lesson names"}) == "with"  # no judge needed
    assert inherit.judged({"changes": ["both", "both"]}) == "both"
    assert inherit.judged({"changes": ["before", "both"]}) == "without"
    assert inherit.judged({"changes": ["after", "both"]}) == "with"
    assert inherit.judged({"changes": ["after", "before"]}) == "unsure"
    assert inherit.judged({"changes": "not both at the step"}) == "unsure"
