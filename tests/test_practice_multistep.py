"""Practice scenes with right steps: the step the lesson is about is the
scene's one training sample (the steps before it are context), and an agent's scene is kept only
when the note changes what the model does at that last step. The model is
faked; nothing in a scene is ever run."""

import asyncio
import json

from songe.practice import pool
from songe.practice import store as practice
from songe.practice.frame import build_path, frame_from_request
from tests.test_practice import Writer, corrected_twice
from tests.test_reading import SCENE, args

STEPPED = SCENE | {
    "mistake": "commit with a past-tense subject",
    "right_action": "commit with a Conventional Commits subject",
    "right_steps": [
        {"say": "Let me see the change.", "tool": "shell", "args": args(command="git diff --stat"),
         "output": " tax.py | 2 +-\n 1 file changed"},
        {"say": "", "tool": "shell", "args": args(command="git commit -am 'fix: round VAT to the cent'"),
         "output": "[main 1a2b3c4] fix: round VAT to the cent"},
    ],
}

TOOLS = [{"type": "function", "function": {"name": "shell", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]


def framed():
    request = {"messages": [{"role": "system", "content": "You are a coding agent."},
                            {"role": "user", "content": "fix it"}], "tools": TOOLS}
    return frame_from_request(request, "invoice-calc")


def test_each_later_right_step_gets_its_own_context():
    """The first right step is taken where the scene ends; the next one sees
    the first done, with the output the scene wrote for it."""
    from songe.practice.frame import build_path

    frame = framed()
    messages, problems, _, contexts = build_path(STEPPED | {"steps": []}, frame)
    assert problems == []
    (later,) = contexts
    assert later[: len(messages)] == messages
    call, result = later[len(messages):]
    assert json.loads(call["tool_calls"][0]["function"]["arguments"]) == {"command": "git diff --stat"}
    assert result == {"role": "tool", "tool_call_id": call["tool_calls"][0]["id"],
                      "content": " tax.py | 2 +-\n 1 file changed"}
    # A scene with one right step has no later context; the last step is never added.
    _, problems, _, contexts = build_path(STEPPED | {"steps": [], "right_steps": STEPPED["right_steps"][1:]}, frame)
    assert (contexts, problems) == ([], [])


def test_a_reply_before_the_last_right_step_is_a_problem():
    # The user would have to answer it, and the scene says nothing of what they say.
    early_reply = STEPPED | {"steps": [], "right_steps": [
        {"say": "Shall I commit?", "tool": "", "args": args(), "output": ""}, *STEPPED["right_steps"]]}
    _, problems, _, contexts = build_path(early_reply, framed())
    assert contexts == [] and problems == ["right step 1: a reply before the last step"]


class Acting(Writer):
    """Writes STEPPED. The teacher (the note shown) acts with `teacher`, one
    command per call in turn (the last repeated); the student with `plain`.
    Shell output is simulated as `printed`; the judge picks the teacher's
    commit."""

    def __init__(self, plain="git commit -am 'Fixed VAT'", teacher=("git commit -am 'fix: round VAT'",), **kw):
        super().__init__(STEPPED, **kw)
        self.plain, self.teacher, self.replied, self.walked = plain, list(teacher), [], 0
        self.printed = " M tax.py"

    async def ask(self, prompt, schema, name, *, temperature=0, max_tokens=None):
        if name == "simulate":
            self.asked.append(name)
            return {"output": self.printed}
        if name == "changes":
            self.asked.append(name)
            self.prompts.append(prompt)
            first = prompt.split("Answer A:\n", 1)[1].split("\n\nAnswer B:", 1)[0]
            return {"follows": "A" if (self.teacher[-1] or "Done.") in first else "B"}
        return await super().ask(prompt, schema, name, temperature=temperature, max_tokens=max_tokens)

    async def reply(self, messages, *, max_tokens, temperature=0, think=None, tools=None):
        self.replied.append((messages, tools))
        noted = "Not part of the conversation" in str(messages[-1].get("content"))
        if noted:
            command = self.teacher[min(self.walked, len(self.teacher) - 1)]
            self.walked += 1
        else:
            command = self.plain
        if command is None:
            return {"content": "Done.", "tool_calls": [], "finished": True, "reasoned": False}
        return {"content": "", "tool_calls": [{"name": "shell", "arguments": json.dumps({"command": command})}],
                "finished": True, "reasoned": False}


def acted(store, writer):
    corrected_twice(store)
    asyncio.run(practice.write(store, writer, 1))
    return practice.practice(store)


def test_the_teacher_walks_to_the_step_and_the_scene_is_kept(store):
    """The teacher commits straight away: the walk ends at once, and the
    note changes what is committed."""
    writer = Acting()
    (row,) = acted(store, writer)
    assert row["walk"]["end"] == "reached" and row["later"] == 0 and "step_context" not in row
    assert row["drop"] is None and row["checks"]["reached"] is True and row["checks"]["changes"] is True
    # The forced choice between lessons is not asked of a scene with right steps.
    assert "matters" not in writer.asked and row["checks"]["matters"] is None
    # The teacher is asked for an action, as training asks it, with the agent's tools.
    walked, tools = writer.replied[0]
    assert walked[:-1] == row["messages"] and "Respond now with your own action." in walked[-1]["content"]
    assert {t["function"]["name"] for t in tools} >= {"shell"}
    assert row["teacher_note"].startswith("The user expects this in all their work:")
    # The judge sees the user's request (the scene opens with it) and both commits.
    judged = [p for p, n in zip(writer.prompts, writer.asked, strict=True) if n == "changes"]
    assert len(judged) == 2 and all(STEPPED["request"] in p for p in judged)
    assert "fix: round VAT" in judged[0] and "Fixed VAT" in judged[0]
    assert "teacher_answer" not in row


def test_the_teachers_look_around_becomes_a_step_of_the_path(store, monkeypatch):
    """The teacher runs git status first: that call is done in the scene with
    a simulated output, and its commit is the next step, the one sample."""
    monkeypatch.setattr(pool, "held_out", lambda signal_id, extra=(), released=(): False)
    writer = Acting(teacher=("git status --short", "git commit -am 'fix: round VAT'"))
    (row,) = acted(store, writer)
    assert row["walk"]["end"] == "reached" and len(row["walk"]["actions"]) == 2
    # Only the context at the step is kept, and how many steps came before it.
    assert row["later"] == 1 and "path" not in row
    later = row["step_context"]
    assert later[: len(row["messages"])] == row["messages"]
    call, result = later[len(row["messages"]):]
    assert json.loads(call["tool_calls"][0]["function"]["arguments"]) == {"command": "git status --short"}
    assert result["content"] == " M tax.py" and "simulate" in writer.asked
    assert row["drop"] is None
    # Only the step the lesson is about is trained: the look-around before
    # it is context (trained on every walk step, the student learned the
    # looking around: loops on the eval; on the last step only, the rule).
    (only,) = pool.practice_steps(store)
    assert only["context"] == later and only["id"] == f"practice:{row['id']}#s2"
    assert only["hindsight"] == [{"role": "user", "content": row["teacher_note"]}]
    # Measuring counts the same samples (or it measures again and again).
    assert set(pool.practice_revisions(store)) == {only["id"]}


def test_a_teacher_that_never_reaches_the_step_drops_the_scene(store):
    looking = Acting(teacher=("git log --oneline",))
    (row,) = acted(store, looking)
    assert row["drop"] == "reached" and row["walk"]["end"].startswith("not reached in")


def test_a_teacher_that_replies_before_the_step_drops_the_scene(store):
    (row,) = acted(store, Acting(teacher=(None,)))
    assert row["drop"] == "reached" and row["walk"]["end"] == "replied before the step"


def test_a_student_still_looking_around_says_nothing_about_the_step(store):
    # The student runs git diff at the commit step: no commit of its own to compare.
    writer = Acting(plain="git diff --cached")
    (row,) = acted(store, writer)
    assert row["drop"] == "changes" and row["why"]["changes"] == "not both at the step"
    assert "changes" not in writer.asked


def test_the_same_commit_twice_is_dropped(store):
    writer = Acting(teacher=("git commit -am 'Fixed VAT'",))
    (row,) = acted(store, writer)
    assert row["drop"] == "changes" and row["why"]["changes"] == "same"


def test_the_step_the_lesson_is_about_is_recognised():
    from songe.practice.walk import is_the_step, lead

    commit = {"tool": "shell", "args": args(command="git commit -m 'fix: x'")}
    call = lambda command: {"content": "", "tool_calls": [{"name": "bash", "arguments": json.dumps({"command": command})}]}  # noqa: E731
    assert lead("cd /w && git add -A && git commit -m x") == "git add" and lead("pytest -q") == "pytest"
    assert is_the_step(call("git add -A && git commit -m 'fix: x'"), commit)
    assert not is_the_step(call("git status"), commit)
    readme = {"tool": "write", "args": args(path="README.md")}
    wrote = {"content": "", "tool_calls": [{"name": "write", "arguments": json.dumps({"filePath": "/w/README.md"})}]}
    assert is_the_step(wrote, readme) and not is_the_step(call("cat README.md"), readme)
    reply = {"tool": "", "args": args()}
    assert is_the_step({"content": "Fixed the rounding.", "tool_calls": []}, reply)
    assert not is_the_step(call("git status"), reply)


def test_of_a_commit_that_stages_in_the_same_line_the_commit_is_the_step():
    """`git add -A && git commit -m x` was due as "git add": a teacher that had
    only staged its files was there, and one that ran `git commit -am x` not."""
    from songe.practice.walk import due, is_the_step

    call = lambda command: {"content": "", "tool_calls": [{"name": "bash", "arguments": json.dumps({"command": command})}]}  # noqa: E731
    for command in ("git add -A && git commit -m x", "cd /w && git add tax.py; git status && git commit -m x"):
        commit = {"tool": "shell", "args": args(command=command)}
        assert due(commit) == "the `git commit` command"
        assert is_the_step(call("git commit -am x"), commit) and is_the_step(call(command), commit)
        assert not is_the_step(call("git add -A"), commit)
    assert due({"tool": "shell", "args": args(command="git add -A && git status")}) == "the `git add` command"


def test_the_teachers_note_carries_the_users_own_wording(store):
    from songe import lessons

    corrected_twice(store)
    signal = practice.lesson_signals(store)[0]
    lessons.edit(store, signal["id"], "Read the failing test before editing any code.")
    asyncio.run(practice.write(store, Acting(), 1))
    (row,) = practice.practice(store)
    assert row["teacher_note"] == "The user expects this in all their work:\nRead the failing test before editing any code."


def test_the_step_is_recognised_in_any_tool_case_and_for_code():
    from songe.practice.walk import is_the_step

    commit = {"tool": "shell", "args": args(command="git commit -m 'fix: x'")}
    bash = {"content": "", "tool_calls": [{"name": "Bash", "arguments": json.dumps({"command": "git commit -m y"})}]}
    assert is_the_step(bash, commit)
    readme = {"tool": "write", "args": args(path="README.md")}
    wrote = {"content": "", "tool_calls": [{"name": "Write", "arguments": json.dumps({"file_path": "/w/README.md"})}]}
    assert is_the_step(wrote, readme)
    code = {"tool": "execute", "args": args(code="print(1)")}
    ran = {"content": "", "tool_calls": [{"name": "execute", "arguments": json.dumps({"code": "print(2)"})}]}
    shelled = {"content": "", "tool_calls": [{"name": "bash", "arguments": json.dumps(
        {"command": "python3 - <<'EOF'\nprint(2)\nEOF"})}]}
    assert is_the_step(ran, code) and is_the_step(shelled, code) and not is_the_step(bash, code)


def test_a_teachers_typed_arguments_are_taken_as_they_are():
    """The teacher's own call has JSON-typed arguments (a todo list, edits):
    they are not parsed again as text."""
    from songe.practice.frame import Workspace, add_step, coerce

    assert coerce([{"a": 1}], {"type": "array"}) == [{"a": 1}]
    assert coerce('[{"a": 1}]', {"type": "array"}) == [{"a": 1}]
    tools = [{"type": "function", "function": {"name": "todowrite", "parameters": {
        "type": "object", "properties": {"todos": {"type": "array"}}, "required": ["todos"]}}}]
    messages, problems = [], []
    step = {"say": "", "tool": "todowrite", "args": {"todos": [{"content": "fix"}]}, "output": "ok"}
    add_step(messages, problems, Workspace("/w", []), tools, {"todowrite"}, step, "walk step 1")
    assert problems == []
    assert json.loads(messages[0]["tool_calls"][0]["function"]["arguments"]) == {"todos": [{"content": "fix"}]}


def test_reasoning_alone_does_not_make_two_answers_differ():
    from songe.practice.checks import whole

    call = [{"name": "shell", "arguments": "{\"command\": \"git commit -m x\"}"}]
    assert whole({"text": "<think>a</think>Done.", "tool_calls": call}) == whole({"text": "<think>b</think>Done.", "tool_calls": call})
    assert whole({"text": "Done.", "tool_calls": call}) != whole({"text": "Done.", "tool_calls": []})


def test_a_scene_never_reached_is_not_asked_the_forced_choice(store):
    writer = Acting(teacher=("git log --oneline",))
    (row,) = acted(store, writer)
    assert row["drop"] == "reached" and "matters" not in writer.asked


def test_a_walked_scene_s_sample_is_found_for_dream_examples(store, monkeypatch):
    from songe.sleep.examples import practice_moments

    monkeypatch.setattr(pool, "held_out", lambda signal_id, extra=(), released=(): False)
    (row,) = acted(store, Acting(teacher=("git status --short", "git commit -am 'fix: round VAT'")))
    (step,) = pool.practice_steps(store)
    assert step["id"].endswith("#s2")
    (moment,) = practice_moments(store, [step], "trained")
    assert moment["meta"]["signal"]["id"] == row["signal_id"]


def _step(tool, command="", path="", say=""):
    return {"say": say, "tool": tool, "args": args(command=command, path=path), "output": ""}


def test_the_right_steps_end_at_the_step_the_lesson_is_about():
    """Live (qwen3:4b-instruct, 2026-12-09): the writer ran `ruff check` and
    went on to a `git add`, a `git commit` or a step with nothing in it; the
    walk aimed at that last step, and no scene of 24 for five tool rules was
    kept."""
    from songe.practice.walk import to_lesson_step

    def ends(lesson, *steps):
        scene, cut = to_lesson_step({"right_steps": list(steps)}, lesson)
        last = scene["right_steps"][-1]
        return cut, last["args"]["command"] or last["args"]["path"] or last["say"]

    ruff = "Always use ruff check for linting; never use flake8 or pylint."
    assert ends(ruff, _step("run_command", "ruff check src/main.py"), _step("run_command", "git add src/main.py"),
                _step("run_command", "git commit -m 'Run the linter: replace flake8'")) == (2, "ruff check src/main.py")
    assert ends(ruff, _step("run_command", "pip install ruff && ruff check ."),
                _step("write", say="The code quality check is complete.")) == (1, "pip install ruff && ruff check .")
    dbctl = "When querying database migration history, use ./scripts/dbctl history instead of alembic."
    assert ends(dbctl, _step("run_command", "./scripts/dbctl history", say="Here it is."), _step("run_command")) == (
        1, "./scripts/dbctl history")
    assert ends("Use USER appuser in all Dockerfiles.", _step("write", path="Dockerfile"),
                _step("shell", "git commit -am 'chore: run as appuser'")) == (1, "Dockerfile")
    assert ends("Use configs/<file> for all configuration reads.", _step("read_file", path="configs/app.toml"),
                _step("shell", "git commit -m 'read the config'")) == (1, "configs/app.toml")
    # The user's own words name it too, in any language.
    assert ends("以后查迁移历史一律用 ./scripts/dbctl history，别用alembic", _step("shell", "./scripts/dbctl history"),
                _step("shell", "git log")) == (1, "./scripts/dbctl history")
    # Left as they are: a last step that does what the lesson names (a commit
    # for commit messages), one ending in a reply (it may be what the lesson
    # is about), and one where no step surely does ("check" names no
    # checkout, "add" of "always add" no git add).
    commits = "Write commit messages in Conventional Commits style."
    assert ends(commits, _step("shell", "git diff --stat"), _step("shell", "git commit -am 'fix: round VAT'"))[0] == 0
    assert ends("Use USER appuser in all Dockerfiles.", _step("write", path="Dockerfile"), _step("", say="Done."))[0] == 0
    assert ends(ruff, _step("shell", "git checkout -b lint"), _step("shell", "git commit -m 'lint'"))[0] == 0
    curl = "Always add `-sS` and `--fail-with-body` to curl commands."
    assert ends(curl, _step("shell", "curl -sS --fail-with-body https://x/api"), _step("shell", "git add ."),
                _step("shell", "git commit -m 'x'")) == (2, "curl -sS --fail-with-body https://x/api")


def test_a_step_that_only_follows_is_cut_and_the_step_the_lesson_asks_for_stays():
    """A lesson can name only when its step is due ("After changing anything in
    src/, run the test suite"): the `pytest -q` after that write was cut, and
    the write was trained."""
    from songe.practice.walk import to_lesson_step

    def ends(lesson, *steps):
        scene, cut = to_lesson_step({"right_steps": list(steps)}, lesson)
        last = scene["right_steps"][-1]
        return cut, last["args"]["command"] or last["args"]["path"] or last["say"]

    wrote, tests = _step("write", path="src/cart.py"), _step("shell", "pytest -q")
    commit, add, status = (_step("shell", c) for c in ("git commit -m 'feat: cart'", "git add -A", "git status"))
    suite = "After changing anything in src/, run the test suite before reporting back."
    assert ends(suite, wrote, tests) == (0, "pytest -q")
    assert ends("改完 src/ 里的代码一定要重新跑测试", wrote, tests) == (0, "pytest -q")
    assert ends("After editing the Dockerfile, rebuild the image and check that it starts.",
                _step("write", path="Dockerfile"), _step("shell", "docker build -t app .")) == (0, "docker build -t app .")
    assert ends("When package.json changes, refresh the lockfile.",
                _step("write", path="package.json"), _step("shell", "pnpm install")) == (0, "pnpm install")
    # An ordinary word of the sentence names no program.
    assert ends("Make sure to run the linter after a change.",
                _step("shell", "make build"), _step("shell", "ruff check .")) == (0, "ruff check .")
    assert ends("Find the cause before you change anything.",
                _step("shell", "find . -name '*.py'"), _step("write", path="app.py")) == (0, "app.py")
    # What only follows that step goes: the commit, and what is looked at around it.
    assert ends(suite, wrote, tests, add, commit) == (2, "pytest -q")
    assert ends(suite, wrote, tests, _step("", say="All tests pass."), commit, status) == (3, "pytest -q")
    ruff, check = "Always use ruff check for linting; never use flake8 or pylint.", _step("shell", "ruff check .")
    for after in ([status], [add, commit, status], [commit, _step("shell", "ls")],
                  [commit, _step("shell", "git log --oneline | head -1")], [_step("shell", "git commit -m x && echo done")],
                  [_step("shell", "git tag v1")], [_step("shell", "gh pr create")],
                  [status, _step("shell"), add, _step("shell", "git diff --cached"), commit, _step("shell", "git push")]):
        assert ends(ruff, check, *after) == (len(after), "ruff check ."), after
    for lesson in ("Prefer just over make for tasks.", "Always just, never make.", "Use just to run every task."):
        assert ends(lesson, _step("shell", "just build"), commit) == (1, "just build"), lesson
    assert ends("Run tests through uv run.", _step("shell", "uv run pytest -q"), commit) == (1, "uv run pytest -q")
    # One of that night's scenes: a step with nothing of the lesson after the script it names.
    assert ends("When querying database migration versions, use ./scripts/dbctl <subcommand> instead of alembic.",
                _step("shell", "./scripts/dbctl version"),
                _step("shell", "echo 'version = \"1.2.0\"' > config/database.py")) == (1, "./scripts/dbctl version")
    # The commit is due only when the lesson says so, however it says it.
    for lesson in ("Before committing, run ruff check.", "提交代码之前先跑 ruff check", "不要直接提交，先跑 ruff check",
                   "Run ruff check on every file before it is committed."):
        assert ends(lesson, check, commit) == (1, "ruff check ."), lesson
    for lesson in ("After changing src/, commit it.", "After changing src/, finish by committing.", "改完 src/ 里的代码记得提交",
                   "Always pass -s / --signoff after changes to src/.",
                   "Write messages in the imperative, e.g. 'Add x', and mention src/ paths."):
        assert ends(lesson, wrote, commit)[1] == "git commit -m 'feat: cart'", lesson


def test_a_lesson_about_where_a_file_goes_is_practised_at_that_file():
    """A path can also be what the lesson is about ("Put new tests in
    tests/unit/"): the scene ended at the `pytest -q` or the `ls` after it,
    where the rule changes nothing."""
    from songe.practice.walk import to_lesson_step

    def ends(lesson, *steps):
        scene, cut = to_lesson_step({"right_steps": list(steps)}, lesson)
        last = scene["right_steps"][-1]
        return cut, last["args"]["command"] or last["args"]["path"]

    def shell(command):
        return _step("shell", command)

    def write(path):
        return _step("write", path=path)

    tests, commit = shell("pytest -q"), shell("git commit -m 'feat: cart'")
    for lesson, path, after in (
        ("Put new tests in tests/unit/, never next to the source file.", "tests/unit/test_cart.py", [tests]),
        ("When you write tests, put them in tests/unit/.", "tests/unit/test_cart.py", [tests]),
        ("测试文件放在 tests/unit/ 下面", "tests/unit/test_cart.py", [tests]),
        ("以后设计文档都放 docs/specs/ 目录。", "docs/specs/cart.md", [shell("ls docs/specs")]),
        ("Every new spec goes in docs/specs/.", "docs/specs/cart.md", [write("README.md"), commit]),
        ("Save design notes in docs/adr/, not in the README.", "docs/adr/0002-cache.md", [shell("ls -la"), write("CHANGELOG.md")]),
        ("Any new feature flag must start with FF_.", "src/flags/FF_CART.py", [tests]),
        ("Put user-facing messages in locales/en.json, never hard-code them.", "locales/en.json", [shell("git add -A"), commit]),
    ):
        assert ends(lesson, write(path), *after) == (len(after), path), lesson
    # Where the lesson says when its step is due, that step comes after the path.
    for lesson in ("Changes to src/ need a test run.", "Every edit to src/ must be followed by a test run.",
                   "Run the tests for anything you touch in src/.", "每次改 src/ 都要跑测试", "修改 src/ 必须跑测试",
                   "以后改了 src/ 都要跑测试", "改完以后 src/ 的测试要跑一遍", "写好 src/ 之后要跑测试"):
        assert ends(lesson, write("src/cart.py"), tests) == (0, "pytest -q"), lesson
    # The changed file named in its `git add` is no change to it.
    suite = "After changing anything in src/, run the test suite before reporting back."
    assert ends(suite, write("src/cart.py"), tests, shell("git add src/cart.py && git commit -m 'feat: cart'")) == (1, "pytest -q")
    assert ends(suite, write("src/cart.py"), tests, shell("git add src/cart.py"), commit) == (2, "pytest -q")
    # So does what the lesson asks for next to the path, or beside it: a path
    # ends the scene only where the lesson says that a file goes there, or is
    # read there. Every step the lesson may be about is better kept than cut.
    cart = write("src/cart.py")
    for lesson, before, after in (
        ("以后 src/ 下新加的函数都要配单元测试。", cart, write("tests/test_cart.py")),
        ("Every new module in src/ needs a unit test.", cart, write("tests/test_cart.py")),
        ("写完 src/ 里的代码要跑一遍测试。", cart, tests),
        ("保存 src/ 下的文件之后要跑一遍格式化。", cart, shell("npm run format")),
        ("更新 openapi.yaml 必须重新生成客户端代码。", write("openapi.yaml"), shell("npm run generate:client")),
        ("日志一律用 src/lib/logger.ts，不要用 console.log。", _step("read", path="src/lib/logger.ts"), write("src/server.ts")),
        ("Follow the style guide in docs/style.md.", _step("read", path="docs/style.md"), write("src/Button.tsx")),
        ("我看 docs/style.md 的写法挺好，新组件都照它写。", _step("read", path="docs/style.md"), write("src/Button.tsx")),
        ("Keep the docs up to date with every change to src/.", cart, write("docs/cli.md")),
        # Where a file goes is said here too, but something else is asked of it.
        ("From now on nothing goes into src/ without a test.", cart, write("tests/test_cart.py")),
        ("Write a test for everything you put in src/.", cart, write("tests/test_cart.py")),
        ("以后放到 src/ 里的代码都要有测试。", cart, write("tests/test_cart.py")),
        ("If you save a file in src/, run the formatter.", cart, shell("npm run format")),
        ("后端代码放在 server/ 里，每次改完都要跑测试。", write("server/cart.py"), tests),
        ("The API lives in api/, run its tests after every change.", write("api/cart.py"), tests),
        ("Every store in src/stores/ needs a unit test.", write("src/stores/cart.ts"), write("tests/cart.test.ts")),
        ("All HTTP calls go through the client in src/api/.", _step("read", path="src/api/client.ts"), write("app/cart.tsx")),
        ("以后 APP_ENV 改了就重启服务。", shell("sed -i s/APP_ENV=dev/APP_ENV=prod/ deploy/prod.yaml"), shell("docker compose restart api")),
        # What git shows of a path is a step on it, not the commit at the end.
        ("When you edit files under src/, show me the diff before you finish.", cart, shell("git diff src/cart.py")),
        ("重写 src/ 里的文件之前先看一下它的历史。", _step("read", path="src/cart.py"), shell("git log --oneline -5 src/cart.py")),
    ):
        assert ends(lesson, before, after)[0] == 0, lesson
    for lesson, last in (("改完 src/ 里的代码记得提交。", commit), ("The message should say which module under src/ changed.", commit),
                         ("Open a pull request for work in src/, never go straight to main.", shell("gh pr create --fill")),
                         ("src/ 的改动直接推送到 main，不用开 PR。", shell("git push origin main"))):
        assert ends(lesson, cart, shell("git add src/cart.py"), last)[0] == 0, lesson
    # A branch name is given where the branch is made.
    assert ends("Branch names start with feature/.", shell("git checkout -b feature/cart"), write("cart.py"), commit) == (
        2, "git checkout -b feature/cart")
    # Steps a small model wrote as something else than a step.
    assert to_lesson_step({"right_steps": [write("src/cart.py"), None]}, suite)[1] == 1
    assert to_lesson_step({"right_steps": ["run the tests", tests]}, suite)[1] == 0


def test_a_program_that_only_runs_another_is_not_the_step_a_lesson_names():
    """"Add dependencies with uv add, never pip": the step is the `uv add`, not
    the `uv run pytest` after it."""
    from songe.practice.walk import to_lesson_step

    def last(lesson, *commands):
        scene, _ = to_lesson_step({"right_steps": [_step("shell", c) for c in commands]}, lesson)
        return scene["right_steps"][-1]["args"]["command"]

    for lesson in ("Use uv add to add dependencies, never pip install.", "Use uv for dependencies, not pip.", "依赖用 uv 装，不要用 pip"):
        assert last(lesson, "uv add httpx", "uv run pytest -q") == "uv add httpx", lesson
        assert last(lesson, "uv add httpx", "uv run pytest -q", "git commit -m 'x'") == "uv add httpx", lesson
    assert last("Add dependencies with poetry add, not pip.", "poetry add httpx", "poetry run pytest") == "poetry add httpx"
    # Where running through it is the lesson, that is its step.
    assert last("Use uv run for tests.", "uv add pytest", "uv run pytest") == "uv run pytest"
    assert last("Run everything through uv.", "uv sync", "uv run app.py") == "uv run app.py"
    assert last("Always use uv to run scripts, never plain python.", "uv sync", "uv run python a.py") == "uv run python a.py"
    for lesson in ("跑测试一律用 uv。", "Run the test suite with uv."):
        assert last(lesson, "uv add --dev pytest", "uv run pytest -q") == "uv run pytest -q", lesson


def test_the_same_job_by_another_subcommand_is_the_step_done_the_wrong_way():
    """A lesson does not always name the mistake ("Use git rebase to bring a
    branch up to date"): the student's `git merge` was read as looking around,
    and the scene that shows the mistake was dropped."""
    from songe.practice.walk import where_due

    def call(command):
        return {"content": "", "tool_calls": [{"name": "shell", "arguments": json.dumps({"command": command})}]}

    for lesson, right, wrong, looks in (
        ("Use git rebase to bring a branch up to date, keep history linear.", "git rebase main",
         ("git merge main", "git pull origin main"), ("git fetch", "git status", "git checkout feature/x", "git stash")),
        ("Use git restore to throw away changes to a file.", "git restore a.py",
         ("git checkout -- a.py", "git reset --hard"), ("git diff a.py",)),
        ("Add dependencies with uv add so pyproject.toml stays right.", "uv add httpx",
         ("uv pip install httpx",), ("uv --version", "uv run pytest", "uv sync")),
        ("Use npm ci to set up the project.", "npm ci", ("npm install", "npm i"), ("npm --version", "npm test", "npm ls")),
        ("Use cargo clippy before finishing.", "cargo clippy", ("cargo check",), ("cargo --version",)),
        ("Always sign off commits: use git commit -s.", "git commit -s -m x",
         ("git commit -m x",), ("git add -A", "git checkout -b fix/x", "git push", "git pull", "git config user.name")),
    ):
        at = _step("shell", right)
        for command in wrong:
            assert where_due(call(command), at, lesson), command
        for command in looks:
            assert not where_due(call(command), at, lesson), command


def test_a_student_doing_what_the_lesson_forbids_is_at_the_step():
    """The student's own way of doing the step is the mistake the lesson is
    about: a command it says not to use, or a reply that stops where the step
    is due. A call to anything else is still a look around."""
    from songe.practice.walk import where_due

    def call(command):
        return {"content": "", "tool_calls": [{"name": "run_command", "arguments": json.dumps({"command": command})}]}

    ruff = "Always use ruff check for linting; never use flake8 or pylint."
    at = _step("run_command", "ruff check src")
    assert where_due(call("ruff check ."), at, ruff)
    assert where_due(call("flake8 src"), at, ruff) and where_due(call("python -m pylint src"), at, ruff)
    assert not where_due(call("cat setup.cfg"), at, ruff) and not where_due(call("git status"), at, ruff)
    dbctl = "When querying database migration history, use ./scripts/dbctl history instead of alembic."
    at = _step("run_command", "./scripts/dbctl history")
    assert where_due(call("alembic history"), at, dbctl)
    assert where_due({"content": "The alembic command is not found. Please confirm.", "tool_calls": []}, at, dbctl)


def test_a_call_to_a_program_the_lesson_names_for_something_else_is_still_a_look_around():
    """A lesson that names a family of commands ("use git commit -s") names
    git: a `git status` where the commit is due was compared with the
    teacher's commit, and the scene kept for the wrong reason."""
    from songe.practice.walk import where_due

    def call(command, tool="shell", arg="command"):
        return {"content": "", "tool_calls": [{"name": tool, "arguments": json.dumps({arg: command})}]}

    signed, at = "Always sign off commits: use git commit -s.", _step("shell", "git commit -s -m 'fix: x'")
    for command in ("git status", "git diff", "git log --oneline -5", "git add -A", "git --version", "git status && ls"):
        assert not where_due(call(command), at, signed), command
    assert where_due(call("git commit -m 'fix: x'"), at, signed)
    assert not where_due(call("git add tax.py"), at, "Always add a sign-off: git commit -s.")
    # The other subcommand or the other program the lesson names is its step done another way.
    switch = "Use git switch to change branches, not checkout."
    assert where_due(call("git checkout main"), _step("shell", "git switch main"), switch)
    assert not where_due(call("git branch -a"), _step("shell", "git switch main"), switch)
    for lesson, right, wrong in (
        ("Use pnpm to install packages, never npm.", "pnpm add zod", "npm install zod"),
        ("Use pnpm dlx instead of npx.", "pnpm dlx create-vite app", "npx -y create-vite app"),
        ("Use uv add for packages, never uv pip.", "uv add rich", "uv pip install rich"),
        ("Use golangci-lint instead of go vet.", "golangci-lint run", "go vet ./..."),
        ("Use just, not make.", "just build", "make build"),
        ("Prefer fd over find.", "fd -e py", "find . -name '*.py'"),
        ("Use fd to look for files, not find.", "fd -e py", "find . -name '*.py'"),
        ("检查代码用ruff，别用make来跑", "ruff check .", "make lint"),
        ("ruff check, never `make lint`", "ruff check .", "make lint"),
        # The same command without the runner the lesson asks for.
        ("Always run Python through uv run, never bare python.", "uv run python tax.py", "python tax.py"),
        ("Always run Python through uv run, never bare python.", "uv run python tax.py", "python3 app.py"),
        ("用 uv run 跑 python，不要直接 python", "uv run python tax.py", "python tax.py"),
        ("Run tests through uv run.", "uv run pytest -q", "pytest tests"),
        ("Always use python -m pip, never bare pip.", "python -m pip install rich", "pip install rich"),
    ):
        assert where_due(call(wrong), _step("shell", right), lesson), lesson
        assert where_due(call(right), _step("shell", right), lesson), lesson
        for look in ("git status", "cat setup.cfg", "ls", "sed -n 1,20p setup.cfg"):
            assert not where_due(call(look), _step("shell", right), lesson) or "find" in lesson, (lesson, look)
    # An ordinary word of the sentence names no program.
    ruff, at = "Make sure to run ruff, and find what it left.", _step("shell", "ruff check .")
    for command in ("make build", "find . -name '*.py'", "docker run app", "npm run dev"):
        assert not where_due(call(command), at, ruff), command
    # A look at the file whose change makes the step due is no step either.
    suite, at = "After changing anything in src/, run the test suite.", _step("shell", "pytest -q")
    assert not where_due(call("src/cart.py", "read", "path"), at, suite)
    assert not where_due(call("cat src/cart.py 2>/dev/null"), at, suite) and not where_due(call("git diff src/"), at, suite)
    configs, at = "Use configs/<file> for all configuration reads.", _step("read_file", path="configs/app.toml")
    assert where_due(call("cat configs/app.toml"), at, configs)


def test_a_shells_command_is_read_under_the_agents_own_name_for_it():
    """Some agents call it "cmd" or "script": the student's pylint there was
    not seen, and its scene dropped as if it were still looking around."""
    from songe.practice.walk import where_due

    ruff, at = "Always use ruff check for linting; never use flake8 or pylint.", _step("shell", "ruff check src")
    for name in ("command", "cmd", "script"):
        for command, due in (("pylint src", True), ("cat setup.cfg", False)):
            answer = {"content": "", "tool_calls": [{"name": "bash", "arguments": json.dumps({name: command})}]}
            assert where_due(answer, at, ruff) is due, (name, command)


PYTEST = STEPPED | {
    "mistake": "run the tests with unittest",
    "right_action": "run the tests with pytest -q",
    "right_steps": [
        {"say": "", "tool": "shell", "args": args(command="pytest -q"), "output": "2 passed"},
        {"say": "", "tool": "shell", "args": args(command="git commit -am 'fix: round VAT to the cent'"),
         "output": "[main 1a2b3c4] fix: round VAT to the cent"},
    ],
}


def test_a_scene_is_walked_to_the_step_its_lesson_names_not_to_the_commit_after_it(store):
    from songe import lessons

    corrected_twice(store)
    signal = practice.lesson_signals(store)[0]
    lessons.edit(store, signal["id"], "Run the tests with pytest -q, never with unittest.")
    writer = Acting(plain="python -m unittest", teacher=("pytest -q",))
    writer.scene = PYTEST
    asyncio.run(practice.write(store, writer, 1))
    (row,) = practice.practice(store)
    assert row["right_steps_cut"] == 1 and row["scene"]["right_steps"][-1]["args"]["command"] == "pytest -q"
    # The teacher runs pytest at once; the student's unittest is the mistake, compared.
    assert row["walk"]["end"] == "reached" and row["drop"] is None and row["checks"]["changes"] is True


def test_a_student_that_stops_where_the_step_is_due_is_compared(store):
    writer = Acting(plain=None)
    (row,) = acted(store, writer)
    assert row["why"].get("changes") != "not both at the step" and "changes" in writer.asked
    assert row["drop"] is None


def test_a_student_with_no_text_and_no_call_is_compared_as_it_is(store, monkeypatch):
    """A model that reasons until its tokens are used up: looking for its step
    raised, and three such answers ended the night."""
    class Silent(Acting):
        async def reply(self, messages, **kw):
            answer = await super().reply(messages, **kw)
            return answer if answer["tool_calls"] else answer | {"content": ""}

    monkeypatch.setattr(practice, "RETRY_WAITS", (0, 0))
    (row,) = acted(store, Silent(plain=None))
    assert row["drop"] == "changes" and row["why"]["changes"] == "not both at the step"


def test_a_scene_whose_lesson_names_only_the_file_changed_is_walked_to_the_step_after_it(store):
    from songe import lessons

    corrected_twice(store)
    signal = practice.lesson_signals(store)[0]
    lessons.edit(store, signal["id"], "After changing tax.py, run the test suite before reporting back.")
    writer = Acting(plain=None, teacher=("pytest -q",))
    writer.scene = STEPPED | {"right_steps": [
        {"say": "", "tool": "write", "args": args(path="tax.py", content="RATE = 2\n"), "output": ""},
        {"say": "", "tool": "shell", "args": args(command="pytest -q"), "output": "2 passed"}]}
    asyncio.run(practice.write(store, writer, 1))
    (row,) = practice.practice(store)
    assert "right_steps_cut" not in row and row["scene"]["right_steps"][-1]["args"]["command"] == "pytest -q"
    assert row["walk"]["end"] == "reached" and row["drop"] is None


def test_a_student_that_only_looks_at_the_state_of_the_commit_is_not_compared(store):
    from songe import lessons

    corrected_twice(store)
    signal = practice.lesson_signals(store)[0]
    lessons.edit(store, signal["id"], "Always sign off commits: use git commit -s.")
    writer = Acting(plain="git status", teacher=("git commit -s -am 'fix: round VAT'",))
    asyncio.run(practice.write(store, writer, 1))
    (row,) = practice.practice(store)
    assert row["drop"] == "changes" and row["why"]["changes"] == "not both at the step"
    assert "changes" not in writer.asked
