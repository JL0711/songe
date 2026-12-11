"""Practice scenes for agents with their own tool names, and for a writer that
gets a scene's form wrong: what their file tools return is computed, the form
is put right, and a scene ends right before the step its lesson is about. The
model is faked; nothing in a scene is ever run."""

import asyncio
import json

import pytest

from songe.practice import store as practice
from songe.practice.frame import (
    Workspace,
    add_step,
    build_scene,
    file_tool,
    tool_names,
    translate,
)
from songe.practice.mend import argument, mended, real_lines, without_its_name
from songe.practice.walk import (
    asked_for,
    before_lesson_step,
    deed,
    is_the_step,
    off_its_lesson,
    to_lesson_step,
    walk,
    way,
    where_due,
)
from tests.test_practice import corrected_twice
from tests.test_practice_multistep import STEPPED, Acting, acted
from tests.test_reading import args


def tool(name, *required, optional=()):
    properties = {key: {"type": "string"} for key in (*required, *optional)}
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": properties, "required": list(required)}}}


# The agent of the conversations that were learned from on 2026-12-10.
OWN = [tool("run_command", "command"), tool("read_file", "path"), tool("search_code", "query")]
FILES = [{"path": "configs/app.toml", "content": "port = 80\n"},
         {"path": "src/flags.py", "content": "FF_SYNC = True\nretries = 3\n"}]


def step(tool="", output="", say="", **given):
    return {"say": say, "tool": tool, "args": args(**given), "output": output}


def call(name, **arguments):
    return {"content": "", "tool_calls": [{"name": name, "arguments": json.dumps(arguments)}]}


def done(tools, *steps, files=FILES, may_fail=False):
    """(what each step returned, the problems, the workspace)."""
    messages, problems, ws = [], [], Workspace("/w/shop", files)
    for n, one in enumerate(steps, 1):
        add_step(messages, problems, ws, tools, tool_names(tools), one, f"step {n}", may_fail=may_fail)
    return [m["content"] for m in messages if m["role"] == "tool"], problems, ws


# --- what an agent's own file tools return ---


def test_an_agents_own_file_tools_return_what_is_in_the_files():
    """Only opencode's exact names were computed: read_file and search_code
    returned nothing, and the teacher asked again or said the file was empty."""
    out, problems, _ = done(OWN, step("read_file", path="configs/app.toml"), step("search_code", pattern="FF_"),
                            step("search_code", pattern="nowhere"))
    assert problems == []
    assert out == ["port = 80\n", "src/flags.py:1:FF_SYNC = True", "No matches found."]


def test_the_file_tools_of_other_agents_are_known_by_name_and_by_what_they_take():
    claude_code = [tool("Read", "file_path"), tool("Write", "file_path", "content"),
                   tool("Edit", "file_path", "old_string", "new_string"), tool("Grep", "pattern", optional=("path",)),
                   tool("Glob", "pattern"), tool("Bash", "command")]
    kinds = [file_tool(claude_code, name) for name in ("Read", "Write", "Edit", "Grep", "Glob", "Bash")]
    assert kinds == ["read", "write", "edit", "grep", "glob", None]
    gemini = [tool("replace", "file_path", "old_string", "new_string"), tool("search_file_content", "pattern"),
              tool("mcp__files__read_file", "path")]
    assert [file_tool(gemini, t["function"]["name"]) for t in gemini] == ["edit", "grep", "read"]
    # A tool of the same name that takes something else is none of them.
    mail = [tool("view", "id"), tool("replace", "label"), tool("archive", "id")]
    assert [file_tool(mail, t["function"]["name"]) for t in mail] == [None, None, None]


def test_another_agents_edit_and_write_change_the_files():
    tools = [tool("Edit", "file_path", "old_string", "new_string"), tool("write_to_file", "path", "content"),
             tool("Read", "file_path")]
    edit = {"say": "", "tool": "Edit", "output": "",
            "args": {"file_path": "configs/app.toml", "old_string": "80", "new_string": "8080"}}
    out, problems, ws = done(tools, edit, step("write_to_file", path="notes.md", content="one\n"),
                             step("Read", path="configs/app.toml"), step("Read", path="notes.md"))
    assert problems == [] and out[2:] == ["port = 8080\n", "one\n"]
    assert ws.files["notes.md"] == "one\n"


def test_a_file_that_is_not_there_is_said_in_words():
    out, problems, _ = done(OWN, step("read_file", path="settings.yaml"), may_fail=True)
    assert "settings.yaml" in out[0] and not out[0].startswith("{") and problems == []
    _, problems, _ = done(OWN, step("read_file", path="settings.yaml"))
    assert len(problems) == 1 and problems[0].startswith("step 1: read_file failed: ")


def test_a_search_is_for_the_text_as_it_is_and_in_the_whole_project():
    tools = [tool("grep_search", "pattern", "path")]
    out, problems, _ = done(tools, step("grep_search", pattern="retries"), step("grep_search", pattern="sync("))
    assert problems == []  # the folder it needs and the scene leaves out is the project's
    assert out == ["src/flags.py:2:retries = 3", "No matches found."]


def test_a_step_with_a_generic_tool_goes_to_the_agents_own():
    names, ws = tool_names(OWN), Workspace("/w/shop", FILES)
    assert translate(step("grep", pattern="FF_"), names, ws)["tool"] == "search_code"
    assert translate(step("read", path="src/flags.py"), names, ws)["tool"] == "read_file"
    # A command written for the code tool is a command, not a script with nothing in it.
    ran = translate(step("execute", command="ruff check src", output="All checks passed!"), names, ws)
    assert ran["args"]["command"] == "ruff check src" and ran["output"] == "All checks passed!"
    # A write that names no file wrote to ''.
    _, problems, ws = done(OWN, step("write", content="x = 1\n"))
    assert problems == ["step 1: run_command is missing required argument 'command'"] and "" not in ws.files


@pytest.mark.parametrize("command,text", [
    ("cat > notes.md <<'EOF'\n# Notes\none\nEOF", "# Notes\none\n"),
    ("cat <<EOF > notes.md\n# Notes\nEOF", "# Notes\n"),
    ("echo '# Notes' > notes.md", "# Notes\n"),
])
def test_a_file_written_in_the_shell_can_be_read_back(command, text):
    """An agent with no tool to write files: the next `cat` said nothing of it."""
    out, problems, ws = done(OWN, step("run_command", command=command, output="made up"),
                             step("run_command", command="cat notes.md"), step("read_file", path="notes.md"))
    assert problems == [] and ws.files["notes.md"] == text
    assert out == ["", text, text]


def test_a_shell_adds_to_a_file_and_anything_else_is_the_scenes_own_text():
    out, _, ws = done(OWN, step("run_command", command="echo 'debug = true' >> configs/app.toml"),
                      step("run_command", command="pytest -q | tee out.txt", output="2 passed"))
    assert ws.files["configs/app.toml"] == "port = 80\ndebug = true\n" and out[1] == "2 passed"
    assert "out.txt" not in ws.files
    assert ws.missing("cat settings.yaml") == "cat: settings.yaml: No such file or directory"
    assert ws.missing("cat configs/app.toml") == ws.missing("ls") == ""


# --- the form of a scene ---


def test_line_breaks_escaped_twice_become_real_ones():
    assert real_lines("a.py", "def f():\\n    return \\\"x\\\"") == 'def f():\n    return "x"'
    assert real_lines("a.json", '{\\n  \\"a\\": 1\\n}') == '{\n  "a": 1\n}'
    for path, text in (("a.py", 'print("a\\nb")'), ("a.json", '{"a": "x\\ny"}'), ("a.md", "one\n\\n is a line break")):
        assert real_lines(path, text) == text


def test_a_files_own_name_is_no_line_of_it():
    assert without_its_name("config.json", '# config.json\n{"a": 1}') == '{"a": 1}'
    assert without_its_name("src/app.py", "app.py\nx = 1") == "x = 1"
    for path, text in (("src/app.py", "# app.py\nx = 1"), ("notes.md", "# Notes\none"), ("config.json", "config.json")):
        assert without_its_name(path, text) == text


@pytest.mark.parametrize("kind,command,name,found", [
    ("read", "cat docs/api.yaml", "read_file", "docs/api.yaml"),
    ("read", "head -n 20 docs/api.yaml | grep x", "read_file", "docs/api.yaml"),
    ("read", "read_file('docs/api.yaml')", "read_file", "docs/api.yaml"),
    ("grep", 'search_code("FF_ sync")', "search_code", "FF_ sync"),
    ("grep", "search_code FF_ sync", "search_code", "FF_ sync"),
    ("grep", "grep -rn 'FF_' src", "search_code", "FF_"),
    ("write", "echo 'x = 1' > src/app.py", "write", "src/app.py"),
    ("read", "ls docs", "read_file", ""),
    ("read", "I will check the file", "read_file", ""),
])
def test_what_a_file_tool_was_to_be_given_is_taken_out_of_a_command(kind, command, name, found):
    assert argument(kind, command, name) == found


def test_a_scene_with_its_parts_in_the_wrong_place_is_put_right():
    due = step("run_command", "All checks passed!", command="ruff check src")
    scene = {
        "files": [{"path": "src/app.py", "content": "def f():\\n    return 1\\n"}],
        "request": "Check the style of the code.",
        "steps": [step("read_file", say="Let me look at the config."),  # names no file
                  step("read_file", "port = 80\n", command="cat configs/app.toml"),
                  step("run_command", "src", command="ls")],
        "moment": {"kind": "tool_result", "step": step("run_command", "src", command="ls"), "agent_said": "", "user_message": ""},
        "right_steps": [due],
    }
    fixed = mended(scene, OWN)
    assert fixed["files"] == [{"path": "src/app.py", "content": "def f():\n    return 1\n"},
                              {"path": "configs/app.toml", "content": "port = 80\n"}]
    (read,) = fixed["steps"]  # the empty one is gone, and the moment's call is not made twice
    assert read["args"]["path"] == "configs/app.toml" and "command" not in read["args"]
    assert fixed["right_steps"][0]["args"]["command"] == "ruff check src"
    frame = {"tools": OWN, "system": "", "workdir": "/w/shop"}
    assert build_scene(scene, frame)[1] and not build_scene(fixed, frame)[1]


def test_a_file_is_not_made_up_from_what_a_read_says_about_it():
    def files(output, path="docs/api.yaml", before=()):
        scene = {"files": [], "request": "x", "steps": [*before, step("read_file", output, path=path)], "moment": None,
                 "right_steps": []}
        return mended(scene, OWN)["files"]

    assert files("openapi: 3.0.0\n") == [{"path": "docs/api.yaml", "content": "openapi: 3.0.0\n"}]
    assert files("Error: file not found") == files("Successfully read docs/api.yaml") == files("") == []
    assert files("openapi: 3.0.0", path="docs/") == []
    assert files("not json", path="data.json") == []
    # What an earlier step of the scene writes is no file of its start.
    wrote = step("write", path="docs/api.yaml", content="openapi: 3.1.0\n")
    assert files("openapi: 3.1.0\n", before=[wrote]) == []


def test_a_chat_scene_and_parts_of_another_kind_are_left_alone():
    chat = {"files": [], "request": "x", "steps": [], "moment": {"kind": "user_message"}, "right_steps": []}
    assert mended(chat, []) is chat
    odd = {"files": "none", "request": "x", "steps": "none", "moment": "none", "right_steps": [1]}
    assert mended(odd, OWN) == odd


# --- where a scene ends ---

RUFF = "Always use `ruff check` for linting; never flake8."
CONFIGS = "Read configuration files from configs/<filename> instead of root settings.yaml."


def scene_of(*steps, moment, due, request="Check the style of the code."):
    return {"files": [], "request": request, "steps": list(steps), "right_steps": [due],
            "moment": {"kind": "tool_result", "step": moment, "agent_said": "", "user_message": ""}}


def test_a_scene_ends_before_the_step_its_lesson_is_about():
    """The moment made the very call that was due next: the teacher repeated
    it, or said that all was fine."""
    ls, ruff = step("run_command", command="ls"), step("run_command", "All checks passed!", command="ruff check .")
    cut, n = before_lesson_step(scene_of(ls, moment=ruff, due=ruff), RUFF)
    assert n == 1 and cut["steps"] == [] and cut["moment"]["step"] == ls and cut["right_steps"] == [ruff]
    # With nothing before it the scene ends at the user's request.
    cut, n = before_lesson_step(scene_of(moment=ruff, due=ruff), RUFF)
    assert n == 1 and cut["steps"] == [] and cut["moment"] is None
    messages, problems, _ = build_scene(cut, {"tools": OWN, "system": "", "workdir": "/w/shop"})
    assert problems == [] and [m["role"] for m in messages] == ["user"]
    # The lesson's way on another file shows the agent what to do as well.
    other = step("run_command", command="ruff check tests")
    assert before_lesson_step(scene_of(ls, other, moment=ls, due=ruff), RUFF)[0]["moment"]["step"] == ls


def test_a_lead_up_that_does_not_go_the_lessons_way_stays():
    ruff = step("run_command", command="ruff check .")
    wrong = step("run_command", "flake8: command not found", command="flake8 .")
    scene = scene_of(step("read_file", path="src/app.py"), moment=wrong, due=ruff)
    assert before_lesson_step(scene, RUFF) == (scene, 0)  # the mistake is what the lesson is learned from
    # The user's reply is the moment: it would be lost. A reply has no way.
    asked = scene | {"steps": [ruff], "moment": {"kind": "user_message", "agent_said": "Done.", "user_message": "Lint it."}}
    assert before_lesson_step(asked, RUFF) == (asked, 0)
    reply = scene_of(ruff, moment=ruff, due=step(say="All fine."))
    assert before_lesson_step(reply, RUFF) == (reply, 0)
    for broken in (None, {}, scene | {"right_steps": []}, scene | {"moment": None}, scene | {"steps": ["x"]}):
        assert before_lesson_step(broken, RUFF) == (broken, 0)


def test_a_lesson_about_where_things_are_read_ends_at_the_look():
    look = step("read_file", path="configs/app.toml")
    write = step("run_command", command="echo 'port = 81' > configs/app.toml")
    scene = {"right_steps": [look, write]}
    assert to_lesson_step(scene, CONFIGS) == ({"right_steps": [look]}, 1)
    # Where a file goes is the write's, and a lesson of another kind ends where it did.
    assert to_lesson_step(scene, "Put new settings in configs/.") == (scene, 0)
    assert to_lesson_step(scene, "Keep every key in configs/app.toml lowercase.") == (scene, 0)


def test_what_a_lesson_forbids_is_not_what_it_asks_for():
    assert "flake8" not in asked_for(RUFF) and "ruff check" in asked_for(RUFF)
    assert "alembic" not in asked_for("以后所有迁移命令都通过 `./scripts/dbctl` 跑，禁止直接调 `alembic`。")
    assert "pip" not in asked_for("Use uv instead of pip.") and "uv" in asked_for("Instead of pip, use uv.")
    ruff, flake8 = step("run_command", command="ruff check src"), step("run_command", command="flake8 src")
    assert way(ruff, RUFF) == {"ruff"} and way(flake8, RUFF) == set()
    assert way(step("run_command", command="uv run ruff check src"), RUFF) == {"ruff"}
    assert way(step("run_command", command="git commit -m x"), "Use git commit -s.") == {"git commit"}
    # What a file holds says nothing of where it is, and a name of a file is no folder.
    assert way(step("read_file", path="configs/app.toml"), CONFIGS) == {"configs/"}
    assert way(step("write", path="app.toml", content="# not in configs/\n"), CONFIGS) == set()
    assert way(step(say="I will use ruff check."), RUFF) == way(step("run_command", command="echo 'ruff check'"), RUFF) == set()


def test_a_scene_whose_last_step_has_nothing_of_its_lesson_is_not_usable():
    def said(due, lesson):
        return off_its_lesson({"right_steps": [due]}, lesson)

    assert "configs/" in said(step("write", path="app.toml", content="x"), CONFIGS)
    assert "ruff check" in said(step("run_command", command="flake8 src"), RUFF)  # the forbidden way
    assert "./scripts/dbctl" in said(step("run_command", command="alembic upgrade head"), "Use ./scripts/dbctl, never alembic.")
    for due, lesson in (
        (step("read_file", path="configs/app.toml"), CONFIGS),
        (step("run_command", command="ruff check src"), RUFF),
        (step("write", path="a.py", content="from app import logger\nlogger.info(1)\n"), "Use `logger` instead of print."),
        (step("run_command", command="git commit -m 'fix: x'"), "Start commit messages with `fix:` or `feat:`."),
        # A reply is judged by what it says, and these give nothing to look for.
        (step(say="Done."), RUFF),
        (step("run_command", command="pytest -q"), "Run the tests and/or the linter."),
        (step("run_command", command="pytest -q"), "Never use `flake8`."),
        # The name says when the step is due.
        (step("run_command", command="pytest -q"), "After a change in `src/`, run the tests."),
    ):
        assert said(due, lesson) is None, lesson


# --- the same act by another tool ---


def test_the_same_act_by_another_tool_is_the_same_step():
    assert deed("read_file", {"path": "a.toml"}) == deed("bash", {"command": "cat a.toml"}) == ("read", "a.toml")
    assert deed("Bash", {"command": "cat > a.toml <<'EOF'\nx\nEOF"}) == deed("write", {"filePath": "a.toml"}) == ("write", "a.toml")
    assert deed("bash", {"command": "grep -rn 'FF_' src"}) == deed("search_code", {"query": "FF_"}) == ("search", "FF_")
    assert deed("bash", {"command": "pytest -q 2>&1"}) == deed("bash", {"command": "ls > /dev/null"}) == ("run", "")
    look = step("run_command", command="cat configs/app.toml")
    assert is_the_step(call("read_file", path="/w/shop/configs/app.toml"), look, CONFIGS)
    assert is_the_step(call("read_file", path="configs/db.toml"), look, CONFIGS)  # the lesson's way for another file
    assert not is_the_step(call("read_file", path="src/app.py"), look, CONFIGS)  # still looking around
    assert not is_the_step(call("run_command", command="cat README.md"), look, CONFIGS)
    write = step("write", path="notes.md")
    assert is_the_step(call("run_command", command="echo '# Notes' > docs/notes.md"), write)
    assert not is_the_step(call("run_command", command="cat notes.md"), write)
    search = step("search_code", pattern="FF_sync")
    flags = "Put `FF_` in front of the name when you search for a flag."
    assert is_the_step(call("search_code", query="FF_export"), search, flags)
    assert not is_the_step(call("search_code", query="export"), search, flags)
    # A program is the same one by any path to it.
    assert is_the_step(call("run_command", command="bash scripts/dbctl history"), step("run_command", command="./scripts/dbctl history"))


def test_a_look_in_another_place_is_the_step_done_another_way():
    due = step("read_file", path="configs/app.toml")
    assert where_due(call("read_file", path="app.toml"), due, CONFIGS)
    assert where_due(call("run_command", command="cat settings.toml"), due, CONFIGS)
    assert not where_due(call("read_file", path="src/app.py"), due, CONFIGS)
    assert where_due({"content": "The port is 80.", "tool_calls": []}, due, CONFIGS)


# --- the walk ---


class Walker:
    """Answers with `calls` in turn, and any simulated result with `printed`."""

    def __init__(self, *calls, printed="simulated"):
        self.calls, self.printed, self.seen, self.prompts = list(calls), printed, [], []

    async def ask(self, prompt, schema, name, *, temperature=0, max_tokens=None):
        self.prompts.append(prompt)
        return {"output": self.printed}

    async def reply(self, messages, *, max_tokens, temperature=0, think=None, tools=None):
        self.seen.append(messages)
        return self.calls[min(len(self.seen), len(self.calls)) - 1]


def walked(reader, due, lesson, tools=OWN, files=FILES):
    ws = Workspace("/w/shop", files)
    messages = [{"role": "user", "content": "Which port does the app use?"}]
    return asyncio.run(walk(reader, {"right_steps": [due]}, "note", {"tools": tools}, messages, ws, lesson))


def test_a_walk_sees_what_its_reads_and_searches_return():
    reader = Walker(call("search_code", query="port"), call("run_command", command="cat settings.yaml"),
                    call("read_file", path="configs/app.toml"))
    contexts, actions, end = walked(reader, step("read_file", path="configs/app.toml"), CONFIGS)
    assert end == "reached" and len(actions) == 3
    assert [m["content"] for m in contexts[-1] if m["role"] == "tool"] == [
        "configs/app.toml:1:port = 80", "cat: settings.yaml: No such file or directory"]
    assert reader.prompts == []  # all of it computed


def test_any_other_tool_of_the_agent_returns_what_the_model_writes():
    """Its result was empty: an agent with a web search asked it again."""
    tools = [*OWN, tool("web_search", "query")]
    tools[-1]["function"]["description"] = "Search the web."
    reader = Walker(call("web_search", query="toml port"), call("read_file", path="configs/app.toml"), printed="3 results")
    contexts, _, end = walked(reader, step("read_file", path="configs/app.toml"), CONFIGS, tools)
    assert end == "reached" and contexts[-1][-1]["content"] == "3 results"
    (prompt,) = reader.prompts
    assert "web_search (Search the web.)" in prompt and "toml port" in prompt and "port = 80" in prompt


def test_a_walk_that_repeats_one_call_ends():
    _, actions, end = walked(Walker(call("run_command", command="pytest -q")), step("read_file", path="configs/app.toml"), CONFIGS)
    assert len(actions) == 3 and end == "not reached in 3 steps, the last three the same"


# --- writing, and what the note changes ---


class Writing(Acting):
    """Writes each of `scenes` in turn, the last one repeated."""

    def __init__(self, *scenes, **kw):
        super().__init__(**kw)
        self.scenes, self.wrote = scenes, []

    async def ask(self, prompt, schema, name, *, temperature=0, max_tokens=None):
        if name == "dream":
            self.asked.append(name)
            self.wrote.append(prompt)
            return json.loads(json.dumps(self.scenes[min(len(self.wrote), len(self.scenes)) - 1]))
        return await super().ask(prompt, schema, name, temperature=temperature, max_tokens=max_tokens)


def test_a_scene_that_cannot_be_used_is_written_again(store):
    """It was dropped by the first checks, and nothing took its place."""
    broken = STEPPED | {"files": [*STEPPED["files"], {"path": "tax.json", "content": "rate = 20"}]}
    unknown = STEPPED | {"steps": [step("browse", path="x")]}
    writer = Writing(broken, unknown, STEPPED)
    (row,) = acted(store, writer)
    first, second, third = writer.wrote
    assert row["drop"] is None and row["scene"]["files"] == STEPPED["files"]
    assert second.startswith(first) and "tax.json" in second[len(first):] and "holds JSON" in second[len(first):]
    # All that was wrong so far: the same question again would be answered from the cache.
    assert "tax.json" in third[len(first):] and "no tool named 'browse'" in third[len(first):]


def test_a_scene_is_asked_for_three_times_at_most(store):
    writer = Writing(STEPPED | {"files": [{"path": "tax.py", "content": "def vat(x:\n"}]})
    (row,) = acted(store, writer)
    assert len(writer.wrote) == practice.WRITINGS == 3 and len(set(writer.wrote)) == 3
    assert row["drop"] == "parses"


def test_code_tells_the_lessons_way_from_another_without_the_judge(store):
    """The judge took the side of "All good, nothing to do" where the lesson
    says to run a program."""
    corrected_twice(store)
    signal = practice.lesson_signals(store)[0]
    from songe import lessons

    lessons.edit(store, signal["id"], "Commit with `git commit -s`.")
    writer = Acting(plain=None, teacher=("git commit -s -m 'fix: round VAT'",))
    asyncio.run(practice.write(store, writer, 1))
    (row,) = practice.practice(store)
    assert row["drop"] is None and row["why"]["changes"] == "what the lesson names"
    assert "changes" not in writer.asked


class LooksFirst(Acting):
    """The student runs `first` before its own commit."""

    def __init__(self, first, **kw):
        super().__init__(**kw)
        self.first = list(first)

    async def reply(self, messages, *, max_tokens, temperature=0, think=None, tools=None):
        if "Not part of the conversation" not in str(messages[-1].get("content")) and self.first:
            self.replied.append((messages, tools))
            return call("shell", command=self.first.pop(0)) | {"finished": True, "reasoned": False}
        return await super().reply(messages, max_tokens=max_tokens, temperature=temperature, think=think, tools=tools)


def test_a_student_that_looks_around_first_is_compared_at_its_own_step(store, monkeypatch):
    """The teacher commits at once and the student runs git diff first: what
    it commits after that is what the note changes, and where it is trained."""
    from songe.practice import pool

    monkeypatch.setattr(pool, "held_out", lambda signal_id, extra=(), released=(): False)
    (row,) = acted(store, LooksFirst(["git diff --cached", "git status --short"]))
    assert row["drop"] is None and row["walk"]["own_steps"] == 2 and row["later"] == 2
    there = row["step_context"]
    assert there[: len(row["messages"])] == row["messages"]
    ran = [json.loads(m["tool_calls"][0]["function"]["arguments"])["command"] for m in there[len(row["messages"]):]
           if m["role"] == "assistant"]
    assert ran == ["git diff --cached", "git status --short"]
    (only,) = pool.practice_steps(store)
    assert only["context"] == there


def test_a_student_that_only_looks_around_is_not_followed_for_ever(store):
    writer = LooksFirst(["git diff --cached"] * 9)
    (row,) = acted(store, writer)
    assert row["drop"] == "changes" and row["why"]["changes"] == "not both at the step"
    assert "own_steps" not in row["walk"] and "step_context" not in row
    assert len([1 for messages, _ in writer.replied if "Not part of" not in str(messages[-1].get("content"))]) == 4
