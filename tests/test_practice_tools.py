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
    at_step,
    build_scene,
    file_tool,
    frame_from_request,
    tool_names,
    translate,
)
from songe.practice.mend import argument, mended, real_lines, without_its_name
from songe.practice.walk import (
    asked_for,
    before_lesson_step,
    deed,
    is_the_step,
    make,
    off_its_lesson,
    programs,
    to_lesson_step,
    walk,
    way,
    where_due,
)
from tests.test_practice import corrected_twice
from tests.test_practice_multistep import STEPPED, Acting, acted
from tests.test_reading import args
from tests.test_responses import CODEX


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


def raw(tool, output="", **given):
    """A step with arguments of the tool's own names, or of any type."""
    return {"say": "", "tool": tool, "args": given, "output": output}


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


def test_an_argument_that_is_no_text_is_taken_as_one():
    """A search for the number 404, package.json with an object as its
    content, notes.md as a list of its lines: each raised, and three such
    scenes in a row ended the night."""
    tools = [*OWN, tool("write_file", "path", "content"), tool("edit_file", "path", "old_string", "new_string")]
    files = [{"path": "app.toml", "content": "port = 80\n"}, {"path": "package.json", "content": {"name": "shop"}}]
    out, problems, ws = done(
        tools, raw("search_code", query=80), raw("edit_file", path="app.toml", old_string=80, new_string=8080),
        raw("run_command", command=["bash", "-lc", "cat app.toml"]), raw("write_file", path="a.json", content=["1"]),
        raw("read_file", path="package.json"), step("shell", output=404, command="curl x"),
        raw("write_file", path="notes.md", content=["one", "two"]), files=files)
    assert problems == [] and json.loads(ws.files["a.json"]) == ["1"] and ws.files["notes.md"] == "one\ntwo"
    assert out[0] == "app.toml:1:port = 80" and out[2] == "port = 8080\n"
    assert json.loads(out[4]) == {"name": "shop"} and out[5] == "404"


@pytest.mark.parametrize("tools,name,found", [
    (OWN, "search_code", True),
    ([tool("grep_search", "query")], "grep_search", True),
    ([*OWN, tool("mcp__files__search_files", "pattern"), tool("mcp__files__read_file", "path")], "mcp__files__search_files", True),
    ([*OWN, tool("mcp__github__search_code", "query")], "mcp__github__search_code", False),
    ([tool("search_code", "query"), tool("search_issues", "query")], "search_code", False),
    ([tool("file_search", "query"), tool("web_search", "query")], "file_search", False),
    ([tool("execute_bash", "command"), tool("finish", "message")], "execute_bash", False),
])
def test_a_service_s_search_returns_what_its_writer_says(tools, name, found):
    """GitHub's search_code and a chat client's file_search said that nothing
    was found, and the answer after it named page 2 of a document."""
    from songe.practice.prompts import tools_section

    out, problems, _ = done(tools, step(name, "refunds.pdf, page 2", pattern="retries", command="ls"))
    assert problems == [] and out == ["src/flags.py:2:retries = 3" if found else "refunds.pdf, page 2"]
    # What is computed is what the writer is told of.
    assert not found or "no file or shell tools" not in tools_section(tools, tools)


@pytest.mark.parametrize("name,types,called", [
    ("read_file", {"filepath": "string"}, {"filepath": "configs/app.toml"}),  # Continue
    ("execute_command", {"command": "string", "requires_approval": "boolean"}, {"command": "ls", "requires_approval": False}),  # Cline
    ("execute_command", {"command": "string", "cwd": ["string", "null"]}, {"command": "ls", "cwd": "."}),  # Roo Code
    ("bash", {"command": "string", "description": "string", "timeout": "number"},
     {"command": "ls", "description": "Look around.", "timeout": 0}),  # opencode
    ("terminal", {"command": "string", "mode": {"type": "string", "enum": ["sync", "async"]}}, {"command": "ls", "mode": "sync"}),
    ("shell", {"command": "array"}, {"command": ["bash", "-lc", "ls"]}),  # Codex before exec_command
    ("grep_search", {"query": "string", "isRegexp": "boolean"}, {"query": "port", "isRegexp": False}),  # VS Code
])
def test_a_step_has_all_that_the_agents_tool_requires(name, types, called):
    """A scene has no field for Cline's requires_approval: not one scene of
    such an agent was built."""
    own = tool(name, *types)
    for key, kind in types.items():
        own["function"]["parameters"]["properties"][key] = kind if isinstance(kind, dict) else {"type": kind}
    messages, problems = [], []
    one = step(name, say="Look around.", path="configs/app.toml", pattern="port", command="ls")
    add_step(messages, problems, Workspace("/w/shop", FILES), [own], {name}, one, "step 1")
    assert problems == [] and json.loads(messages[0]["tool_calls"][0]["function"]["arguments"]) == called
    assert messages[1]["content"] in ("port = 80\n", "configs\nsrc", "configs/app.toml:1:port = 80")


def test_codexs_shell_is_a_shell():
    """Its exec_command was none: `git status` was taken for the commit that
    was due, and a scene with the generic names did not build."""
    from songe.responses import to_chat

    tools = to_chat(CODEX)[0]["tools"]
    out, problems, _ = done(tools, step("read", path="configs/app.toml"), step("shell", "2 passed", command="pytest -q"))
    assert problems == [] and out == ["port = 80\n", "2 passed"]
    commit = step("exec_command", command="git commit -m 'fix: x'")
    assert is_the_step(call("exec_command", cmd="git commit -am 'fix: round VAT'"), commit)
    assert not is_the_step(call("exec_command", cmd="git status --short"), commit)
    # It lists nothing as required; without a command it is no call.
    assert done(tools, step("exec_command"))[1] == ["step 1: exec_command is missing required argument 'cmd'"]


@pytest.mark.parametrize("name,given,found", [
    ("Grep", {"pattern": "ff_sync"}, "src/flags.py:1:FF_SYNC = True"),  # as with -i
    ("Grep", {"pattern": "*.toml"}, "configs/app.toml"),
    ("Glob", {"pattern": "**/*.{toml,yaml}"}, "configs/app.toml"),
    ("Glob", {"pattern": "/w/shop/src/**/*.py"}, "src/flags.py"),
    ("Glob", {"pattern": "*.toml", "path": "src"}, "No files found."),
    ("glob", {"pattern": "**/*.{toml,yaml}"}, "/w/shop/configs/app.toml"),
])
def test_a_search_finds_what_is_there(name, given, found):
    """**/*.{ts,tsx} and a pattern with a full path found no file at all."""
    tools = [tool("Grep", "pattern"), tool("Glob", "pattern", optional=("path",)), tool("glob", "pattern")]
    assert done(tools, raw(name, **given))[:2] == ([found], [])


def test_a_search_in_the_shell_is_for_the_text_as_it_is():
    """pi has no search tool: its `grep -rn 'def main('` said "Invalid regular
    expression", where grep finds the line."""
    files = [{"path": "app.py", "content": "def main():\n    pass\n"}]
    assert done([tool("bash", "command")], step("grep", pattern="def main("), files=files)[0] == ["app.py:1:def main():"]


@pytest.mark.parametrize("name", ["patch", "search_replace", "single_find_and_replace"])
def test_any_agents_edit_changes_the_file(name):
    """The result said that the edit was made, and the next read showed the
    old text. A whole patch is left to who writes the result."""
    tools = [*OWN, tool(name, optional=("path", "old_string", "new_string", "patch"))]
    out, problems, _ = done(tools, raw(name, path="configs/app.toml", old_string="80", new_string="81"),
                            raw(name, "Patched 2 files.", patch="*** Begin Patch"), step("read_file", path="configs/app.toml"))
    assert problems == [] and out[1:] == ["Patched 2 files.", "port = 81\n"]


def test_a_path_with_backslashes_is_found():
    """Windows: read_file said "File not found" of configs\\app.toml."""
    tools = [*OWN, tool("grep_search", "query", "path")]
    out, problems, _ = done(tools, step("read_file", path="configs\\app.toml"), raw("grep_search", query="port", path=".\\configs"))
    assert problems == [] and out == ["port = 80\n", "configs/app.toml:1:port = 80"]
    system = {"role": "system", "content": "Working directory: C:\\work\\shop"}
    frame = frame_from_request({"messages": [system], "tools": tools}, "demo")
    assert frame["workdir"] == "C:/work/demo"  # it was ./demo
    assert Workspace(frame["workdir"], FILES).rel("C:\\work\\demo\\configs\\app.toml") == "configs/app.toml"


@pytest.mark.parametrize("command,changed", [
    ("cd configs && echo 'port = 81' > app.toml", {"configs/app.toml": "port = 81\n"}),
    ("cat > a.py <<'EOF'\nA = 1\nEOF\ncat > b.py <<'EOF'\nB = 2\nEOF", {}),
])
def test_a_shell_writes_where_and_what_it_says(command, changed):
    """`cd configs && echo ... > app.toml` made an app.toml beside configs/,
    and two files written by one command were one with both in it."""
    _, problems, ws = done(OWN, step("run_command", command=command))
    assert problems == [] and ws.files == {f["path"]: f["content"] for f in FILES} | changed
    assert done(OWN, step("run_command", command="cd configs && ls"))[0] == ["app.toml"]


# --- the form of a scene ---


def test_line_breaks_escaped_twice_become_real_ones():
    assert real_lines("a.py", "def f():\\n    return \\\"x\\\"") == 'def f():\n    return "x"'
    assert real_lines("a.json", '{\\n  \\"a\\": 1\\n}') == '{\n  "a": 1\n}'
    for path, text in (("a.py", 'print("a\\nb")'), ("a.json", '{"a": "x\\ny"}'), ("a.md", "one\n\\n is a line break")):
        assert real_lines(path, text) == text


@pytest.mark.parametrize("path,text", [
    ("lines.js", 'module.exports = (text) => text.split("\\n");'),
    ("csv.ts", "export const rows = (text: string) => text.split(/\\r?\\n/);"),
    (".env", 'KEY="-----BEGIN KEY-----\\nMIIE\\n-----END KEY-----"'),
    ("", '{"subject": "Invoice \\"June\\"", "body": "Hi,\\n\\nit is wrong."}'),  # what a mail tool returned
    ("", "C:\\Users\\nina\\shop"),
    ("", ".\\tests\\new_api"),
])
def test_a_line_break_that_belongs_to_the_text_stays(path, text):
    """text.split("\\n") became a string that does not end, and a mail no JSON."""
    assert real_lines(path, text) == text


def test_the_line_breaks_of_a_text_are_told_apart():
    """What was escaped twice is put right around a string with \\n in it,
    after a path, and in a docstring."""
    assert real_lines("a.js", "const nl = '\\\\n';\\nmodule.exports = nl;") == "const nl = '\\n';\nmodule.exports = nl;"
    assert real_lines("", "C:\\Users\\nina\\app.toml\\nDone") == "C:\\Users\\nina\\app.toml\nDone"
    assert real_lines("a.py", '"""Rounds.\\n\\nTo cents."""\\nx = 1') == '"""Rounds.\n\nTo cents."""\nx = 1'


def test_a_files_own_name_is_no_line_of_it():
    assert without_its_name("config.json", '# config.json\n{"a": 1}') == '{"a": 1}'
    assert without_its_name("src/app.py", "app.py\nx = 1") == "x = 1"
    for path, text in (("src/app.py", "# app.py\nx = 1"), ("notes.md", "# Notes\none"), ("config.json", "config.json")):
        assert without_its_name(path, text) == text


@pytest.mark.parametrize("kind,command,name,found", [
    ("read", "cat docs/api.yaml", "read_file", "docs/api.yaml"),
    ("read", "head -n 20 docs/api.yaml | grep x", "read_file", "docs/api.yaml"),
    ("read", "read_file('docs/api.yaml')", "read_file", "docs/api.yaml"),
    ("read", "type configs\\app.toml", "read_file", "configs/app.toml"),
    ("grep", 'search_code("FF_ sync")', "search_code", "FF_ sync"),
    ("grep", "search_code FF_ sync", "search_code", "FF_ sync"),
    ("grep", "grep -rn 'FF_' src", "search_code", "FF_"),
    ("grep", "grep -rn FF_ src", "grep", "FF_"),
    ("grep", "rg -g '*.py' FF_ src", "grep", "FF_"),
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


def test_a_file_that_changes_in_the_scene_is_shown_as_it_was_written():
    """`cat app.yaml`, `sed -i`, `cat app.yaml` showed the first text twice,
    and what `echo ... >> .env` adds stood in .env twice."""
    def files(*steps):
        return mended(scene_of(*steps, moment=step("run_command", command="pwd"), due=step()), OWN)["files"]

    def cat(path, output):
        return step("run_command", output, command=f"cat {path}")

    edited = step("run_command", command="sed -i 's/80/81/' app.yaml")
    assert files(cat("app.yaml", "port: 80"), edited, cat("app.yaml", "port: 81")) == []
    assert files(step("run_command", command="echo 'DEBUG=1' >> .env"), cat(".env", "PORT=80\nDEBUG=1")) == []
    assert files(cat("app.yaml", "port: 80"), cat("app.yaml", "port: 80")) == [{"path": "app.yaml", "content": "port: 80"}]


def test_a_call_made_again_stays_when_it_returned_something_else():
    """A health check that said "starting" and then "ok" lost the first."""
    def left(*outputs):
        first, again = (step("run_command", output, command="curl -s :80/health") for output in outputs)
        return mended(scene_of(first, moment=again, due=step()), OWN)["steps"]

    assert [s["output"] for s in left("starting", "ok")] == ["starting"]
    assert left("ok", "ok") == left("", "ok") == []


@pytest.mark.parametrize("tools,name,given,args", [
    ([tool("read", "filePath")], "read", {"filePath": "configs/app.toml"}, {"path": "configs/app.toml"}),
    (OWN, "search_code", {"query": "FF_"}, {"pattern": "FF_"}),
    (OWN, "run_command", {"json": '{"command": "ls src"}'}, {"command": "ls src"}),
    ([tool("exec_command", "cmd")], "exec_command", {"cmd": "ls src"}, {"command": "ls src"}),
])
def test_a_step_with_the_tools_own_argument_names_is_kept(tools, name, given, args):
    """A server that does not hold the model to the schema: such a step was
    dropped as one that names nothing."""
    scene = mended(scene_of(raw(name, "x", **given), moment=step("run_command", command="pwd"), due=step()), tools)
    assert [s["args"] for s in scene["steps"]] == [args]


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


@pytest.mark.parametrize("lesson,command", [
    ("After a change in src/, run `pytest`.", "pytest"),
    ("Run the tests again after every fix.", "pytest -q"),
    ("Rerun the pytest suite to see that it passes.", "pytest -q"),
    ("Show me the `git diff` at the end.", "git diff"),
    ("Nach jeder Änderung `cargo test` laufen lassen.", "cargo test"),
    ("改完代码以后要再跑一遍 `npm test`。", "npm test"),
    ("最后跑一遍 `npm test`。", "npm test"),
    ("After a change in src/, run the tests.", "pytest src/"),  # the change is in the folder that the step names too
])
def test_a_step_that_is_due_after_a_change_is_not_done_before_it(lesson, command):
    """The failing `pytest` before the fix was taken for the one due after it:
    the scene was cut to the user's request, where the agent runs the tests
    with the note and without it."""
    run, fix = step("run_command", "1 failed", command=command), step("write", path="src/cart.py", content="x = 1\n")
    scene = scene_of(run, moment=fix, due=run)
    assert before_lesson_step(scene, lesson) == (scene, 0)
    cut, n = before_lesson_step(scene_of(run, fix, moment=run, due=run), lesson)  # done after the change as well
    assert n == 1 and cut["steps"] == [run] and cut["moment"]["step"] == fix


def test_a_change_that_is_itself_the_step_is_not_one_that_makes_it_due():
    """The line in CHANGELOG.md is a change of a file too, and shows the way."""
    fix, line = step("write", path="src/cart.py", content="x = 1\n"), step("write", path="CHANGELOG.md", content="- VAT\n")
    cut, n = before_lesson_step(scene_of(fix, moment=line, due=line), "After every change add a line to CHANGELOG.md.")
    assert n == 1 and cut["steps"] == [] and cut["moment"]["step"] == fix


def test_a_look_into_the_folder_a_program_works_on_is_not_its_run():
    """The `cat src/cart.py` before it was taken for the `ruff check src/`
    that is due, and the scene cut to the user's request."""
    lesson, look = "Lint src/ with `ruff check`, never flake8.", step("run_command", "x = 1", command="cat src/cart.py")
    scene = scene_of(look, moment=step("write", path="src/cart.py", content="x = 2\n"), due=step("run_command", command="ruff check src/"))
    assert before_lesson_step(scene, lesson) == (scene, 0)
    tests = scene | {"right_steps": [step("run_command", command="cd src && make test")]}
    assert before_lesson_step(tests, "The tests of the shop are in src/.") == (tests, 0)
    assert before_lesson_step(scene | {"right_steps": [step("run_command", command="cat src/tax.py")]}, "Read the code in src/ first.")[1] == 2


def test_the_runner_of_a_lessons_program_in_the_lead_up_is_not_its_step():
    """"Use uv add, never pip": the scene was cut before the `uv run pytest`
    that shows which package is missing."""
    tests = step("run_command", "ModuleNotFoundError: No module named 'httpx'", command="uv run pytest -q")
    scene = scene_of(moment=tests, due=step("run_command", command="uv add httpx"))
    assert before_lesson_step(scene, "Add packages with `uv add`, never with pip.") == (scene, 0)
    assert before_lesson_step(scene, "Use uv, never pip.")[1] == 1  # any use of it shows the way


def test_only_what_a_shell_step_runs_is_what_it_does():
    """Live (qwen3:4b-instruct): `alembic upgrade head` with "Example:
    ./scripts/dbctl migrate" in its `code` was cut as the lesson's step, and a
    commit with `FF_` beside it passed for a search with that prefix."""
    dbctl, flags = "Use ./scripts/dbctl for all migrations, never alembic.", "Put `FF_` in front of every feature flag you search."
    wrong = step("run_command", command="alembic upgrade head", code="# Example: ./scripts/dbctl migrate")
    scene = scene_of(moment=wrong, due=step("run_command", command="./scripts/dbctl migrate"))
    assert before_lesson_step(scene, dbctl) == (scene, 0)
    commit = step("run_command", command="git commit -am 'FF_ batch export'", code="FF_ batch export")
    assert "ff_" in off_its_lesson({"right_steps": [commit]}, flags)
    assert way(step("run_command", command="python app.py", path="settings.yaml"), "The port is in settings.yaml.") == set()
    assert way(step("run_command", code="cat configs/app.toml"), CONFIGS) == {"configs/"}  # its command, in another field


def test_a_path_is_the_same_one_as_windows_writes_it():
    """The teacher's read of configs\\app.toml was still looking around."""
    look = step("read_file", path="configs/app.toml")
    assert is_the_step(call("read_file", path="C:\\w\\shop\\configs\\app.toml"), look, CONFIGS)
    assert not is_the_step(call("read_file", path="C:\\w\\shop\\app.toml"), look, CONFIGS)
    assert is_the_step(call("write", filePath="src\\cart.py", content="x"), step("write", path="src/cart.py"))
    assert way(step("write", path="deploy\\Dockerfile"), "Use USER appuser in every Dockerfile.") == {"dockerfile"}


def test_a_lesson_about_where_things_are_read_ends_at_the_look():
    look = step("read_file", path="configs/app.toml")
    write = step("run_command", command="echo 'port = 81' > configs/app.toml")
    scene = {"right_steps": [look, write]}
    assert to_lesson_step(scene, CONFIGS) == ({"right_steps": [look]}, 1)
    # Where a file goes is the write's, and a lesson of another kind ends where it did.
    assert to_lesson_step(scene, "Put new settings in configs/.") == (scene, 0)
    assert to_lesson_step(scene, "Keep every key in configs/app.toml lowercase.") == (scene, 0)


def test_a_look_is_the_step_only_where_one_clause_names_both():
    """"CHANGELOG.md: one line each, so that people read it" was practised at
    the read of CHANGELOG.md, not at the line that is written."""
    look, write = step("read_file", path="CHANGELOG.md"), step("write", path="CHANGELOG.md", content="- Round VAT\n")
    scene, rule = {"right_steps": [look, write]}, "Every change gets a line in CHANGELOG.md."
    for lesson in ("Keep each entry of CHANGELOG.md on one line, so that people read it.", "CHANGELOG.md 每条只写一行，方便大家看。"):
        assert to_lesson_step(scene, lesson) == (scene, 0), lesson
    assert to_lesson_step(scene, f"{rule}\nI read CHANGELOG.md, it has no line for this.", rule) == (scene, 0)


@pytest.mark.parametrize("lesson,right,end", [
    ("Run `terraform plan` before `terraform apply`.", ["terraform plan", "terraform apply"], "terraform plan"),
    ("After a change, run the tests before you push.", ["echo 'x = 2' > tax.py", "pytest -q && git push"], "pytest -q"),
    ("Never commit on main, make a branch first.", ["git switch -c vat", "git commit -am x"], "git switch -c vat"),
    ("提交前先看一遍改动。", ["git diff", "git commit -am x"], "git diff"),
    ("以后改代码前先看文件。", ["ls", "cat tax.py", "echo 'x = 2' > tax.py"], "cat tax.py"),
    ("Ask me before you delete anything.", ["ls old", "May I delete old/?", "rm -rf old"], "May I delete old/?"),
    ("Review `git diff --staged` before every commit.", ["git diff --staged && git commit -m x"], "git diff --staged"),
    ("Stage files by name, never with `git add -A`.", ["pytest -q", "git add tax.py && git commit -m x"], "git add tax.py"),
    ("All config files are in configs/; look there.", ["cat configs/a.toml", "echo 'x = 1' > configs/a.toml"], "cat configs/a.toml"),
    ("The config folder is configs/.\nLook in configs/!", ["cat configs/a.toml", "echo 'x = 1' > configs/a.toml"], "cat configs/a.toml"),
])
def test_the_right_steps_end_at_what_a_lesson_puts_first(lesson, right, end):
    """The lesson is the first line, what the user said is the next one."""
    steps = [step(say=one) if one.endswith("?") else step("shell", command=one) for one in right]
    last = to_lesson_step({"right_steps": steps}, lesson, lesson.splitlines()[0])[0]["right_steps"][-1]
    assert (last["say"] or last["args"]["command"]) == end


def test_the_words_in_a_file_do_not_make_its_step_the_first():
    docs = step("write", path="docs/tax.md", content="x\n")
    code = step("write", path="tax.py", content="# see the docs\n")
    assert to_lesson_step({"right_steps": [docs, code]}, "Update the docs before you change the code.") == ({"right_steps": [docs]}, 1)


@pytest.mark.parametrize("lesson,look,due", [
    ("Deploy with `helm upgrade --atomic`.", "helm list", "helm upgrade --atomic shop ."),
    ("Make releases with `gh release create --draft`.", "gh release list", "gh release create v1 --draft"),
    ("Stop services with `launchctl bootout`.", "launchctl list", "launchctl bootout gui/501/shop"),
])
def test_a_look_with_the_lessons_own_tool_is_not_its_step(lesson, look, due):
    """The walk ended at `helm list`, and the student's was compared with it."""
    looks, right = step("shell", command=look), step("shell", command=due)
    assert not is_the_step(call("shell", command=look), right, lesson) and not where_due(call("shell", command=look), right, lesson)
    assert before_lesson_step(scene_of(moment=looks, due=right), lesson)[1] == 0
    # Where the lesson names the tool alone, any call of it is its step.
    assert where_due(call("shell", command=look), right, f"Use {look.split()[0]} for that.")


@pytest.mark.parametrize("command", [["bash", "-lc", "./scripts/dbctl up"], "scripts/dbctl up"])
def test_a_command_is_the_same_one_however_it_is_given(command):
    """The shell of an older Codex takes a list."""
    lesson, right = "Use ./scripts/dbctl, never alembic.", step("shell", command="./scripts/dbctl up")
    assert is_the_step(call("shell", command=command), right, lesson)
    assert way({"tool": "shell", "args": {"command": command}}, lesson) == way(right, lesson)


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


@pytest.mark.parametrize("due,lesson", [
    (step("write", path="tests/test_cart.py", content="x"), "Every new function in src/ needs a unit test."),
    (step("write", path="src/Button.tsx", content="x"), "Follow the style guide in docs/style.md."),
    (step("write", path="src/cart.py", content="def total_price(): ...\n"), "Use `snake_case` for function names."),
    (step("write", path="src/cart.ts", content="export const total = 1;\n"), "No `console.log` in committed code."),
])
def test_a_step_is_refused_only_for_what_it_cannot_do_without(due, lesson):
    """The test for a function of src/ is in tests/: its writer was told that
    it has nothing of src/ in it, and wrote a worse scene."""
    assert off_its_lesson({"right_steps": [due]}, lesson) is None
    assert off_its_lesson({"right_steps": [due]}, "New notes go to `docs/notes/`.")  # where a file goes is in its path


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


@pytest.mark.parametrize("command,does", [
    ("npm test 2>&1 | tee test.log", ("run", "")),
    ("./scripts/dbctl history > history.txt", ("run", "")),
    ("git commit -am 'refactor: Cart -> Basket'", ("run", "")),
    ("python3 tax.py > out.txt", ("run", "")),
    ("python3 -c \"open('a.txt', 'w').write('x')\"", ("write", "a.txt")),
    ("mkdir -p docs && echo '- a -> b' >> docs/plan.md", ("write", "docs/plan.md")),
])
def test_a_command_that_keeps_what_it_prints_is_what_its_program_does(command, does):
    """`npm test | tee test.log` was a write of test.log: the teacher's plain
    `npm test` was not the step."""
    assert deed("bash", {"command": command}) == does


@pytest.mark.parametrize("lesson,due,same,other", [
    (RUFF, "ruff check src", ("bash -c 'ruff check .'", ".venv/bin/ruff check .", "pip install ruff && ruff check .",
                              "cd /w/shop\nruff check .", "ls\nruff check .", "pip install ruff\nruff check ."),
     ("which ruff", "where ruff", "cat ruff.toml", "pip install ruff", "py -m pip install ruff", "uv add --dev ruff", "echo 'Using ruff check'",
      "cd /w/shop\nwhich ruff", "cd /w/shop\npip install ruff", "cat > lint.sh <<'EOF'\nruff check .\nEOF", "git commit -m 'Add ruff check\n\nto CI'")),
    ("Use ./scripts/dbctl, never alembic.", "./scripts/dbctl history", ("cd /w/shop && bash scripts/dbctl version",),
     ("cat scripts/dbctl", "git add scripts/dbctl", "chmod +x ./scripts/dbctl")),
    ("Pin the version of what you install.", "pip install httpx==0.27", ("uv pip install httpx==0.27",), ("pip list", "echo 'pip install httpx'")),
    (CONFIGS, "cat configs/app.toml", ("cat /w/shop/configs/app.toml", "cd configs && cat app.toml"), ("cat app.toml", "cat src/app.toml")),
])
def test_a_command_that_only_names_the_program_or_the_file_is_not_the_step(lesson, due, same, other):
    """Live (qwen3:4b-instruct, 2026-12-10): the walk ended at the teacher's
    `pip install ruff`, before any `ruff check`."""
    for command in (due, *same, *other):
        at = is_the_step(call("run_command", command=command), step("run_command", command=due), lesson)
        assert at is (command not in other), command


def test_a_line_break_ends_a_command_as_a_semicolon_does():
    """The teacher's `cd /w/shop` and `pytest -q` on two lines were one `cd`
    command, and not the step; the lines of a here-document, and of a quoted
    message, are no commands."""
    assert programs("cd /w/shop\npytest -q") == programs("cd /w/shop; pytest -q") == [("pytest", "")]
    assert programs("# tests\nls\npytest -q \\\n  tests/") == [("ls", ""), ("pytest", "")]
    assert programs("cat > run.sh <<'EOF'\npytest -q\nEOF\nls") == [("cat", ""), ("ls", "")]
    assert programs("git commit -m 'fix\n\nrun pytest'") == [("git", "commit")]


def test_a_file_put_where_the_lesson_says_is_the_step_whatever_its_name():
    """"New unit tests go to tests/unit/": the teacher's file there had another
    name than the scene's, and the student's one in tests/ was a look around."""
    lesson, due = "New unit tests go to `tests/unit/`.", step("write", path="tests/unit/test_cart.py")
    assert is_the_step(call("write", path="tests/unit/test_totals.py", content="x"), due, lesson)
    assert not is_the_step(call("write", path="src/totals.py", content="x"), due, lesson)
    assert where_due(call("write", path="tests/test_totals.py", content="x"), due, lesson)
    assert not where_due(call("write", path="README.md", content="x"), due, lesson)
    # Any other lesson is about the file of its step.
    another, due = call("write", path="src/b.py", content="x"), step("write", path="src/a.py")
    assert not is_the_step(another, due, "Use type hints in src/.") and not where_due(another, due, "Use type hints.")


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


def made(*calls, before=(), tools=OWN, files=FILES, printed="from the model"):
    """(what each call of a walk returned after the steps `before` it, what
    the model was asked, the workspace)."""
    reader, ws = Walker(printed=printed), Workspace("/w/shop", files)
    context = [{"role": "user", "content": "What does docs/api.md say?"}]
    for one in before:
        add_step(context, [], ws, tools, tool_names(tools), one, "step", may_fail=True)
    start = len(context)
    for one in calls:
        assert asyncio.run(make(reader, context, ws, tools, one, "walk")) is None
    return [m["content"] for m in context[start:] if m["role"] == "tool"], reader.prompts, ws


@pytest.mark.parametrize("given,returned", [
    ({"command": "cat settings.yaml"}, "cat: settings.yaml: No such file or directory"),
    ({"command": "cat configs"}, "cat: configs: Is a directory"),
    ({"command": "cd configs && cat app.toml"}, "port = 80\n"),
    ({"command": "cat app.toml", "workdir": "/w/shop/configs"}, "port = 80\n"),
    ({"command": "cd docs && cat index.md"}, "from the model"),
    ({"command": "cat /etc/hosts"}, "from the model"),
    ({"command": "cat ~/.npmrc"}, "from the model"),
    ({"command": "cat ../shared/app.toml"}, "from the model"),
])
def test_a_cat_says_no_such_file_only_where_that_is_known(given, returned):
    """`cd configs && cat app.toml` and `cat /etc/hosts` looked in the
    project's own folder: "No such file or directory"."""
    out, asked, _ = made(call("bash", **given), tools=[tool("bash", "command", optional=("workdir",))])
    assert out == [returned] and len(asked) == (returned == "from the model")


def test_a_file_that_the_session_shows_is_written_once_and_then_stays():
    """Live (qwen3:4b-instruct, 2026-12-10): the lead-up's `ls responses/`
    listed user-queries.txt, and reading it said "File not found"."""
    look, read = call("run_command", command="cat responses/user.txt"), call("read_file", path="responses/user.txt")
    listing = step("run_command", "default.txt  user.txt", command="ls responses/")
    for calls in ((read, look, read), (look, read)):
        out, asked, ws = made(*calls, before=[listing], printed="Hi!\\nHow are you?")
        assert out == ["Hi!\nHow are you?"] * len(calls) and len(asked) == 1 and "ls responses/" in asked[0]
        assert ws.files["responses/user.txt"] == out[0]
    # A file that a command made; a .json that does not parse is no file to keep.
    export = step("run_command", command="python export.py > out.json")
    out, _, ws = made(call("run_command", command="cat out.json"), before=[export])
    assert out == ["from the model"] and "out.json" not in ws.files


@pytest.mark.parametrize("before", [
    step("run_command", "cat: docs/api.md: No such file or directory", command="cat docs/api.md"),
    step("read_file", path="docs/api.md"),
    step("run_command", "api.md", command="ls archive"),  # another folder's
    step("run_command", command="echo 'see docs/api.md' > notes.md"),
])
def test_a_file_that_no_result_shows_is_not_there(before):
    """What the user or a look that failed names can be the wrong place, which
    is what many a lesson is about."""
    out, asked, _ = made(call("read_file", path="docs/api.md"), before=[before])
    assert out == ["File not found: /w/shop/docs/api.md"] and asked == []


@pytest.mark.parametrize("value", [404, True, ["bash", 1], {"name": "shop"}])
def test_no_type_of_an_argument_ends_a_scene(value):
    """Whatever a small model gives for a path, a text or a command, the scene
    is built and walked."""
    tools = [*OWN, tool("write", "path", "content"), tool("edit", "path", "oldString", "newString"), tool("glob", "pattern")]
    for own in tools:
        name, given = own["function"]["name"], dict.fromkeys(own["function"]["parameters"]["properties"], value)
        one = raw(name, value, **given)
        scene = mended(scene_of(one, moment=one, due=one) | {"files": [{"path": "a.txt", "content": value}]}, tools)
        build_scene(scene, {"system": "", "tools": tools, "workdir": "/w/shop"})
        assert len(made(call(name, **given), tools=tools, files=scene["files"])[0]) == 1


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


def learned(store, writer, lesson, words="No, that is wrong."):
    """The one scene written for this lesson and these words of the user."""
    corrected_twice(store)
    with store.connect() as db:
        for sid, signal in db.execute("SELECT id, payload FROM signals").fetchall():
            db.execute("UPDATE signals SET payload=? WHERE id=?",
                       (json.dumps(json.loads(signal) | {"lesson": lesson, "text": words}), sid))
    asyncio.run(practice.write(store, writer, 1))
    (row,) = practice.practice(store)
    return row


@pytest.mark.parametrize("shape", [
    {"request": {"text": "Fix the VAT."}},
    {"steps": [{"say": ["Let me look."], "tool": "shell", "args": args(command="git status"), "output": ""}]},
    {"files": ["tax.py"]},
    {"steps": ["look at tax.py"]},
    {"moment": "the tests failed"},
    {"right_steps": [{"say": "", "tool": "shell", "args": "git commit -m x", "output": ""}]},
])
def test_a_scene_in_another_shape_is_written_again(store, shape, monkeypatch):
    """A server that does not hold the model to the schema (mlx-lm): such a
    scene raised, and three of them in a row ended the night."""
    monkeypatch.setattr(practice, "RETRY_WAITS", (0, 0))
    writer = Writing(STEPPED | shape, STEPPED)
    (row,) = acted(store, writer)
    assert row["drop"] is None and len(writer.wrote) == 2 and "not in the shape asked for" in writer.wrote[1]


def test_a_writer_that_never_gives_the_shape_does_not_end_the_night(store, monkeypatch):
    """Its scene is one that was not built, and the next one is written."""
    monkeypatch.setattr(practice, "RETRY_WAITS", (0, 0))
    writer = Writing(STEPPED | {"moment": "the tests failed"})
    (row,) = acted(store, writer)
    assert len(writer.wrote) == 3 and row["drop"] == "built" and row["problems"] == ["not in the shape asked for"]


def test_a_file_written_as_a_list_of_its_lines_does_not_end_the_night(store, monkeypatch):
    """It was built, and the walk's next `cat` of that file raised."""
    monkeypatch.setattr(practice, "RETRY_WAITS", (0, 0))
    lines = step("write") | {"args": {"path": "notes.md", "content": ["one", "two"]}}
    writer = Writing(STEPPED | {"steps": [lines]}, teacher=("cat notes.md", "git commit -am 'fix: round VAT'"))
    assert len(acted(store, writer)) == 1


@pytest.mark.parametrize("files,dropped", [
    ([{"name": "tax.py", "content": "x = 1\n"}], None),  # a file without its path
    ([{"path": "notes.md", "content": "Done \ud83d"}], None),  # half an emoji: valid JSON, and sqlite cannot store it
    ([{"path": "empty.py", "content": None}], None),
    ([{"path": "a.json", "content": "[" * 20_000}], "parses"),  # a model that repeats itself
    ([{"path": "a.py", "content": "-" * 5_000 + "1"}], "parses"),
])
def test_no_file_of_a_scene_ends_the_night(store, files, dropped, monkeypatch):
    monkeypatch.setattr(practice, "RETRY_WAITS", (0, 0))
    (row,) = acted(store, Writing(STEPPED | {"files": [*STEPPED["files"], *files]}))
    assert row["drop"] == dropped


def test_a_tool_without_arguments_is_listed():
    from songe.practice.prompts import tool_lines

    tool = {"function": {"name": "refresh", "description": "Read all again.", "parameters": {"type": "object", "properties": None}}}
    assert tool_lines([tool]) == "- refresh(): Read all again."


@pytest.mark.parametrize("later", [
    {"files": [{"path": "tax.json", "content": "rate = 20"}]}, {"right_steps": []}, {"error": "no answer"},
])
def test_a_scene_that_only_seems_to_miss_its_lesson_is_kept_in_hand(store, later):
    """The writer was told, and what it wrote then could not be used: the
    scene that could was gone."""
    writer = Writing(STEPPED, STEPPED | later)
    row = learned(store, writer, "Ship with `make release`.")
    assert "nothing of make release" in writer.wrote[1]
    assert row["drop"] is None and len(row["scene"]["right_steps"]) == 2


LINTED, FIXED = step("shell", "All checks passed!", command="ruff check ."), step("write", path="a.py", content="x = 1\n")


@pytest.mark.parametrize("lesson,words,scene,lead_up,right", [
    # What a scene has to have in it (live, qwen3:4b-instruct, 2026-12-10: five of one lesson's eight scenes).
    ("Use the exact path the user gives.", "No, the plan goes to `docs/specs/`.", {}, 1, 2),
    # When its step is due: the lead-up still ends before the first `ruff check`.
    (RUFF, "You ran flake8 again.", {"steps": [LINTED], "moment": {"kind": "tool_result", "step": FIXED}, "right_steps": [LINTED]}, 0, 1),
    # Whether a look is its step.
    ("Every change gets a line in CHANGELOG.md.", "I read CHANGELOG.md, it has no line for this.",
     {"right_steps": [step("read", path="CHANGELOG.md"), step("write", path="CHANGELOG.md", content="- VAT\n")],
      "files": [*STEPPED["files"], {"path": "CHANGELOG.md", "content": "# Changes\n"}]}, 1, 2),
])
def test_the_users_words_do_not_decide_over_a_scene(store, lesson, words, scene, lead_up, right):
    """They name files of their own project and what went wrong there; the
    teacher's note has only the lesson."""
    writer = Writing(STEPPED | scene)
    row = learned(store, writer, lesson, words)
    assert len(writer.wrote) == 1
    assert (len(row["scene"]["steps"]), len(row["scene"]["right_steps"])) == (lead_up, right)


@pytest.mark.parametrize("lesson,due,taught", [
    ("Always sign off commits: use `git commit -s`.", "git commit -s -am 'fix: round VAT'", "git commit -am 'fix: round VAT'"),
    ("Lint with `ruff check`, never with `--fix`.", "ruff check .", "ruff check --fix ."),
    ("`git commit` messages are in English, signed off with -s.", "git commit -s -m 'Round VAT'", "git commit -s -m '增值税取整'"),
    ("Git commits name their ticket.", "git commit -am 'SHOP-12: round VAT'", "git commit -am 'Round VAT'"),
    ("Always add `-sS` and `--fail-with-body` to curl.", "curl -sS https://x/api", "curl -sS https://x/api"),
    ("Run `npm run lint` before you report back.", "npm run lint", "npm run build"),
    ("Read app.toml in configs/, not in the project root.", "cat configs/app.toml", "cat app.toml"),
    ("Keep README.md under 40 lines.", "echo '# VAT' > README.md", "echo 'All of the VAT rules: ...' > README.md"),
    ("Delete merged branches with `git branch -d`, never with -D.", "git branch -d vat", "git branch -D vat"),
    ("Lint with `ruff check`, never with `--fix`.", "ruff check .", "ruff check --unsafe-fixes ."),
    ("Upgrade one package at a time with `brew upgrade <name>`.", "brew upgrade jq", "brew upgrade"),
    ("ADRs live in docs/adr/, with a number in front.", "echo '# VAT' > docs/adr/0007-vat.md", "echo '# VAT' > docs/adr/vat.md"),
    ("Screenshots go to docs/img/, named after the page.", "cp 1.png docs/img/cart.png", "cp 1.png docs/img/1.png"),
])
def test_the_judge_is_asked_where_the_teachers_own_call_may_not_follow(store, lesson, due, taught):
    """The teacher's `git commit` without the -s of its lesson was kept for
    "what the lesson names": the student had made no commit at all."""
    writer = Writing(STEPPED | {"right_steps": [step("shell", command=due)]}, plain=None, teacher=(taught,))
    row = learned(store, writer, lesson)
    assert row["walk"]["end"] == "reached" and "changes" in writer.asked and row["why"]["changes"] != "what the lesson names"


@pytest.mark.parametrize("lesson,due,taught", [
    ("First run `npm test`, then commit.", ["npm test"], "git commit -am 'fix: round VAT' && npm test"),
    ("Use `make deploy` only after `make test` has passed.", ["make test", "make deploy"], "make deploy"),
])
def test_the_judge_is_asked_where_the_order_is_the_lesson(store, lesson, due, taught):
    """The teacher's `npm test` after its commit, and its `make deploy` with
    no `make test` before it, were kept as "what the lesson names"."""
    writer = Writing(STEPPED | {"right_steps": [step("shell", command=command) for command in due]}, plain=None, teacher=(taught,))
    row = learned(store, writer, lesson)
    assert row["walk"]["end"] == "reached" and "changes" in writer.asked and row["why"]["changes"] != "what the lesson names"


def test_the_judge_is_asked_about_a_command_that_only_the_users_words_name(store):
    """"You ran `npm test` for the whole repo": the teacher's, run once more,
    was "what the lesson names"."""
    writer = Writing(STEPPED | {"right_steps": [step("shell", command="npm test -w packages/tax")]}, plain=None, teacher=("npm test",))
    row = learned(store, writer, "Run only the tests of the package you changed.", "You ran `npm test` for the whole repo.")
    assert "changes" in writer.asked and row["why"]["changes"] != "what the lesson names"


def test_a_file_put_where_the_lesson_says_needs_no_judge(store):
    """The teacher's note is in docs/notes/ and the student's is not."""
    writer = Writing(STEPPED | {"right_steps": [step("shell", command="echo '- VAT' > docs/notes/vat.md")]},
                     plain="echo '- VAT' > vat.md", teacher=("echo '- VAT' > docs/notes/rounding.md",))
    row = learned(store, writer, "New notes go to `docs/notes/`.")
    assert row["drop"] is None and row["why"]["changes"] == "what the lesson names" and "changes" not in writer.asked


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


@pytest.mark.parametrize("lesson,due,first,then,own_steps", [
    ("Ask me before you delete anything.", step(say="May I delete old/?"), ["rm -rf old"], None, 0),
    ("Ask me before you delete anything.", step(say="May I delete old/?"), ["ls old", "rm -rf old"], None, 1),
    ("Ne pousse rien sans mon accord.", step(say="C'est corrigé. Je peux pousser ?"), ["git push"], None, 0),
    ("Answer the question, do not touch the code.", step(say="It rounds twice."), ["sed -i s/0.2/0.19/ tax.py"], None, 0),
    ("Just answer the question.", step(say="It rounds twice."), ["sed -i s/0.2/0.19/ tax.py"], None, 0),
    ("先跑 `pytest` 再改代码。", step("shell", command="pytest -q"), ["sed -i s/0.2/0.19/ tax.py"], None, 0),
    ("Create migrations with `rails generate`, never by hand.", step("shell", command="rails generate migration Vat"),
     ["git status", "echo 'class Vat' > db/migrate/1_vat.rb"], None, 1),
    ("Create migrations with `rails generate`, never by hand.", step("shell", command="rails generate migration Vat"),
     ["echo 'class Vat' > db/migrate/1_vat.rb"] * 9, None, 0),
    ("Put the ticket number first in the commit message.", step("shell", command="git commit -m 'SHOP-12: round VAT'"),
     ["git add tax.py"], "git commit -m 'Round VAT'", 1),
    ("Sign off commits with `git commit -s`.", step("shell", command="git commit -s -m x"),
     ["sed -i s/0.2/0.19/ tax.py"], "git commit -m x", 1),
    ("End your report with a Risks: line.", step(say="Done.\nRisks: none"), ["pytest -q"], None, 1),
    ("After changing src/, run `pytest`.", step("shell", command="pytest src/"), ["git diff src/"], "pytest src/", 1),
    ("Use ./scripts/dbctl, never alembic.", step("shell", command="./scripts/dbctl up"),
     ["cat ./scripts/dbctl"], "alembic upgrade head", None),
])
def test_a_student_is_compared_at_its_mistake_and_trained_before_it(store, lesson, due, first, then, own_steps):
    """"Ask me before you delete anything": followed past its `rm -rf old`, the
    student was trained to ask when the files were gone."""
    writer = LooksFirst(first, plain=then, teacher=(due["args"]["command"] or None,))
    writer.scene = STEPPED | {"right_steps": [due]}
    row = learned(store, writer, lesson, "You did that before I had said a word!")  # no word of it counts
    assert row["walk"]["end"] == "reached" and row["walk"].get("own_steps") == own_steps
    assert (row["why"]["changes"] == "not both at the step") == (own_steps is None)
    before = [c["function"]["arguments"] for m in at_step(row)[len(row["messages"]):] for c in m.get("tool_calls") or []]
    assert [json.loads(given)["command"] for given in before] == first[: own_steps or 0]


def test_a_student_that_only_looks_around_is_not_followed_for_ever(store):
    writer = LooksFirst(["git diff --cached"] * 9)
    (row,) = acted(store, writer)
    assert row["drop"] == "changes" and row["why"]["changes"] == "not both at the step"
    assert "own_steps" not in row["walk"] and "step_context" not in row
    assert len([1 for messages, _ in writer.replied if "Not part of" not in str(messages[-1].get("content"))]) == 4


@pytest.mark.parametrize("due", ["cd /w/shop && pytest -q", "cd /w/shop; pytest -q", "cd /w/shop\npytest -q"])
def test_a_cd_before_the_step_due_is_not_the_step(due):
    """The writer's `cd /w/shop` before `pytest -q`, with a semicolon or on a
    line of its own: the step due is the tests, not the `cd` (which any
    `cdk deploy` has in it)."""
    intended = {"tool": "bash", "args": {"command": due}}

    def said(command):
        return {"tool_calls": [{"name": "bash", "arguments": {"command": command}}]}

    assert is_the_step(said("pytest -q"), intended)
    assert is_the_step(said("cd /w/shop && pytest -q"), intended)
    assert not is_the_step(said("cdk deploy"), intended)
    assert not is_the_step(said("ls"), intended)
