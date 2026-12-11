"""What a small model gets wrong in the form of an agent's practice scene, put
right before the scene is built (practice.store.write_one).

The writer is asked for a scene in a fixed shape (practice.prompts). A 4B
model says what the scene needs and puts it in the wrong place: a file with
its line breaks escaped twice, the path of a read in a `cat` command, the same
call as the last step and again as the moment. Live (qwen3:4b-instruct,
2026-12-10, an agent with run_command, read_file and search_code): of 128
scenes about five rules for tools 18 did not build and 29 held a file that
does not parse.

Only the form is changed. Nothing is made up that the scene does not say, and
a scene that still does not build or parse is dropped as before.
"""

import json
import re

from .frame import (
    ALIASES,
    COMPUTED,
    SHELLS,
    Workspace,
    as_text,
    computed,
    generic_args,
    is_shell,
    plain_name,
    shell_command,
    slashed,
)

# What a step's output says instead of the file it read ("Error: not found",
# "Successfully read docs/api.yaml"): it shows no file.
ABOUT_A_FILE = re.compile(
    r"\W*(?:error|success|warning|cat:|found\b|read(?:ing)?\b|loaded\b|opened\b|the file\b|file\b|no such|not found|can(?:no|')t\b)",
    re.I,
)
READERS = r"(?:cat|less|more|head|tail|bat|type)"

# The places where a \n belongs to the text: in quotes ("a\nb"), in a regular
# expression (/\n+/, \r?\n), in a Windows path (C:\Users\nina). Last any other
# escape, which real_lines undoes. Three quotes are passed over: there are
# lines between them.
START = r"(?:(?<!\w)|(?<=\\[nrt]))"  # where a word starts, also right after an escaped line break
ESCAPES = re.compile(
    r"\"\"\"|'''|```"
    rf"|{START}[bfruBFRU]{{0,2}}(?P<quote>[\"'`])(?:(?!(?P=quote))[^\\]|\\.)*(?P=quote)(?!\w)"
    r"|(?<=[(= ])/(?:[^/\\\s]|\\.)+/(?=[gimsuy]*[,;).])|\\r\?\\n"
    rf"|(?:{START}[A-Za-z]:|(?<![\w.])\.\.?)(?:\\(?![nrt]\b)\.?[\w@-]+){{2,}}(?:\.\w+)*"
    r"|\\['`]|\\(?P<escaped>[\\\"nrt])"
)


def real_lines(path, text):
    """A text whose line breaks were escaped twice ("def f():\\\\n    return 1",
    one line), with real ones. A text that has line breaks, and a one-line
    Python or JSON file that parses (print("a\\\\nb")), are left as they are,
    and so is a \\\\n that is no line break (ESCAPES): text.split("\\\\n") became
    a string that does not end, and `pwd` printed C:\\\\Users and ina\\\\shop."""
    from .checks import parse_error

    if not isinstance(text, str) or "\n" in text.strip() or "\\n" not in text:
        return text
    if path.endswith((".py", ".json")) and not parse_error(path, text):
        return text
    plain = {"n": "\n", "r": "", "t": "\t"}

    def put(m):
        if m["escaped"]:
            return plain.get(m["escaped"], m["escaped"])
        # In a text that was escaped twice, 'a\nb' came as 'a\\nb' (and "a\nb"
        # as \"a\\nb\", which is no text in quotes).
        return re.sub(r'\\([\\"])', r"\1", m[0]) if m["quote"] in ("'", "`") else m[0]

    twice = any(m["escaped"] in ("n", '"') for m in ESCAPES.finditer(text))
    return ESCAPES.sub(put, text) if twice else text


def without_its_name(path, text):
    """A file's content without its own name as the first line. In a JSON file
    also as a comment ("# config.json"), which no JSON file can have."""
    if not isinstance(text, str) or "\n" not in text:
        return text
    first, rest = text.split("\n", 1)
    said = first.strip()
    if path.endswith(".json"):
        said = said.strip("#/*<!-> \t")
    return rest if said.strip("`") in (path, path.rsplit("/", 1)[-1]) else text


def as_call(command, name):
    """The argument of a call written as a command: `search_code("FF_ sync")`
    and `search_code FF_ sync` are both "FF_ sync"."""
    found = re.match(
        rf"\s*{re.escape(str(name))}\b\s*\(?\s*(?:\w+\s*=\s*(?=['\"]))?(.*?)\s*\)?\s*;?\s*$", command, re.S
    )
    return found.group(1).strip("'\"` ") if found else ""


def argument(kind, command, name):
    """What a file tool was to be given, from a step that wrote it as a
    command: the path of `cat docs/api.yaml`, the text of `grep -rn FF_ src`,
    the file that `echo ... > app.js` writes. "" when the command says none."""
    import shlex

    from .walk import LOOKING_FOR

    if kind == "grep" and (found := LOOKING_FOR.match(command)):  # also for a tool that is named grep
        return found[1].strip("'\"")
    said = as_call(command, name)
    if said:
        return said
    if kind == "write":
        found = re.search(r">{1,2}\s*(['\"]?)([\w./\\@-]+)\1\s*(?:<<.*)?$", command, re.S)
        return found.group(2) if found else ""
    first = re.split(r"\|\||&&|[|;<>\n]", command, maxsplit=1)[0]
    if kind == "read":
        first = slashed(first)  # shlex takes the \ out of `cat configs\app.toml`
    try:
        words = shlex.split(first)
    except ValueError:
        words = first.split()
    rest = [word for word in words[1:] if not word.startswith("-")]
    if kind == "read" and words and re.fullmatch(READERS, words[0]):
        return next((word for word in reversed(rest) if not word.isdigit()), "")
    return ""


def kind_of(tools, name):
    """Which file tool a step's tool is: the agent's own (frame.computed), or
    the generic name of one the agent may lack (read, grep)."""
    return computed(tools, name) or COMPUTED.get(str(name or "").strip().lower())


def spelled(given):
    """A file tool's or a shell's arguments in the scene's own fields, where
    they came under the tool's own names (filePath, query, cmd) or as one JSON
    object in `json`: not every server holds the model to the schema, and such
    a step was dropped as one that names nothing."""
    try:
        inside = json.loads(given["json"]) if isinstance(given.get("json"), str) else given.get("json")
    except (ValueError, RecursionError):
        inside = None
    if isinstance(inside, dict):
        given = inside | {key: value for key, value in given.items() if key != "json"}
    for name, own in ALIASES.items():
        said = next((key for key in own if given.get(key) not in (None, "")), None)
        if said and given.get(name) in (None, ""):
            given[name] = given.pop(said)
    return generic_args({"args": given})


def argued(step, tools):
    """A step with a file tool's path or pattern where the tool looks for it."""
    if not isinstance(step, dict):
        return step
    kind, given = kind_of(tools, step.get("tool")), generic_args(step)
    if kind or is_shell(step.get("tool")) or step.get("tool") == "execute":
        given = spelled(given)
    need = {"read": "path", "write": "path", "grep": "pattern"}.get(kind)
    out = {**step, "args": given}
    if isinstance(step.get("output"), str):
        out["output"] = real_lines("", step["output"])
    for field in ("content", "code"):
        if kind == "write" and given.get(field):
            given[field] = without_its_name(given.get("path") or "", real_lines(given.get("path") or "", given[field]))
    if not need or given.get(need) or given.get("json") not in (None, "", "{}", {}):
        return out
    if found := argument(kind, str(given.pop("command", None) or ""), step["tool"]):
        given[need] = found
    return out


def same_call(a, b):
    """Whether two steps are one and the same call."""
    return a.get("tool") == b.get("tool") and generic_args(a) == generic_args(b)


def nothing(step, tools):
    """Whether a step of the lead-up cannot be made: a read that names no
    file, a shell with no command (live: read_file with only "I will check the
    configuration file" to say, or with the text of the file). The scene goes
    without it."""
    tool, given = step.get("tool"), generic_args(step)
    if given.get("json") not in (None, "{}", {}):
        return False
    if kind := kind_of(tools, tool):
        return not given.get({"grep": "pattern", "glob": "pattern"}.get(kind, "path"))
    return plain_name(tool) in map(plain_name, SHELLS) and not (given.get("command") or given.get("code"))


def shown_files(steps, tools, files):
    """{path: content} of the files that the scene's own reads show and its
    list of files leaves out. The writer is told that a read's output is
    computed from the files; a small model writes the file there and nowhere
    else (live: of the 26 right steps that read a file, 11 read one that was
    only in their own output, such as docs/specs/weather.openapi.yaml).

    None that the scene writes itself before (`echo ... >> .env`, then `cat
    .env`: the line was in it twice), and none that two `cat` show with
    another text each (after a `sed -i` both showed the first one): those
    stay as the scene has them. A read tool needs the file."""
    from .checks import parse_error

    ws, looks, needed = Workspace("", files), {}, set()
    for step in steps:
        kind, args = kind_of(tools, step.get("tool")), generic_args(step)
        command = "" if kind else shell_command(args)
        path = slashed(args.get("path") if kind == "read" else ws.cat(command))
        if kind == "write":
            ws.write(args)
        ws.shell(command, "")  # what the command writes
        if path and not path.endswith("/") and ws.rel(path) not in ws.files:
            looks.setdefault(ws.rel(path), []).append(as_text(step.get("output")) or "")
            needed |= {ws.rel(path)} if kind else set()
    found = {}
    for path, texts in looks.items():
        shown = [t for t in texts if t.strip() and not ABOUT_A_FILE.match(t) and not parse_error(path, t)]
        if shown and (path in needed or len({t.strip() for t in texts} - {""}) == 1):
            found[path] = shown[0]
    return found


def mended(scene, tools):
    """The scene with its form put right (see the module). Any part that is
    not of the kind asked for is left to the checks that drop it."""
    if not isinstance(scene, dict) or not tools:
        return scene
    scene = dict(scene)
    if isinstance(scene.get("files"), list):
        scene["files"] = [
            f | {"content": without_its_name(f["path"], real_lines(f["path"], as_text(f.get("content"), f["path"]) or ""))}
            if isinstance(f, dict) and isinstance(f.get("path"), str) else f
            for f in scene["files"]
        ]
    for part in ("steps", "right_steps"):
        if isinstance(scene.get(part), list):
            scene[part] = [argued(step, tools) for step in scene[part]]
    moment = scene.get("moment")
    if isinstance(moment, dict) and isinstance(moment.get("step"), dict):
        scene["moment"] = moment = moment | {"step": argued(moment["step"], tools)}
    steps = scene.get("steps")
    if isinstance(steps, list) and all(isinstance(step, dict) for step in steps):
        steps = [step for step in steps if not nothing(step, tools)]
        if isinstance(moment, dict) and moment.get("kind") == "tool_result" and steps:
            last = moment.get("step") or {}
            said = [(as_text(one.get("output")) or "").strip() for one in (steps[-1], last)]
            # The moment's call, written before it as well; not one that was made
            # again and returned something else (a server that is up by then).
            if same_call(steps[-1], last) and (kind_of(tools, last.get("tool")) or said[0] in ("", said[1])):
                steps = steps[:-1]
        scene["steps"] = steps
    files = scene.get("files")
    if isinstance(files, list):
        parts = [*(scene.get("steps") or []), (moment or {}).get("step") or {}, *(scene.get("right_steps") or [])]
        known = [f for f in files if isinstance(f, dict) and isinstance(f.get("path"), str)]
        shown = shown_files([p for p in parts if isinstance(p, dict)], tools, known)
        scene["files"] = files + [{"path": path, "content": text} for path, text in shown.items()]
    return scene
