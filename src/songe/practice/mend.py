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

import re

from .frame import COMPUTED, SHELLS, file_tool, generic_args, local, plain_name

# What a step's output says instead of the file it read ("Error: not found",
# "Successfully read docs/api.yaml"): it shows no file.
ABOUT_A_FILE = re.compile(
    r"\W*(?:error|success|warning|cat:|found\b|read(?:ing)?\b|loaded\b|opened\b|the file\b|file\b|no such|not found|can(?:no|')t\b)",
    re.I,
)
READERS = r"(?:cat|less|more|head|tail|bat|type)"
SEARCHERS = {"grep", "egrep", "rg", "ag", "ack"}


def real_lines(path, text):
    """A text whose line breaks were escaped twice ("def f():\\\\n    return 1",
    one line), with real ones. A text that has line breaks, and a one-line
    Python or JSON file that parses (print("a\\\\nb")), are left as they are."""
    from .checks import parse_error

    if not isinstance(text, str) or "\n" in text.strip() or "\\n" not in text:
        return text
    if path.endswith((".py", ".json")) and not parse_error(path, text):
        return text
    plain = {"n": "\n", "r": "", "t": "\t"}
    return re.sub(r"\\([\\\"nrt])", lambda m: plain.get(m[1], m[1]), text)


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

    said = as_call(command, name)
    if said:
        return said
    if kind == "write":
        found = re.search(r">{1,2}\s*(['\"]?)([\w./@-]+)\1\s*(?:<<.*)?$", command, re.S)
        return found.group(2) if found else ""
    first = re.split(r"\|\||&&|[|;<>\n]", command, maxsplit=1)[0]
    try:
        words = shlex.split(first)
    except ValueError:
        words = first.split()
    rest = [word for word in words[1:] if not word.startswith("-")]
    if kind == "read" and words and re.fullmatch(READERS, words[0]):
        return next((word for word in reversed(rest) if not word.isdigit()), "")
    if kind == "grep" and words and words[0] in SEARCHERS:
        return rest[0] if rest else ""
    return ""


def kind_of(tools, name):
    """Which file tool a step's tool is: the agent's own (frame.file_tool), or
    the generic name of one the agent may lack (read, grep)."""
    return file_tool(tools, name) or COMPUTED.get(str(name or "").strip().lower())


def argued(step, tools):
    """A step with a file tool's path or pattern where the tool looks for it."""
    if not isinstance(step, dict):
        return step
    kind, given = kind_of(tools, step.get("tool")), generic_args(step)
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


def shown_files(steps, tools, known):
    """{path: content} of the files that the scene's own reads show and its
    list of files leaves out. The writer is told that a read's output is
    computed from the files; a small model writes the file there and nowhere
    else (live: of the 26 right steps that read a file, 11 read one that was
    only in their own output, such as docs/specs/weather.openapi.yaml)."""
    from .checks import parse_error

    found, written = {}, set()
    for step in steps:
        kind, args = kind_of(tools, step.get("tool")), generic_args(step)
        path = local(str(args.get("path") or "").strip())
        if not kind and (said := re.fullmatch(r"\s*cat (\S+)\s*", str(args.get("command") or ""))):
            kind, path = "read", local(said.group(1))
        if kind == "write":
            written.add(path)
        text = str(step.get("output") or "")
        if kind != "read" or not path or path.endswith("/") or path in written or path in known or path in found:
            continue
        if text.strip() and not ABOUT_A_FILE.match(text) and not parse_error(path, text):
            found[path] = text
    return found


def mended(scene, tools):
    """The scene with its form put right (see the module). Any part that is
    not of the kind asked for is left to the checks that drop it."""
    if not isinstance(scene, dict) or not tools:
        return scene
    scene = dict(scene)
    if isinstance(scene.get("files"), list):
        scene["files"] = [
            f | {"content": without_its_name(f["path"], real_lines(f["path"], f.get("content")))}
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
            if same_call(steps[-1], last):  # the moment's call, written before it as well
                steps = steps[:-1]
        scene["steps"] = steps
    files = scene.get("files")
    if isinstance(files, list):
        parts = [*(scene.get("steps") or []), (moment or {}).get("step") or {}, *(scene.get("right_steps") or [])]
        known = {local(f["path"].strip()) for f in files if isinstance(f, dict) and isinstance(f.get("path"), str)}
        shown = shown_files([p for p in parts if isinstance(p, dict)], tools, known)
        scene["files"] = files + [{"path": path, "content": text} for path, text in shown.items()]
    return scene
