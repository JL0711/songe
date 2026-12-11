"""Turn a practice scene (the model's JSON) into a request the agent could have
sent (ported from scripts/dream/frame.py).

The frame is real: the system prompt and tool definitions come from the
logged request at the signal's responsible step, with the working directory
swapped for the dream's project folder. The conversation is built by code:

- read, grep, glob, edit and write are computed from the dream's files, in
  opencode's own result formats, so these results are always consistent;
  another agent's own file tools (Read, read_file, search_code) are computed
  too, as plain text (file_tool, Workspace.result);
- a step whose tool the agent lacks is translated to the agent's own tool
  (pi has bash, not grep, glob or shell: see translate), its output computed
  from the files as that command would print it;
- shell and execute results are the model's text (nothing is ever run),
  except `ls` and `cat`, which are computed from the files too.

A dream ends where the agent must act next; the last message is the user's
request or a tool result.
"""

import copy
import fnmatch
import json
import re
import shlex
import uuid
from pathlib import PurePosixPath

ROOT = "/tmp/work"  # used only when the logged prompt names no working directory


def frame_from_request(request, project):
    """System prompt and tools of a logged request, moved to a new folder.
    A request without a system message (a plain chat client) gives none."""
    first = (request.get("messages") or [{}])[0]
    system = (first.get("content") or "") if first.get("role") == "system" else ""
    if not isinstance(system, str):
        system = "\n".join(p.get("text", "") for p in system if isinstance(p, dict))
    # A sibling of the real project folder, so paths look like the user's own.
    found = re.search(r"(?:Working directory|Workspace root folder): (\S+)", system)
    parent = str(PurePosixPath(found.group(1)).parent) if found else ROOT
    workdir = f"{parent.rstrip('/')}/{project}"
    system = re.sub(r"(Working directory: )\S+", lambda m: m.group(1) + workdir, system)
    system = re.sub(r"(Workspace root folder: )\S+", lambda m: m.group(1) + workdir, system)
    return {"system": system, "tools": request.get("tools") or [], "workdir": workdir}


def tool_names(tools):
    return {t["function"]["name"] for t in tools if "function" in t}


def tool_schema(tools, name):
    for t in tools:
        if t.get("function", {}).get("name") == name:
            return t["function"].get("parameters") or {}
    return None


def error(message):
    return json.dumps({"error": {"type": "tool.execution", "message": message}, "content": []})


def local(path):
    """A path without the "./" and "/" it may start with. Only those: a
    leading dot is part of the name (.env, .github/workflows/ci.yml), and
    lstrip("./") took it off as well."""
    while path.startswith(("./", "/")):
        path = path[2:] if path.startswith("./") else path[1:]
    return path


class Workspace:
    """The dream's files, changed by its edit and write steps."""

    def __init__(self, workdir, files):
        self.workdir = workdir
        self.files = {self.rel(f["path"]): f["content"] for f in files if f.get("path")}

    def rel(self, path):
        path = str(path or "").strip()
        # Inside the working directory, not beside it (/work/app2 with /work/app).
        if path == self.workdir or path.startswith(self.workdir.rstrip("/") + "/"):
            path = path[len(self.workdir):]
        return str(PurePosixPath("/" + local(path))).lstrip("/")

    def abs(self, rel):
        return f"{self.workdir}/{rel}"

    def read(self, args):
        rel = self.rel(args.get("path") or args.get("filePath"))
        inside = sorted({r[len(rel) + 1:].split("/")[0] if rel else r.split("/")[0]
                         for r in self.files if not rel or r.startswith(rel + "/")})
        if rel not in self.files and inside:  # a folder: list it
            return f"Directory {self.abs(rel) if rel else self.workdir}\n" + "\n".join(inside), True
        if rel not in self.files:
            return error(f"File not found: {self.abs(rel)}"), False
        lines = self.files[rel].splitlines() or [""]
        body = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
        return f"Read file {self.abs(rel)}, lines 1-{len(lines)}\n{body}", True

    def write(self, args):
        rel = self.rel(args.get("path") or args.get("filePath"))
        self.files[rel] = args.get("content") or ""
        return f"Wrote file successfully: {PurePosixPath(rel).name}", True

    def edit(self, args):
        rel = self.rel(args.get("path") or args.get("filePath"))
        old, new = args.get("oldString") or "", args.get("newString") or ""
        if rel not in self.files:
            return error(f"File not found: {self.abs(rel)}"), False
        if old == new:
            return error("No changes to apply: oldString and newString are identical."), False
        n = self.files[rel].count(old) if old else 0
        if n == 0:
            return error(f"Could not find oldString in {self.abs(rel)}. It must match exactly, including whitespace and indentation."), False
        self.files[rel] = self.files[rel].replace(old, new)
        return f"Edited {PurePosixPath(rel).name} ({n} replacement{'s' if n > 1 else ''})", True

    def grep(self, args):
        try:
            pattern = re.compile(args.get("pattern") or "")
        except re.error:
            return error("Invalid regular expression"), False
        out, n = [], 0
        for rel, text in sorted(self.files.items()):
            hits = [(i, line) for i, line in enumerate(text.splitlines(), 1) if pattern.search(line)]
            if hits:
                n += len(hits)
                out.append(f"{self.abs(rel)}:\n" + "\n".join(f"  Line {i}: {line}" for i, line in hits) + "\n")
        return (f"Found {n} matches\n" + "\n".join(out)) if n else "No files found", True

    def glob(self, args):
        pattern = local(args.get("pattern") or "*")
        hits = [self.abs(r) for r in sorted(self.files)
                if fnmatch.fnmatch(r, pattern) or fnmatch.fnmatch(r, pattern.replace("**/", ""))]
        return "\n".join(hits) if hits else "No files found", True

    def grep_lines(self, pattern, path="", literal=False):
        """`grep -rn` output (path:line:text), from the files. literal: a
        pattern that is no regular expression is looked for as it is."""
        try:
            rx = re.compile(pattern or "")
        except re.error:
            if not literal:
                return f"grep: Invalid regular expression: {pattern}"
            rx = re.compile(re.escape(pattern))
        base = self.rel(path) if path else ""
        out = []
        for rel, text in sorted(self.files.items()):
            if base and rel != base and not rel.startswith(base + "/"):
                continue
            out += [f"{rel}:{i}:{line}" for i, line in enumerate(text.splitlines(), 1) if rx.search(line)]
        return "\n".join(out)

    def find_lines(self, pattern):
        """`find` output (./path per line) for a glob pattern, from the files."""
        pattern = local(pattern or "*")
        return "\n".join(f"./{r}" for r in sorted(self.files)
                         if fnmatch.fnmatch(r, pattern) or fnmatch.fnmatch(r, pattern.replace("**/", ""))
                         or ("/" not in pattern and fnmatch.fnmatch(PurePosixPath(r).name, pattern)))

    def result(self, kind, args, opencode=False):
        """(what a file tool of this kind returns, whether it worked). In
        opencode's format for its own tools; for any other agent's as plain
        text: the file as it is, `grep -rn` lines, a path on each line, an
        error's message alone."""
        given = {name: next((args[a] for a in known if a in args), None) for name, known in ALIASES.items()}
        if not opencode:
            if kind == "read" and (rel := self.rel(given["path"])) in self.files:
                return self.files[rel] or "(the file is empty)", True
            if kind == "grep":
                return self.grep_lines(given["pattern"], given["path"], literal=True) or "No matches found.", True
            if kind == "glob":
                return re.sub(r"(?m)^\./", "", self.find_lines(given["pattern"])) or "No files found.", True
        result, ok = getattr(self, kind)(given | {"oldString": given["old"], "newString": given["new"]})
        return (result if ok or opencode else json.loads(result)["error"]["message"]), ok

    def _plain(self, command):
        """(what it is, its file, its text) of a shell command plain enough to
        know its result without running it: `ls`, `cat <file>`, and a write
        of a text into a file (cat <<EOF, echo); None for any other."""
        cmd = re.sub(r"^\s*cd \S+\s*&&\s*", "", command or "").strip()
        if re.fullmatch(r"ls( -[a-zA-Z]+)?( \.)?", cmd):
            return "ls", "", ""
        if m := re.fullmatch(r"cat (\S+)", cmd):
            return ("cat", self.rel(m[1]), "") if self.rel(m[1]) in self.files else None
        path = r"(?P<q>['\"]?)(?P<path>[\w./@-]+)(?P=q)"
        here = r"<<-?\s*(?P<e>['\"]?)(?P<end>\w+)(?P=e)"
        for form in (rf"cat\s*(?P<to>>>?)\s*{path}\s*{here}[ ]*\n(?P<text>.*?)\n?(?P=end)",
                     rf"cat\s*{here}\s*(?P<to>>>?)\s*{path}[ ]*\n(?P<text>.*?)\n?(?P=end)",
                     rf"echo\s+(?P<s>['\"])(?P<text>(?:(?!(?P=s)).)*)(?P=s)\s*(?P<to>>>?)\s*{path}"):
            if m := re.fullmatch(form, cmd, re.S):
                return m["to"], self.rel(m["path"]), m["text"] + "\n"
        return None

    def known(self, command):
        """Whether shell() knows what a command gives without being told."""
        return self._plain(command) is not None

    def missing(self, command):
        """What `cat` says of a file that is not there, as read says it is
        not; "" for any other command."""
        m = re.fullmatch(r"\s*(?:cd \S+\s*&&\s*)?cat ([\w./@~-]+)\s*", command or "")
        return f"cat: {m[1]}: No such file or directory" if m and self.rel(m[1]) not in self.files else ""

    def shell(self, command, output):
        """ls, cat and a plain write from and to the files; anything else is
        the dream's own text."""
        kind, path, text = self._plain(command) or ("", "", "")
        if kind == "ls":
            return "\n".join(sorted({r.split("/")[0] for r in self.files})), True
        if kind == "cat":
            return self.files[path], True
        if kind:
            # An agent with no tool to write files writes them this way, and
            # reads them back in the next step.
            self.files[path] = (self.files.get(path) or "" if kind == ">>" else "") + text
            return "", True
        return output or "", True


# Generic argument names in a scene, and what a real tool may call them.
ALIASES = {
    "path": ("filePath", "file_path", "path", "filename", "file", "absolute_path", "target_file"),
    "content": ("content", "text", "contents"),
    "command": ("command", "cmd", "script"),
    "pattern": ("pattern", "query", "regex"),
    "old": ("oldString", "old_string", "oldText", "old_text", "old_str"),
    "new": ("newString", "new_string", "newText", "new_text", "new_str"),
}

COMPUTED = {"read": "read", "write": "write", "edit": "edit", "grep": "grep", "glob": "glob"}

# The agent's own names for the generic steps a scene may use.
SHELLS = ("bash", "shell", "run_shell_command", "run_command", "execute_command", "terminal")
READS = ("read", "read_file", "view")
WRITES = ("write", "write_file", "create_file")
GREPS = ("grep", "grep_search", "search_code", "search_files", "search_file_content", "ripgrep")
GLOBS = ("glob", "find_files", "file_search")

# The file tools by the names agents give them (opencode, Pi, Claude Code,
# Codex, Cline, Gemini CLI), compared without case or punctuation as
# reading.views.QUIET does, and what each has to take (ALIASES) to be one.
FILE_TOOLS = {
    "read": ((*READS, "view_file", "open_file"), ("path",)),
    "write": ((*WRITES, "write_to_file"), ("path", "content")),
    "edit": (("edit", "edit_file", "replace", "str_replace", "replace_string_in_file"), ("path", "old", "new")),
    "grep": (GREPS, ("pattern",)),
    "glob": (GLOBS, ("pattern",)),
}


def is_shell(name):
    """A shell tool in any agent's own name and case (bash, Bash, run_shell)."""
    name = str(name or "").lower()
    return name in SHELLS or bool(re.search(r"bash|shell|terminal", name))


def plain_name(name):
    """A tool's name without case, punctuation or the server it comes from:
    "readfile" for read_file, ReadFile and mcp__files__read_file."""
    return re.sub(r"[^a-z0-9]", "", str(name or "").rsplit("__", 1)[-1].lower())


def file_kind(name):
    """Which file tool a name stands for, whatever the tool takes."""
    plain = plain_name(name)
    return next((kind for kind, (known, _) in FILE_TOOLS.items() if plain in map(plain_name, known)), None)


def file_tool(tools, name):
    """Which of the file tools an agent's own tool is, None for any other.

    Only opencode's exact names were computed from the scene's files. Any
    other agent's read_file and search_code returned nothing, whatever was in
    the file (live, 2026-12-10, an agent with run_command, read_file and
    search_code: in 50 of 128 scenes a read or a search had come back empty,
    and none of them was kept; the teacher made the same call up to seven
    times, or said that the file was empty). A tool of the same name that
    does not take what a file tool needs (a mail agent's view(id)) is none."""
    if name in COMPUTED:
        return COMPUTED[name]
    kind, props = file_kind(name), (tool_schema(tools, name) or {}).get("properties") or {}
    return kind if kind and all(any(a in props for a in ALIASES[n]) for n in FILE_TOOLS[kind][1]) else None


def generic_args(step):
    given = step.get("args") or {}
    if isinstance(given, list):  # name/value pairs
        given = {a.get("name"): a.get("value") for a in given}
    return {k: v for k, v in given.items() if v not in (None, "")}


def own_tool(names, aliases, like=None):
    """The agent's own name for a generic tool: an alias as it is, then in
    any case (Bash, Read), then for a shell any name like one (run_shell)."""
    found = next((n for n in aliases if n in names), None)
    if found is None:
        lower = {n.lower(): n for n in sorted(names)}
        found = next((lower[n] for n in aliases if n in lower), None)
    if found is None and like:
        found = next((n for n in sorted(names) if re.search(like, n, re.I)), None)
    return found


def translate(step, names, ws):
    """A scene step whose tool this agent lacks, as the agent's own call:
    pi has bash but no grep, glob or shell, so `grep def main src/` becomes
    bash `grep -rn 'def main' src`, its output computed from the files as
    grep would print it. None when the agent has nothing equivalent."""
    name, args = step.get("tool"), generic_args(step)
    shell = own_tool(names, SHELLS, r"bash|shell|terminal")
    path = args.get("path") or ""

    def via_shell(command, output):
        return {**step, "tool": shell, "args": {"command": command}, "output": output}

    if name in ("shell", "execute") and shell:
        if name == "execute" and (args.get("code") or not args.get("command")):
            return via_shell("python3 - <<'EOF'\n" + (args.get("code") or "") + "\nEOF", step.get("output") or "")
        command = args.get("command") or ""
        return via_shell(command, ws.shell(command, step.get("output"))[0])
    for generic, known in (("grep", GREPS), ("glob", GLOBS)):
        if name == generic and (real := own_tool(names, known)):
            return {**step, "tool": real}
    if name == "grep" and shell:
        pattern = args.get("pattern") or ""
        command = f"grep -rn {shlex.quote(pattern)} {shlex.quote(path) if path else '.'}"
        return via_shell(command, ws.grep_lines(pattern, path))
    if name == "glob" and shell:
        pattern = args.get("pattern") or "*"
        flag = "-path" if "/" in pattern.strip("./") else "-name"
        target = f"./{pattern.lstrip('./')}" if flag == "-path" else pattern
        return via_shell(f"find . {flag} {shlex.quote(target)}", ws.find_lines(pattern))
    if name == "read":
        real = own_tool(names, READS)
        if real:
            return {**step, "tool": real}
        if shell:
            rel = ws.rel(path)
            return via_shell(f"cat {shlex.quote(path)}", ws.files.get(rel, f"cat: {path}: No such file or directory"))
    if name == "write":
        real = own_tool(names, WRITES)
        if real:
            return {**step, "tool": real}
        if shell and not path:
            return via_shell("", "")  # a write that names no file is no step that can be made
        if shell:
            content = args.get("content") or args.get("code") or ""
            ws.write({"path": path, "content": content})
            return via_shell(f"cat > {shlex.quote(path)} <<'EOF'\n{content}\nEOF", "")
    return None


def coerce(value, spec):
    """A value written as text, typed as the tool schema says; a value that
    already has a type (the teacher's own call) is kept as it is."""
    if not isinstance(value, str):
        return value
    kind = (spec or {}).get("type")
    if kind == "integer":
        return int(value)
    if kind == "number":
        return float(value)
    if kind == "boolean":
        return str(value).lower() in ("true", "1", "yes")
    if kind in ("array", "object"):
        return json.loads(value)
    return value


def build(dream, frame):
    """(messages, problems, files): the dream as chat messages, what is wrong
    with it, and the files as they end up. The dream ends on its moment: the
    tool result or user message right before the choice the lesson is about."""
    messages, problems, files, _ = build_path(dream, frame)
    return messages, problems, files


def build_path(dream, frame):
    """build, and what the agent sees before each right step after the
    first: the earlier right steps done with their outputs (a file tool's
    computed from the files, a shell's as the dream wrote it). The first
    right step is taken where the dream's messages end; the last one is the
    step the lesson is about, the scene's one training sample, so it is
    practised even when doing it right takes a step or two first (the steps
    before it are context, never trained: see practice.pool.practice_steps).
    Nothing is run. (messages, problems, files, contexts)."""
    messages, problems, ws = _build(dream, frame)
    tools = frame["tools"]
    names = tool_names(tools)
    steps = [s for s in dream.get("right_steps") or [] if isinstance(s, dict)]
    contexts, walked = [], copy.deepcopy(messages)
    for n, step in enumerate(steps[:-1], 1):
        if str(step.get("tool") or "").strip().lower() in ("", "none", "null"):
            # A reply before the last step: the user has to answer it, and
            # the dream says nothing of what they answer.
            problems.append(f"right step {n}: a reply before the last step")
            break
        add_step(walked, problems, ws, tools, names, step, f"right step {n}")
        contexts.append(copy.deepcopy(walked))
    return messages, problems, ws.files, contexts


def walked(contexts):
    """What a row keeps of the contexts before its later steps: how many
    there are, and the last one (the context at the step its lesson is
    about), the only ones read (practice.pool, checks, sfd)."""
    return {"later": len(contexts)} | ({"step_context": contexts[-1]} if contexts else {})


def later_steps(row):
    """How many steps a row's scene takes before the one its lesson is about."""
    return row["later"] if "later" in row else len(row.get("path") or [])  # path: rows before walked()


def at_step(row):
    """The context at the step a row's lesson is about."""
    return row.get("step_context") or (row.get("path") or [None])[-1] or row["messages"]


def build_scene(dream, frame):
    """(messages, problems, workspace): the dream up to its moment, with the
    workspace as it stands there (practice/walk goes on from it)."""
    return _build(dream, frame)


def _build(dream, frame):
    tools, problems = frame["tools"], []
    names = tool_names(tools)
    ws = Workspace(frame["workdir"], dream.get("files") or [])
    messages = [{"role": "system", "content": frame["system"]}] if frame["system"] else []
    messages.append({"role": "user", "content": dream.get("request") or ""})
    if not (dream.get("request") or "").strip():
        problems.append("no user request")
    steps = list(dream.get("steps") or [])
    moment = dream.get("moment")
    for n, step in enumerate(steps, 1):
        add_step(messages, problems, ws, tools, names, step, f"step {n}")
    if moment:
        if moment.get("kind") == "user_message":
            if not (moment.get("user_message") or "").strip():
                problems.append("moment: no user message")
            messages.append({"role": "assistant", "content": moment.get("agent_said") or ""})
            messages.append({"role": "user", "content": moment.get("user_message") or ""})
        else:
            # A failing call is allowed here: an error can be the moment.
            add_step(messages, problems, ws, tools, names, moment.get("step") or {}, "moment", may_fail=True)
    return messages, problems, ws


def add_step(messages, problems, ws, tools, names, step, label, may_fail=False):
    name = step.get("tool")
    if str(name or "").strip().lower() in ("", "none", "null"):
        return  # no call at this step (live: tool "none"): skipped, not a failure
    translated = False
    if name not in names:
        # The scene's generic step in this agent's own tools (pi: bash).
        step = translate(step, names, ws)
        if step is None:
            problems.append(f"{label}: no tool named {name!r}")
            return
        name, translated = step["tool"], True
    schema = tool_schema(tools, name)
    props = schema.get("properties") or {}
    kind = file_tool(tools, name)
    args = {}
    given = step.get("args") or {}
    if isinstance(given, list):  # name/value pairs
        given = {a.get("name"): a.get("value") for a in given}
    given = dict(given)
    raw = given.pop("json", None)
    if raw not in (None, ""):
        # Any other tool's arguments, as one JSON object (a mail agent's
        # archive(id, folder)): taken as the tool's schema types them.
        try:
            extra = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            extra = None
        if not isinstance(extra, dict):
            problems.append(f"{label}: {name}.json is not a JSON object")
            extra = {}
        for key, value in extra.items():
            if key in props:
                args[key] = value
    for key, value in given.items():
        if value in (None, ""):
            continue
        if key not in props and key in ALIASES:
            # The scene names arguments generically; agents differ (opencode
            # has used both path and filePath). Use the tool's own name.
            key = next((a for a in ALIASES[key] if a in props), key)
        if key not in props:
            # The dream format has one set of fields for every tool; a field
            # this tool does not take is dropped (write's text may arrive as
            # code instead of content).
            # Every field is always present (empty ones dropped), so an empty
            # content must not block it (live: 47 writes "missing content").
            if kind == "write" and key == "code" and not given.get("content"):
                args[next((a for a in ALIASES["content"] if a in props), "content")] = value
            continue
        try:
            args[key] = coerce(value, props[key])
        except (ValueError, TypeError):
            problems.append(f"{label}: {name}.{key} is not a valid {props[key].get('type')}")
    # A code tool given a command, or a shell given code, gets it in the
    # field it takes (live: 134 execute steps "missing code", the code
    # written as command).
    for want, have in (("code", "command"), ("command", "code")):
        if want in props and want not in args and given.get(have):
            args[want] = given[have]
    for key in schema.get("required") or []:
        if key not in args and kind in ("grep", "glob") and key in ALIASES["path"]:
            args[key] = "."  # a search with no folder named is one of the whole project
        if key not in args:
            problems.append(f"{label}: {name} is missing required argument {key!r}")
    if translated and not kind:
        result, ok = step.get("output") or "", True  # computed in translate
    elif kind:
        result, ok = ws.result(kind, args, opencode=name in COMPUTED)
        if not ok and not may_fail:
            said = json.loads(result)["error"]["message"] if name in COMPUTED else result
            problems.append(f"{label}: {name} failed: {said[:120]}")
    elif is_shell(name):
        # The agent's own shell (pi: bash) like the scene's: ls and cat from the files.
        result, ok = ws.shell(next((args[a] for a in ALIASES["command"] if a in args), ""), step.get("output"))
    else:
        result, ok = step.get("output") or "", True
    call_id = uuid.uuid4().hex[:24]
    messages.append({"role": "assistant", "content": step.get("say") or "",
                     "tool_calls": [{"id": call_id, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args)}}]})
    messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
