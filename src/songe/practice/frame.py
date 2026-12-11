"""Turn a practice scene (the model's JSON) into a request the agent could have
sent (ported from scripts/dream/frame.py).

The frame is real: the system prompt and tool definitions come from the
logged request at the signal's responsible step, with the working directory
swapped for the dream's project folder. The conversation is built by code:

- read, grep, glob, edit and write are computed from the dream's files, in
  opencode's own result formats, so these results are always consistent;
  another agent's own file tools (Read, read_file, search_code) are computed
  too, as plain text (computed, Workspace.result);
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
from itertools import islice
from pathlib import PurePosixPath

from .prompts import has_files

ROOT = "/tmp/work"  # used only when the logged prompt names no working directory
ROOTED = re.compile(r"(?:[A-Za-z]:)?/|~")  # how a full path starts: /etc, C:/Users, ~/.npmrc


def frame_from_request(request, project):
    """System prompt and tools of a logged request, moved to a new folder.
    A request without a system message (a plain chat client) gives none."""
    first = (request.get("messages") or [{}])[0]
    system = (first.get("content") or "") if first.get("role") == "system" else ""
    if not isinstance(system, str):
        system = "\n".join(p.get("text", "") for p in system if isinstance(p, dict))
    # A sibling of the real project folder, so paths look like the user's own.
    found = re.search(r"(?:Working directory|Workspace root folder): (\S+)", system)
    parent = str(PurePosixPath(slashed(found.group(1))).parent) if found else ROOT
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


def as_text(value, path=""):
    """An argument as the text that a file tool works with. A small model
    searches for the number 404, writes package.json with an object as its
    content, or notes.md as a list of its lines; that raised, the scene was
    lost, and three such scenes in a row ended the night's practice."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(line, str) for line in value) and not str(path).endswith(".json"):
        return "\n".join(value)
    return json.dumps(value, indent=2, ensure_ascii=False)


def as_command(value):
    """A shell's command as text, also one given as a list of words
    (["bash", "-lc", "ls"] for Codex's older shell)."""
    if not isinstance(value, list):
        return as_text(value) or ""
    words = [as_text(word) or "" for word in value]
    return words[2] if len(words) == 3 and words[1] in ("-c", "-lc") else shlex.join(words)


def slashed(path):
    """A path with "/" between its folders, as a scene's files have it: an
    agent on Windows reads configs\\app.toml."""
    return str(path or "").strip().replace("\\", "/")


def local(path):
    """A path without the "./" and "/" it may start with. Only those: a
    leading dot is part of the name (.env, .github/workflows/ci.yml), and
    lstrip("./") took it off as well."""
    path = slashed(path)
    while path.startswith(("./", "/")):
        path = path[2:] if path.startswith("./") else path[1:]
    return path


def without_braces(pattern):
    """The file patterns that one with a choice in it stands for: a.ts and
    a.tsx for a.{ts,tsx}."""
    choice = re.search(r"\{([^{}]*)\}", pattern)
    if not choice or pattern.count("{") > 4:  # a model that repeats itself writes hundreds
        yield pattern
        return
    for part in choice[1].split(","):
        yield from without_braces(pattern[: choice.start()] + part + pattern[choice.end():])


def matches(path, pattern):
    """Whether a file pattern finds a path: "**/" is any folders or none, and
    a name alone is looked for in every folder."""
    same = fnmatch.fnmatchcase  # fnmatch.fnmatch takes readme.md for README.md on Windows
    return (same(path, pattern) or same(path, pattern.replace("**/", ""))
            or ("/" not in pattern and same(PurePosixPath(path).name, pattern)))


class Workspace:
    """The dream's files, changed by its edit and write steps."""

    def __init__(self, workdir, files):
        self.workdir = workdir
        self.files = {self.rel(f["path"]): as_text(f.get("content"), f["path"]) or "" for f in files if f.get("path")}

    def rel(self, path):
        path = slashed(path)
        # Inside the working directory, not beside it (/work/app2 with /work/app).
        if path == self.workdir or path.startswith(self.workdir.rstrip("/") + "/"):
            path = path[len(self.workdir):]
        return str(PurePosixPath("/" + local(path))).lstrip("/")

    def abs(self, rel):
        return f"{self.workdir}/{rel}"

    def outside(self, path):
        """Whether a path leaves the project (/etc/hosts, ~/.npmrc,
        ../shared): the scene's files say nothing of what is there."""
        path = slashed(path)
        rooted = bool(ROOTED.match(path)) and not f"{path}/".startswith(self.workdir.rstrip("/") + "/")
        return rooted or ".." in path.split("/")

    def entries(self, folder):
        """The names in a folder of the project ("" is the project's own);
        none when the scene has nothing in it."""
        start = f"{folder}/" if folder else ""
        return sorted({r[len(start):].split("/")[0] for r in self.files if r.startswith(start)})

    def absent(self, path):
        """The place in the project of a file that the scene does not have;
        "" for one it has, for a folder and for a path outside the project."""
        rel = "" if self.outside(path) else self.rel(path)
        return "" if rel in self.files or self.entries(rel) else rel

    def read(self, args):
        rel = self.rel(args.get("path") or args.get("filePath"))
        inside = self.entries(rel)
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
        except (re.error, OverflowError, RecursionError):
            return error("Invalid regular expression"), False
        out, n = [], 0
        for rel, text in sorted(self.files.items()):
            hits = [(i, line) for i, line in enumerate(text.splitlines(), 1) if pattern.search(line)]
            if hits:
                n += len(hits)
                out.append(f"{self.abs(rel)}:\n" + "\n".join(f"  Line {i}: {line}" for i, line in hits) + "\n")
        return (f"Found {n} matches\n" + "\n".join(out)) if n else "No files found", True

    def glob(self, args):
        hits = [self.abs(r) for r in self.named(args.get("pattern"), args.get("path"))]
        return "\n".join(hits) if hits else "No files found", True

    def named(self, pattern, path=""):
        """The files that a file pattern finds, as agents write them: for
        several endings (**/*.{ts,tsx}), for one folder, with a full path."""
        base, pattern = self.rel(path), self.rel(pattern) or "*"
        start = f"{base}/" if base else ""
        # Each group multiplies them: three of 32 endings held everything up for 5 s.
        wanted = list(islice(without_braces(pattern), 1000))
        return [r for r in sorted(self.files) if r.startswith(start)
                and any(matches(r, one) or matches(r[len(start):], one) for one in wanted)]

    def grep_lines(self, pattern, path="", flags=0):
        """`grep -rn` output (path:line:text), from the files. A pattern that
        is no regular expression ("def main(") is looked for as it is."""
        try:
            rx = re.compile(pattern or "", flags)
        except (re.error, OverflowError, RecursionError):
            rx = re.compile(re.escape(pattern), flags)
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
        return "\n".join(f"./{r}" for r in sorted(self.files) if matches(r, pattern))

    def result(self, kind, args, opencode=False):
        """(what a file tool of this kind returns, whether it worked). In
        opencode's format for its own tools; for any other agent's as plain
        text: the file as it is, `grep -rn` lines, a path on each line, an
        error's message alone."""
        given = {name: next((args[a] for a in known if a in args), None) for name, known in ALIASES.items()}
        given = {name: as_text(value, given["path"]) for name, value in given.items()}
        if not opencode:
            pattern, path = given["pattern"] or "", given["path"]
            if kind == "read" and (rel := self.rel(path)) in self.files:
                return self.files[rel] or "(the file is empty)", True
            if kind == "grep":
                # As these tools look: without case (VS Code always, others
                # with -i) where the text as written is nowhere, and for files
                # by name (Hermes' search_files for *.toml).
                found = self.grep_lines(pattern, path) or self.grep_lines(pattern, path, re.I)
                if not found and pattern.startswith("*"):
                    found = "\n".join(self.named(pattern, path))
                return found or "No matches found.", True
            if kind == "glob":
                return "\n".join(self.named(pattern, path)) or "No files found.", True
        result, ok = getattr(self, kind)(given | {"oldString": given["old"], "newString": given["new"]})
        return (result if ok or opencode else json.loads(result)["error"]["message"]), ok

    def _plain(self, command):
        """(what it is, its path, its text) of a shell command plain enough to
        know its result without running it: `ls`, `cat <file>`, and a write
        of a text into a file (cat <<EOF, echo), each also after a `cd`; ""
        three times for any other, and for a look into a folder that the
        scene says nothing of (cd /etc && ls)."""
        cmd, folder = (command or "").strip(), ""
        path = r"(?P<q>['\"]?)(?P<path>(?![-~])[^\s'\"`$*?|;&<>(){}]+)(?P=q)"

        def at(path):
            return f"{folder}/{path}" if folder and not ROOTED.match(slashed(path)) else path

        while m := re.match(rf"cd\s+{path}\s*&&\s*", cmd):
            cmd, folder = cmd[m.end():], at(m["path"])
        there = not self.outside(folder) and (not self.rel(folder) or self.entries(self.rel(folder)))
        if there and re.fullmatch(r"ls( -[a-zA-Z]+)?( \.)?", cmd):
            return "ls", folder, ""
        if there and (m := re.fullmatch(rf"cat {path}", cmd)):
            return "cat", at(m["path"]), m["path"]
        here = r"<<-?\s*(?P<e>['\"]?)(?P<end>\w+)(?P=e)"
        for form in (rf"cat\s*(?P<to>>>?)\s*{path}\s*{here}[ ]*\n(?P<text>.*?)\n?(?P=end)",
                     rf"cat\s*{here}\s*(?P<to>>>?)\s*{path}[ ]*\n(?P<text>.*?)\n?(?P=end)",
                     rf"echo\s+(?P<s>['\"])(?P<text>(?:(?!(?P=s)).)*)(?P=s)\s*(?P<to>>>?)\s*{path}"):
            m = re.fullmatch(form, cmd, re.S)
            # Two files that one command writes are not one with both in it.
            if m and m.groupdict().get("end") not in m["text"].split("\n"):
                return m["to"], at(m["path"]), m["text"] + "\n"
        return "", "", ""

    def cat(self, command):
        """The path that a plain `cat` shows, "" for any other command."""
        kind, path, _ = self._plain(command)
        return path if kind == "cat" else ""

    def known(self, command):
        """Whether shell() knows what a command gives without being told."""
        kind, path, _ = self._plain(command)
        return self.rel(path) in self.files if kind == "cat" else bool(kind)

    def missing(self, command):
        """What `cat` says of a path in the project that is no file, as read
        says it is not there; "" for any other command, and for a path outside
        the project, of which nothing is known."""
        kind, path, said = self._plain(command)
        if kind != "cat" or self.outside(path) or self.known(command):
            return ""
        return f"cat: {said}: {'No such file or directory' if self.absent(path) else 'Is a directory'}"

    def shell(self, command, output):
        """ls, cat and a plain write from and to the files; anything else is
        the dream's own text."""
        kind, path, text = self._plain(command)
        rel = self.rel(path)
        if kind == "ls":
            return "\n".join(self.entries(rel)), True
        if kind == "cat" and rel in self.files:
            return self.files[rel], True
        if kind in (">", ">>"):
            # An agent with no tool to write files writes them this way, and
            # reads them back in the next step.
            self.files[rel] = (self.files.get(rel) or "" if kind == ">>" else "") + text
            return "", True
        return as_text(output) or "", True


# Generic argument names in a scene, and what a real tool may call them.
ALIASES = {
    "path": ("filePath", "file_path", "path", "filepath", "filename", "file", "absolute_path", "target_file"),
    "content": ("content", "text", "contents"),
    "command": ("command", "cmd", "script"),
    "pattern": ("pattern", "query", "regex"),
    "old": ("oldString", "old_string", "oldText", "old_text", "old_str"),
    "new": ("newString", "new_string", "newText", "new_text", "new_str"),
}

COMPUTED = {"read": "read", "write": "write", "edit": "edit", "grep": "grep", "glob": "glob"}

# The agent's own names for the generic steps a scene may use.
SHELLS = ("bash", "shell", "run_shell_command", "run_command", "execute_command", "terminal", "exec_command",
          "shell_command")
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
    "edit": (("edit", "edit_file", "replace", "str_replace", "replace_string_in_file", "search_replace",
              "single_find_and_replace", "patch"), ("path", "old", "new")),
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


def complete(kind, given):
    """Whether arguments have all that a file tool of this kind needs."""
    return all(any(a in given for a in ALIASES[n]) for n in FILE_TOOLS[kind][1])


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
    return kind if kind and complete(kind, props) else None


def computed(tools, name, args=None):
    """Which file tool a tool of the agent is, where the scene's files say
    what it returns. None where its writer does, or the model in the walk:

    - for an agent without file tools, as its writer is told (has_files). What
      LibreChat's file_search found became "No files found.", and the answer
      after it named the page of a document that nobody had seen;
    - for the search of a server that reads no files: mcp__github__search_code
      looks in GitHub and not in the project;
    - for an edit that is not one text for another (Hermes' patch, when it is
      given a whole patch)."""
    kind, server = file_tool(tools, name), str(name).rpartition("__")[0]
    reads = any(file_kind(n) == "read" and n.rpartition("__")[0] == server for n in tool_names(tools))
    elsewhere = kind in ("grep", "glob") and server and not reads
    whole = kind == "edit" and args is not None and not complete(kind, args)
    return None if elsewhere or whole or not has_files(tools) else kind


# What a shell may call the folder that it runs a command in (opencode, Codex,
# Roo Code, Gemini CLI, Zed).
FOLDERS = ("workdir", "cwd", "directory", "dir_path", "cd")


def shell_command(args):
    """The command of a shell call, after a `cd` to the folder that the call
    gives beside it."""
    command = as_command(next((args[a] for a in ALIASES["command"] if args.get(a)), None))
    folder = next((as_text(args[a]) for a in FOLDERS if args.get(a)), "")
    return f"cd {shlex.quote(folder)} && {command}" if folder and command else command


def generic_args(step):
    given = step.get("args") or {}
    if isinstance(given, list):  # name/value pairs
        given = {a.get("name"): a.get("value") for a in given}
    given = {k: v for k, v in given.items() if v not in (None, "")}
    texts = {k: as_text(v, given.get("path")) for k, v in given.items() if k in ALIASES or k == "code"}
    return given | texts | ({"command": as_command(given["command"])} if "command" in given else {})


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


def as_words(command, spec):
    """A command as the tool's schema has it: Codex's older shell takes a list
    of words, and a scene gives one line of text."""
    if not isinstance(command, str) or (spec or {}).get("type") != "array":
        return command
    try:
        words = json.loads(command)
    except ValueError:
        words = None
    return words if isinstance(words, list) else ["bash", "-lc", command]


def unasked(name, spec, said):
    """What a call gives for an argument that the tool requires and a scene
    has no field for: Cline's requires_approval, opencode's description, VS
    Code's isRegexp. No scene with such a call was ever built."""
    spec = spec or {}
    kind = spec.get("type")
    if name in FOLDERS:
        return "."
    if "null" in (kind or ""):  # Roo Code's ["string", "null"]
        return None
    if kind == "boolean":
        return False
    return 0 if kind in ("integer", "number") else (spec.get("enum") or [said])[0]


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
    kind = computed(tools, name)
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
        except (ValueError, RecursionError):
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
            args[key] = (as_words if key in ALIASES["command"] else coerce)(value, props[key])
        except (ValueError, TypeError):
            problems.append(f"{label}: {name}.{key} is not a valid {props[key].get('type')}")
    # A code tool given a command, or a shell given code, gets it in the
    # field it takes (live: 134 execute steps "missing code", the code
    # written as command).
    for want, have in (("code", "command"), ("command", "code")):
        if want in props and want not in args and given.get(have):
            args[want] = as_words(given[have], props[want])
    command = shell_command(args) if is_shell(name) else ""
    # Codex lists nothing as required, and a shell without a command is no call.
    needed = [a for a in ALIASES["command"] if a in props and is_shell(name) and not command][:1]
    for key in schema.get("required") or needed:
        if key not in args and kind in ("grep", "glob") and key in ALIASES["path"]:
            args[key] = "."  # a search with no folder named is one of the whole project
        if key not in args and (command or kind and complete(kind, args)):
            args[key] = unasked(key, props.get(key), as_text(step.get("say")) or command)
        if key not in args:
            problems.append(f"{label}: {name} is missing required argument {key!r}")
    kind = computed(tools, name, args)
    if kind:
        result, ok = ws.result(kind, args, opencode=name in COMPUTED)
        if not ok and not may_fail:
            said = json.loads(result)["error"]["message"] if name in COMPUTED else result
            problems.append(f"{label}: {name} failed: {said[:120]}")
    elif is_shell(name) and has_files(tools) and not translated:
        # The agent's own shell (pi: bash) like the scene's: ls and cat from
        # the files. A translated step comes with its output computed.
        result, ok = ws.shell(command, step.get("output"))
    else:
        result, ok = as_text(step.get("output")) or "", True
    call_id = uuid.uuid4().hex[:24]
    messages.append({"role": "assistant", "content": step.get("say") or "",
                     "tool_calls": [{"id": call_id, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args)}}]})
    messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
