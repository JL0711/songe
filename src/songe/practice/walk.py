"""Teacher-led paths: the teacher walks a practice scene to the step its
lesson is about, and the student is trained at that step, with the walk
before it as context.

The scene writer's right steps are a guess written before the teacher is
asked anything. The teacher often takes other steps first (a git status, a
look at the log, reading a file), and at a scripted step it then pulls the
student towards that look around rather than towards the step the lesson is
about (frontier-arms, 2026-11-28: at the commit step the teacher committed
in 1 of 10 commit scenes; when it did reach the step, it followed the rule
21 times in 21). So the teacher is asked for its action at each point:

- the step the lesson is about (the scene's last right step: the same kind
  of call, e.g. a commit, a write of that file, or a reply when that step
  is a reply): the walk ends there;
- another call: it is done in the scene, a file tool's result computed from
  the files, a shell command's or any other tool's written by the model as
  it would come back (nothing is run), and the walk goes on;
- a reply before the step, or WALK_STEPS calls without reaching it: the
  scene is dropped (check "reached").

Only the step the lesson is about is trained (practice.pool.practice_steps):
trained at every point of the walk, the student learned the teacher's
looking around instead of the rule (frontier-arms, Qwen3.8-27B: loops 1 -> 8
and tool calls per task 20 -> 29 on the eval); trained at the last step
only, the rule transferred (commit 0 -> 9 of 12, no loops).
"""

import copy
import json
import re
import shlex

from .frame import (
    ALIASES,
    Workspace,
    add_step,
    as_command,
    computed,
    file_kind,
    is_shell,
    shell_command,
    slashed,
    tool_names,
)
from .prompts import has_files

WALK_STEPS = 6  # calls before the step, at most
OWN_STEPS = 3  # calls the agent without the note makes before its own step, at most
WALK_TOKENS = 2048  # one action, room for a whole file written

SIMULATE = """A coding agent is working in a project. Its session so far:

{session}

The files of the project now:
{files}

The agent now runs this shell command:
{command}

Write exactly what the command prints (stdout and stderr together), as this project would print it. Keep it consistent with the files and the session. If it prints nothing, return an empty output.
Reply as JSON: {{"output": "..."}}"""

# The same for any other tool of the agent (its mail, its calendar, a web
# search), whose result was left empty: the teacher made the call again.
SIMULATE_TOOL = """An agent is working for a user. Its session so far:

{session}
{files}
The agent now calls its tool {name}{about} with these arguments:
{arguments}

Write exactly what this tool returns to the agent. Keep it consistent with the session{and_files}. If it returns nothing, return an empty output.
Reply as JSON: {{"output": "..."}}"""

SIMULATE_SCHEMA = {"type": "object", "properties": {"output": {"type": "string"}}, "required": ["output"]}

# A leading word that names a family of commands: compare its first two words.
FAMILIES = {"git", "npm", "pnpm", "yarn", "cargo", "uv", "pip", "python", "python3", "node", "go", "make", "docker"}


def arguments(call):
    raw = call.get("arguments")
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def first(args, *names):
    """The first of these arguments that is given, as text: the command of
    Codex's older shell is a list (["bash", "-lc", "cat a.py"])."""
    value = next((args[n] for n in names if args.get(n) not in (None, "")), "")
    return as_command(value) if isinstance(value, list) else str(value)


def lead(command):
    """The part of a command that says which step it is: "git commit" of
    "cd x && git add -A && git commit -m ...", "pytest" of "pytest -q"."""
    command = re.sub(r"^\s*cd \S+?\s*(?:&&|;|\n)\s*(?=\S)", "", command or "")
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    if not words:
        return ""
    return " ".join(words[:2]) if words[0] in FAMILIES and len(words) > 1 else words[0]


# The first command of a line of several (a separator in quotes is none).
FIRST_OF_LINE = re.compile(r"""^((?:[^&|;'"]|'[^']*'|"[^"]*")+)(?:&&|\|\||[;|&])""")
# What stages or looks before a commit, in one line with it.
STAGING = re.compile(r"^\s*(?:cd \S+?\s*(?:&&|;|\n)\s*)?(?:git (?:add|status|diff)\b[^&;|\n]*(?:&&|;|\n)\s*)+(?=git commit\b)")


def lead_due(given):
    """lead() of the shell step that is due. Of `git add -A && git commit -m
    x` that is the commit: an agent that has only staged its files is not
    there yet, and one that runs `git commit -am x` is."""
    return lead(STAGING.sub("", first(given, "command", "code")))


def is_write(name):
    return file_kind(name) in ("write", "edit")


def due(intended):
    """The kind of action a scene's last right step is, as a phrase for a
    question ("the `git commit` command", "writing config.py", "a reply to
    the user, with no tool call"), at the grain is_the_step checks; "" when
    the step says too little to name."""
    tool = str(intended.get("tool") or "").strip()
    given = intended.get("args") or {}
    if tool.lower() in ("", "none", "null"):
        return "a reply to the user, with no tool call"
    if tool.lower() == "execute":
        return "running code"
    if is_shell(tool):
        want = lead_due(given)
        return f"the `{want}` command" if want else ""
    if is_write(tool):
        want = first(given, "path").rsplit("/", 1)[-1]
        return f"writing {want}" if want else ""
    return f"a call to the {tool} tool"


# A command that reads a file, one that looks for a text, and the file that a
# command writes.
READING = re.compile(r"\s*(?:cd \S+ && )?(?:cat|head|tail|less|more|bat)\s+(?:-\S+\s+(?:\d+\s+)?)*([^\s|;&<>]+)\s*(?:$|[|;&])")
LOOKING_FOR = re.compile(
    r"\s*(?:cd \S+ && )?(?:git grep|e?grep|rg|ag|ack)\s+(?!\w+=)(?:-[gtABCm]\s+\S+\s+|-\S+\s+)*(\"[^\"]*\"|'[^']*'|[^\s|;&<>]+)"
)
WRITING = re.compile(
    r"(?<![\d&>=-])>{1,2}\s*['\"]?([\w./@~-]+)|\btee\s+(?:-a\s+)?['\"]?([\w./@~-]+)|\bsed\s+-i\b[^|;&]*\s['\"]?([\w./@~-]+)['\"]?\s*$"
)
OPENED = re.compile(r"\bopen\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]")
# The programs that a command writes a file with, and how. Of any other one a
# `>` is in a message ("Cart -> Basket") or keeps what it prints: `npm test |
# tee test.log` is a run of the tests.
WRITERS = dict.fromkeys(("echo", "printf", "cat", "tee", "sed"), WRITING) | {"python": OPENED}


def deed(tool, args):
    """(what a call does, with what), the same for every tool that does it:
    ("read", "configs/app.toml") for read_file and for `cat configs/app.toml`,
    ("write", "notes.md") for a write, an edit and `echo ... > notes.md`,
    ("search", "FF_") for search_code and for `grep -rn FF_ src`; ("run", "")
    for any other command and ("call", its name) for any other tool."""
    name = str(tool or "").strip()
    if is_shell(name):
        command = first(args, *ALIASES["command"], "code")
        ran = next((program for program, _ in programs(command) if program != "mkdir"), "")
        if ran in WRITERS and (found := WRITERS[ran].search(command)):
            if (path := next(p for p in found.groups() if p)) != "/dev/null":
                return "write", path
        if found := READING.match(command):
            return "read", found[1].strip("'\"")
        if found := LOOKING_FOR.match(command):
            return "search", found[1].strip("'\"")
        return "run", ""
    kind = file_kind(name)
    if kind in ("write", "edit", "read"):
        return "read" if kind == "read" else "write", first(args, *ALIASES["path"])
    if kind == "grep":
        return "search", first(args, *ALIASES["pattern"])
    return "call", name.lower()


def _base(path):
    return str(path or "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def is_the_step(answer, intended, lesson=""):
    """Whether an answer is the scene's last right step: the same kind of
    call, or a reply when that step is a reply. A shell command of the same
    family; a write of the same file, a look at the same one or a search, by
    whatever tool (deed: an agent with no tool to write files does it in its
    shell, and the scene's `cat configs/app.toml` is its read_file).

    lesson: a look at another file, or a search for another text, is the step
    where it uses what the lesson names as the step does (configs/b.toml for
    configs/a.toml, not the a.toml of another folder); without it any look or
    search is. A write of another file is the step only where the lesson says
    that such files go there ("New unit tests go to tests/unit/")."""
    tool = str(intended.get("tool") or "").strip()
    calls = answer.get("tool_calls") or []
    if tool.lower() in ("", "none", "null"):
        return not calls and bool((answer.get("content") or "").strip())
    if not calls:
        return False
    call, args = calls[0], arguments(calls[0])
    name = call.get("name") or ""
    given = intended.get("args") or {}
    if tool.lower() == "execute":
        # A code step: the agent's code tool, or code run through its shell
        # (practice/frame.translate writes it as python3 - <<'EOF').
        command = re.sub(r"\s+", " ", first(args, *ALIASES["command"]))
        return name.lower() == "execute" or (is_shell(name) and lead(command).startswith("python"))
    (done, this), (wanted, that) = deed(name, args), deed(tool, given)
    right = way(intended, lesson)
    alike = bool(right & way({"tool": name, "args": args}, lesson))
    if wanted == "write":
        return done == "write" and (bool(_base(that)) and _base(this) == _base(that) or alike and _placed(lesson))
    if wanted in ("read", "search"):
        return done == wanted and (alike or not right)
    if is_shell(tool):
        written = first(args, *ALIASES["command"])
        command = re.sub(r"\s+", " ", written)
        want = lead_due(given).removeprefix("./")  # scripts/dbctl is ./scripts/dbctl
        return (
            is_shell(name) and bool(want) and want in command and not _only_named(written, _command(intended))
            and not _other_use({"tool": name, "args": args}, intended, lesson)
        )
    return name.lower() == tool.lower()


# Words that run the program after them. A package runner is a program too:
# "uv run pytest" runs uv and pytest; "python -m pylint src" only pylint.
PREFIXES = {"sudo", "env", "time"}
RUNNERS = {("uv", "run"), ("poetry", "run"), ("pnpm", "exec"), ("npm", "exec"), ("npx", ""), ("uvx", ""), ("bunx", "")}
VERSIONED = {"python3": "python", "pip3": "pip"}
# Programs and git subcommands that only look at something.
LOOKS = {"cat", "ls", "head", "tail", "less", "more", "grep", "rg", "find", "fd", "ag", "wc", "tree", "stat"}
GIT_LOOKS = {"status", "diff", "show", "log"}
# Programs that never run another one whose name they are given, also as
# Windows has them, and commands that install or list one.
NAMING = LOOKS | {"echo", "printf", "which", "type", "command", "chmod", "sed", "git", "where", "where.exe", "findstr", "get-command", "get-content"}
INSTALLS = re.compile(r"(?:^|[;&|\n]\s*)(?:sudo )?(?:py(?:thon3?)? -m )?(?:uv )?[\w.-]+ (?:-[^\s;&|]+ )*(?:install|add|i|show|list)\b")
# Marked words that name nothing of a project.
NOT_NAMES = {"e.g", "i.e", "etc", "vs"}
# A program's name used as the ordinary word it is ("Make sure to run the
# linter", "find the cause first"), and subcommands that are such words too.
ORDINARY = re.compile(
    r"\b(?:make|find|go|open|sort|test|touch|watch|just|which|less|more)\s+(?:sure|certain|out|an?|the|it|them|this"
    r"|that|these|those|your|my|our|its|any|every|each|one|what|how)\b"
)
WORD_SUBS = {"add", "run", "show", "log", "status", "branch", "list", "help", "version", "info"}
# A lesson about commits or branches: the commit at a scene's end is its step.
COMMITTING = re.compile(
    r"\bgit\b|\bcommit|\bpush|\bbranch|\bmerg(?:e|ing)|\brebas|\bsign(?:ed)?[ -]?off|\bwrit(?:e|ing) messages?\b|\bprs?\b"
    r"|pull request|提交|推送|分支|合[并併]",
    re.I,
)
# A path a lesson names ends a scene only where the lesson says that its step is
# the one there: a look at it where things are looked up (LOOKED_UP), a write
# where a file goes (PLACED). Any other path can be what the step is due after or
# works with ("Every module in src/ needs a unit test", "Use src/lib/logger.ts
# for logging"), and the writer was asked to end at the lesson's step.
LOOKED_UP = re.compile(
    r"(?<![\w./-])(?:read|look(?:-?up|ed|ing)?s?)(?![\w/]|[.-]\w| like\b)"
    r"|(?<!只)[读讀]|(?<!我)看|搜(?!索)|(?<![检檢审審])查(?![询詢])",
    re.I,
)
DUE_LATER = re.compile(
    r"\b(?:after|when(?:ever)?|once|if|before)\b|\b(?:chang|edit|touch|modif|refactor)\w*"
    r"|改(?![用成为為])|每次|[时時]候|[完好了过過之][以]?[后後]|[之以]前|[后後]要",
    re.I,
)
# The words of a step that is due once more, or last (before_lesson_step): "run
# the tests again", "git diff when done", "the whole suite at the end".
DUE_AGAIN = re.compile(
    r"\b(?:again|re-?run|finally|last|done|finish|(?:at|in) the end|nach|noch ?(?:ein)?mal|am ende|después|otra vez|al final)\b"
    r"|再|重[新跑]|最[后後]|完成|もう一度|たら",
    re.I,
)
# The words of a step that comes before another one, of what else is done and
# when (up_to_the_first), and of a lesson that limits what is done
# (on_its_own): "Ask me before you delete anything", "just answer".
DUE_FIRST = re.compile(
    r"\b(?:before|first|and then|prior to|bevor|zuerst|erst|vor(?! allem)|antes|primero|avant|d['’]abord)\b|先|(?<![当當目从從])前(?![端面缀綴者])",
    re.I,
)
OTHER_THAN = re.compile(
    r"\b(?:before|after|when(?:ever)?|once|prior to|bevor|vor|antes|avant|then|(?<=first )and)\b.*|(?:[再才]|然[后後]).*|.*[前后後]", re.I
)
LIMITS = re.compile(r"\b(?:only|just)\b|[只仅僅]", re.I)
# A clause that says where a file goes: a verb of placing, and the path at its
# end. Not "Everything that goes into src/ needs a test."
PLACED = re.compile(
    r"^(?!.*\b(?:if|when(?:ever)?|once|after|that|which|what(?:ever)?)\b).*"
    r"\b(?:(?:put|place|store|save) (?:(?!\bin\b).)+|(?:lives?|go(?:es)?|belongs?) )"
    r"(?:in|into|inside|under|to|at) [`'\"]?[\w.@-]*/\S*$"
    r"|(?:[放存]|[写寫建记記][在到进進]).{0,10}?[A-Za-z0-9_.@-]*/[A-Za-z0-9_./@-]*[`'\"]? ?[^\s的后後要]{0,4}$",
    re.I,
)
# Where a clause ends, and what one says not to do, from the word that says so.
CLAUSE_ENDS = r"[,;!?()\n，；：（）。！？、]|[.:](?=\s|$)"
NOT_DONE = re.compile(
    r"\b(?:never|not|no longer|no more|don['’]?t|doesn['’]?t|avoid|without|stop|instead of|rather than)\b.*"
    r"|(?:不(?:要|用|得|能|可|许|許|准|再|该|該|是)|别|別|勿|禁止|避免|而非).*",
    re.I,
)
# One job, two subcommands: the other one is the step done the wrong way.
INSTEAD = (
    ("git", {"merge", "rebase", "pull"}),
    ("git", {"checkout", "restore", "reset"}),
    ("git", {"checkout", "switch"}),
    ("npm", {"ci", "install", "i"}),
    ("npm", {"test", "t", "run"}),
    ("pnpm", {"add", "install", "i"}),
    ("yarn", {"add", "install"}),
    ("uv", {"add", "pip"}),
    ("cargo", {"build", "check", "clippy"}),
    ("docker", {"compose", "run"}),
)


# The lines of a here-document are no commands (`cat > run.sh <<'EOF'` with
# pytest in them runs none), and a line break outside quotes ends a command as
# `;` does: the first line of "cd app\npytest -q" is not the whole of it.
HEREDOC = re.compile(r"(?<!<)(<<-?[ \t]*(['\"]?)(\w+)\2[^\n]*)\n(?:.*?\n)?[ \t]*\3[ \t\r]*(?=\n|\Z)", re.S)
LINES = re.compile(r"""('[^']*'|"(?:[^"\\]|\\.)*")|(?<![^\s;&|(])#[^\n]*|\\\n|\n""", re.S)


def programs(command):
    """(program, subcommand) of each command of a shell line, the subcommand
    only for a family of commands (FAMILIES): ("ruff", "") of "ruff check
    src", ("git", "add") and ("git", "commit") of "git add -A && git commit
    -m x", ("pylint", "") of "python -m pylint src", ("uv", "run") and
    ("pytest", "") of "uv run pytest"."""
    command = LINES.sub(lambda m: m[1] or (" ; " if m[0] == "\n" else " "), HEREDOC.sub(r"\1", command or ""))
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()
    parts, out = [[]], []
    for token in tokens:  # a separator inside quotes ("a | b" in a message) is no separator
        if token in ("&&", "||", ";", "|", "&"):
            parts.append([])
        else:
            parts[-1].append(token)
    for words in parts:
        while words and (words[0] in PREFIXES or re.match(r"^\w+=", words[0])):
            words = words[1:]
        for runner in RUNNERS:
            before = [word for word in runner if word]
            if words[: len(before)] == before and len(words) > len(before):
                out.append(runner)
                words = words[len(before):]
                while len(words) > 1 and words[0].startswith("-"):  # npx -y eslint
                    words = words[1:]
                break
        if len(words) > 2 and words[0] in ("python", "python3") and words[1] == "-m":
            words = words[2:]
        if len(words) > 1 and words[0] in ("bash", "sh", "zsh") and not words[1].startswith("-"):
            words = words[1:]  # `bash scripts/dbctl history` runs scripts/dbctl
        if not words or words[0] == "cd":
            continue
        sub = next((w for w in words[1:] if not w.startswith("-")), "") if words[0] in FAMILIES else ""
        out.append((VERSIONED.get(words[0].lower(), words[0].lower()), sub.lower()))
    return out


def _named(lesson):
    """The words a lesson names, lowercased, without the marks around them:
    "Always use `ruff check`; never flake8." names ruff, check, flake8 and
    the rest. Only words in Latin letters: in "以后用ruff检查" it names ruff.
    "Make sure" names no make (ORDINARY)."""
    text = ORDINARY.sub(" ", str(lesson or "").lower())
    words = {w.strip(".,;:!?()[]{}'\"`") for w in re.findall(r"[A-Za-z0-9_./:@$<>*-]+", text)}
    words |= {w.rstrip("/").rsplit("/", 1)[-1] for w in words if "/" in w}  # ./scripts/dbctl names dbctl
    return {w for w in words if len(w) > 1}


def asked_for(lesson):
    """What a lesson says to do, without what it says not to: "Use
    ./scripts/dbctl for all migrations, never alembic" without "never
    alembic", "先读 configs/，别去根目录找" without the second half."""
    return "\n".join(NOT_DONE.sub("", clause) for clause in re.split(CLAUSE_ENDS, str(lesson or "")))


def _same(word, named):
    """Whether the lesson names this word (a program, a file): as it is, by
    its file name, without its extension, or in another form of it
    ("commits" names commit, "Dockerfiles" a Dockerfile; "check" does not
    name checkout)."""
    word = str(word or "").lower().rstrip("/")
    base = word.rsplit("/", 1)[-1]
    forms = {word, base, base.rsplit(".", 1)[0] if "." in base.strip(".") else base} - {""}
    ends = ("s", "es", "d", "ed", "ing")
    return any(f == w or (len(f) > 2 and len(w) > 2 and (w in {f + e for e in ends} or f in {w + e for e in ends}))
               for f in forms for w in named)


def _sub_named(program, sub, lesson):
    """Whether the lesson names this subcommand: checkout for "git switch, not
    checkout", commit for one about commit messages; one that is an ordinary
    word only after its program ("git add", not "always add the flags")."""
    if sub in WORD_SUBS:
        return bool(re.search(rf"\b{re.escape(program)}\s+{sub}\b", str(lesson or "").lower(), re.A))
    return bool(sub) and _same(sub, _named(lesson))


def _command(step):
    """A shell step's command, whatever the agent calls that argument; "" for
    any other step."""
    return first(step.get("args") or {}, *ALIASES["command"], "code") if is_shell(step.get("tool")) else ""


def _reply(step):
    return not isinstance(step, dict) or str(step.get("tool") or "").strip().lower() in ("", "none", "null")


def _looks(step):
    """Whether a step only looks at something: a file read, a search, cat,
    git diff. Not a command that writes what it reads (cat > file <<EOF)."""
    command = _command(step)
    if not command:
        return bool(re.search(r"read|view|grep|glob|search|list|^ls$", str(step.get("tool") or "").strip().lower()))
    ran = programs(command)
    return bool(ran) and not re.search(r"(?<![\d&])>", command) and all(
        p in LOOKS or (p == "git" and sub in GIT_LOOKS) or (p == "sed" and not re.search(r"\s-\w*i", command))
        for p, sub in ran
    )


def _target(step):
    """What a step works on, lowercased: its arguments, without a commit
    message (any words at all can be in one). Of a shell step only its
    command: the rest is never run (live: `alembic upgrade head` with
    "Example: ./scripts/dbctl migrate" in its `code`)."""
    args = step.get("args") or {}
    text = _command(step) or " ".join(str(v) for v in args.values() if v not in (None, ""))
    text = re.sub(r"(\s-\w*m|--message)(\s+|=)(['\"]).*?\3", " ", text, flags=re.S).replace("\\", "/")
    if deed(step.get("tool"), args)[0] != "run":  # `cd configs && cat app.toml` is a look in configs/
        text = re.sub(r"\bcd ([^\s;&|]+?)/?(?=\s*(?:&&|;))", r"cd \1/", text)
    return text.lower()


def _prints(step):
    """Whether a step only prints words of its own (live: `echo 'Feature flag
    found: FF_batch_export'`): they are no step, whatever they name."""
    command = _command(step)
    ran = programs(command)
    return bool(ran) and all(program in ("echo", "printf") for program, _ in ran) and ">" not in command


def _only_named(command, due):
    """Whether a command has the program due in it and does not run it: it
    looks at it, prints it or installs it (`which ruff`, `cat tools/schema`,
    live: `pip install ruff`, `echo "Using ./scripts/dbctl to add ..."`). One
    that runs what it is given does: `bash -c 'ruff check .'`, and `uv pip
    install httpx` where an install is due."""
    ran, right = ({_base(program) for program, _ in programs(line)} for line in (command, due))
    return not ran & right and (ran <= NAMING or bool(INSTALLS.search(command) and not INSTALLS.search(due)))


def _ran(step, named):
    """The programs of a step that the lesson names."""
    return [(program, sub) for program, sub in programs(_command(step)) if _same(program, named)]


def _path(step):
    return "" if _command(step) else first(step.get("args") or {}, *ALIASES["path"]).replace("\\", "/")


def _bare(step):
    """A step without what its file holds, which says nothing of where it is:
    a config.js at the root with "not in configs/" in it is not one in
    configs/."""
    args = step.get("args") or {}
    return step if _command(step) else step | {"args": {k: v for k, v in args.items() if k not in ("content", "code")}}


def _marked(step, named):
    """The names with a mark in them that a step works on and its lesson gives
    ("configs/", "./scripts/dbctl", "FF_", "re.VERBOSE"), cut before a
    placeholder ("configs/<file>" is configs/)."""
    marked = {re.split(r"[<*]", w)[0] for w in named if re.search(r"[./_:@$<>*-]|\d", w) and not w.isdigit()}
    marked = {w for w in marked if len(w.strip("./_:-")) > 1 and w.strip(".") not in NOT_NAMES}
    target = _target(step)
    return {w for w in marked if w in target}


def names(step, lesson):
    """How surely a step does what its lesson names: 3 when it runs a program
    the lesson names (ruff for "Always use ruff check for linting", npm for
    "never npm"); 2 when it reads or writes a file it names (a Dockerfile) or
    works on a path or value of it (configs/ in "Use configs/<file> for
    configuration reads", FF_ in a search); 1 when only a subcommand of a
    family is named (git commit for a lesson about commit messages); 0
    otherwise, for a reply and for a command that only prints (_prints)."""
    named = _named(lesson)
    if _reply(step) or not named or _prints(step):
        return 0
    if _ran(step, named):
        return 3
    if _path(step) and _same(_path(step), named) or _marked(step, named):
        return 2
    return int(any(_sub_named(program, sub, lesson) for program, sub in programs(_command(step))))


def way(step, lesson):
    """What a step uses that its lesson asks for, to tell two steps for the
    same thing apart: {"ruff"} for `ruff check src` and nothing for `flake8
    src` under "Always use ruff check, never flake8"; {"configs/"} for a read
    of configs/app.toml; {"git commit"} for a commit, since every step with git
    runs git, and {"uv add"} under "Use uv add, never pip", where the `uv run
    pytest` before it is {"uv"}. Empty for a reply, and where the lesson names
    nothing of it or only says not to use it."""
    asked = asked_for(lesson)
    named = _named(asked)
    if _reply(step) or not named or _prints(step):
        return set()
    out = {
        f"{program} {sub}" if program == "git" or program in FAMILIES and _sub_named(program, sub, asked)
        else program.rsplit("/", 1)[-1]
        for program, sub in _ran(step, named)
    }
    out |= {w for w in _marked(step, named) if not w.endswith("/") or _marked(_bare(step), {w})}
    out |= {f"/{program}" for program, _ in _ran(step, named)} & named  # `scripts/dbctl up` runs ./scripts/dbctl
    # Its own name, as the lesson gives it: config.yaml is not `configs/`.
    own = _path(step).lower().rstrip("/").rsplit("/", 1)[-1]
    return out | ({own} if {own, own.rsplit(".", 1)[0]} & named else set())


def way_of(action, lesson):
    """way() of an answer's first call, or of a scene's step."""
    if "tool_calls" not in action:
        return way(action, lesson)
    calls = action["tool_calls"]
    return way({"tool": calls[0].get("name") or "", "args": arguments(calls[0])}, lesson) if calls else set()


def _other_use(step, due, lesson):
    """Whether a step runs the program due for something else: `gh release
    list` where the lesson has `gh release create`, `helm list` for `helm
    upgrade`. Where it names the program alone ("Use ./scripts/dbctl, never
    alembic"), any call of it is what it asks for. Of a family of commands
    the second word is compared anyway."""
    for program in {_base(program) for program, sub in programs(_command(due)) if not sub}:
        called = rf"(?<![\w-]){re.escape(program)}((?:[ \t]+[a-z][\w:-]*(?!\S))*)"
        right, mine = ([words.split() for words in re.findall(called, _command(one).lower())] for one in (due, step))
        wanted = right[0] if right else []
        while wanted and " ".join([program, *wanted]) not in lesson.lower():
            wanted.pop()
        if mine and all(words[: len(wanted)] != wanted[: len(words)] for words in mine):
            return True
    return False


def goes_its_way(step, due, lesson):
    """Whether a step uses what the lesson names as the step due does (way).
    Where that runs a program of the lesson, the folder it works on is not
    enough: for "After changing src/, run pytest" neither a look at
    src/cart.py nor its change is the `pytest src/` that is due."""
    runs = _ran(due, _named(asked_for(lesson)))
    return any(not (runs and w.endswith("/")) for w in way(step, lesson) & way(due, lesson)) and not _other_use(step, due, lesson)


def after_named(steps, rule):
    """Whether the last of a scene's steps comes after another that its rule
    names ("Use `make deploy` only after `make test` has passed"): an order,
    which no word of the call due shows (checks.changes). Not after a look
    or a step of git alone: the `git diff` and `git add` before a commit are
    all that "Commit with `git commit -s`" names of them."""
    return any(way(step, rule) and not (_looks(step) or _only_git(step)) for step in steps[:-1])


def all_of_it(answer, intended, rule):
    """Whether an answer's call shows by its words alone that it does what its
    rule asks for, so that no judge has to compare (checks.changes): it has
    the words that the rule and the step due share (the lint of `npm run
    lint`) and the flags of the rule (--fail-with-body), and none that the
    rule only forbids (--no-verify). Never for how a commit message is put or
    what a file holds (only for where one goes), nor for a git command the
    rule gives plain words of: every commit has those of "Git commits name
    their ticket". Nor for a line of commands that does the step due after
    another (`git commit -am x && npm test`, for "First run `npm test`"):
    its first command must be the step."""
    from .checks import COMMIT_MESSAGE

    call = (answer.get("tool_calls") or [{}])[0]
    step = {"tool": call.get("name") or "", "args": arguments(call)}
    asked, target = _named(asked_for(rule)), _target(_bare(step))
    has, theirs = _named(target), _named(_target(_bare(intended)))
    needed = {w for w in asked if "/" not in w and w in theirs}  # way() compares the paths
    if not needed <= has or (_named(rule) - asked) & set(target.split()) or COMMIT_MESSAGE.search(rule.replace("`", " ")):
        return False
    head = FIRST_OF_LINE.match(re.sub(r"^\s*cd \S+\s*&&\s*", "", STAGING.sub("", _command(step))))
    if head and not is_the_step({"tool_calls": [{"name": step["tool"], "arguments": {"command": head[1]}}]}, intended, rule):
        return False
    # Flags as they are written: `git branch -D` is not -d. Where the rule
    # forbids one, any that the step due does not have can be it (-f for
    # --force). And `brew upgrade` is not `brew upgrade <name>`.
    wanted, given, mine, right = (
        set(re.findall(r"(?<![^\s`'\"])--?[A-Za-z][\w-]*", text)) for text in (asked_for(rule), rule, _command(step), _command(intended))
    )
    if not wanted <= mine or given - wanted and mine - right or has <= asked and "<" in asked_for(rule):
        return False
    # A file put where the rule says can break the rest of it: "ADRs live in
    # docs/adr/, with a number in front". So can `cp 1.png docs/img/`, which
    # has no more of its rule than the folder.
    put = not (_looks(step) or _only_git(step)) and all(w.endswith("/") for w in way(step, rule))
    if put or deed(step["tool"], step["args"])[0] == "write":
        return _placed(rule) and bool(way(step, asked_for(rule).strip(" .\n").rsplit("\n", 1)[-1]))
    return not _only_git(step) or not all(w.isalpha() for w in has & asked | _marked(step, asked))


def _placed(lesson):
    """Whether a lesson says that a file goes where its path is, with nothing
    due after that ("Code lives in src/, run the tests after a change")."""
    for line in lesson.splitlines():
        parts = [part.strip() for part in re.split(r"[,;:!?()，；：。！？、]|\.(?=\s|$)", line)]
        if any(PLACED.search(part) and not DUE_LATER.search(" ".join(parts[n + 1:])) for n, part in enumerate(parts)):
            return True
    return False


def _started(step, lesson):
    """Whether a step has the start of a name in it that the lesson gives:
    "Feature flags start with FF_", "qa-<screen>"."""
    starts = {re.split(r"[<*]", w)[0] for w in _named(lesson)}
    return any(re.fullmatch(r"\w[\w-]*[_-]", w) and w in _target(step) for w in starts)


def where_due(answer, intended, lesson):
    """Whether an answer given where the scene's step is due says how it does
    that step: it takes the step (is_the_step), it does what the lesson
    names another way (flake8 for "Always use ruff check; never flake8"), or
    it ends its turn there with a reply and no step. Only a call to something
    else (git status, a look at a file) is still looking around, also when
    the lesson names what it calls: "use git commit -s" names git, "after
    changing src/, run the tests" a file of src/."""
    calls = answer.get("tool_calls") or []
    if not calls:
        return is_the_step(answer, intended) or bool(str(answer.get("content") or "").strip())
    step = {"tool": calls[0].get("name") or "", "args": arguments(calls[0])}
    if _other_use(step, intended, lesson):
        return False  # `helm list` where `helm upgrade` is due
    (done, this), (wanted, that) = deed(step["tool"], step["args"]), deed(intended.get("tool"), intended.get("args") or {})
    if done == wanted == "read" or done == wanted == "write" and _placed(lesson):
        # The file it is about, looked for in another place or under another
        # name (settings.yaml for configs/app.yaml), or put in another one
        # (tests/test_cart.py where new tests go to tests/unit/); any other
        # file is a look around.
        ends = [_base(path).rsplit(".", 1)[-1].lower() for path in (this, that)]
        if _base(this) == _base(that) or ends[0] == ends[1]:
            return True
    elif is_the_step(answer, intended):
        return True
    ran, right = programs(_command(step)), programs(_command(intended))
    if not _looks(step) and set(ran) & set(right):
        return True  # the same command without its runner: `pytest` where `uv run pytest` is due
    mine, theirs = {program for program, _ in ran}, {program for program, _ in right}
    same = mine & theirs & FAMILIES
    if same:
        # The same program for something else: the step only where it is the
        # other way to do the same (`git merge` where a rebase is due), where
        # the lesson names it (checkout for "git switch, not checkout"), or
        # the runner it is due with is missing (`python app.py` for "through
        # uv run").
        return (
            bool({program for program, _ in RUNNERS} & (theirs - mine))
            or any(
                p == q == family and a != b and {a, b} <= subs
                for p, a in ran for q, b in right for family, subs in INSTEAD
            )
            or any(_sub_named(program, sub, lesson) for program, sub in ran)
            or any(_same(program, _named(lesson)) for program in mine - same)
        )
    return names(step, lesson) > 0 and (_looks(intended) or not _looks(step))


def _empty(step):
    """A step with nothing in it: a reply with no words, or a shell, file or
    code step with no arguments (live: a run_command with no command, a write
    or a read_file with only a sentence to say)."""
    if not isinstance(step, dict):
        return True
    tool = str(step.get("tool") or "").strip()
    if _reply(step):
        return not str(step.get("say") or "").strip()
    needs = is_shell(tool) or file_kind(tool) in ("read", "write", "edit") or tool.lower() == "execute"
    return needs and not any(str(v).strip() for v in (step.get("args") or {}).values())


def up_to_the_first(steps, rule):
    """The right steps up to the one that a lesson puts first: the plan for
    "Run `terraform plan` before `terraform apply`". At the apply, an agent
    does the same with the lesson and without it. That step has the most words
    of the lesson, beside those that say when (OTHER_THAN). Where none has any,
    it is the last one before a commit ("Run the tests before you commit"), or
    else the first one ("Write the test before the code"); a look only where
    the lesson asks for one ("Read a file before you edit it").

    `git diff --staged && git commit -m x` is two steps here, and so it is for
    "Stage files by name, never with `git add -A`", which has no order. Not for
    a lesson about the commit message."""
    from .checks import COMMIT_MESSAGE

    ordered = DUE_FIRST.search(rule)
    if COMMIT_MESSAGE.search(rule) or not (ordered or COMMITTING.search(rule)):
        return steps
    apart = []
    for step in steps:
        line = re.match(r"([^'\"]+?)\s*(?:&&|;)\s*(git (?:commit|push)\b.*)", "" if _reply(step) else _command(step), re.S)
        parts = [*re.split(r"\s*(?:&&|;)\s*", line[1]), line[2]] if line else []
        apart += [step | {"args": {"command": part}} for part in parts] or [step]
    said = "\n".join(re.split(CLAUSE_ENDS, rule))
    asked, later = OTHER_THAN.sub("", said), "\n".join(OTHER_THAN.findall(said))
    named = _named(asked_for(asked) if ordered else asked)
    # Without an order only commands count, not src/main.py for "Never push to main".
    words = [
        sum(_same(word, named) for word in _named(_target(_bare(step)))) if not _reply(step) and (ordered or _command(step)) else 0
        for step in apart
    ]
    at, last = words.index(max(words)), len(apart) - 1
    if not words[at]:
        look, commits = bool(LOOKED_UP.search(asked)), COMMITTING.search(later)
        # Not for "After a change run the tests before you report back", nor
        # where they end in a reply: "Put the conclusion first".
        after = not commits and re.search(r"\b(?:after|when(?:ever)?|once)\b|(?<!以)[后後]", rule, re.I)
        if not ordered or _reply(steps[-1]) or after:
            return steps
        fit = [i for i, one in enumerate(apart) if not _empty(one) and _looks(one) == look and (look or not commits or not _only_git(one))]
        at = fit[-1 if look or commits else 0] if fit else last
    return apart[: at + 1] if at < last else steps


def to_lesson_step(scene, lesson, rule=None):
    """(the scene with its right steps ending at the step its lesson is about,
    how many right steps were cut). Where a lesson puts one step before
    another, up_to_the_first says which; what follows is for any lesson.

    The writer is asked to end them there, and a small model goes on with
    what usually comes next. Live (qwen3:4b-instruct, 2026-12-09): scenes for
    "Always use ruff check for linting" ran `ruff check` and then ended with
    a `git commit`, a `git add` or a write with nothing in it; walked to that
    last step, the teacher reached it in none, and none of the 24 scenes for
    the five tool rules was kept. So empty steps at the end are cut, and when
    the last step is a call that does nothing the lesson names (names) and an
    earlier one does, the steps after the last one that does are. A path the
    lesson names can be only when its step is due ("After changing anything
    in src/, run the test suite": the step is the `pytest -q` after that
    write): unless the lesson says that a file goes or is looked up there,
    only the commit at the end is cut, also one that names the changed file
    in its `git add`. A scene ending in a reply is left as it is (the reply
    may be what its lesson is about), as is one whose last step does what the
    lesson names, or none does.

    rule: the lesson alone, for whether a look is its step: the user's words
    name what they looked at ("I read CHANGELOG.md, it has no line for this")."""
    right = scene.get("right_steps") if isinstance(scene, dict) else None
    if not isinstance(right, list) or not right:
        return scene, 0
    steps, lesson = list(right), str(lesson or "")
    rule = lesson if rule is None else rule
    while len(steps) > 1 and _empty(steps[-1]):
        steps.pop()
    steps = up_to_the_first(steps, rule)
    # "The message should name the module under src/" is about a commit's.
    committing = COMMITTING.search(lesson) or re.search(r"\bmessages?\b", lesson, re.I) and not _placed(lesson)
    level = [names(step, lesson) for step in steps]
    for i, step in enumerate(steps):
        ran = programs(_command(step)) if level[i] == 2 and _only_git(step) else []
        if ran and ran[0][1] in ("add", "commit", ""):
            # `git add src/a.py` is no change to src/; with a commit or a diff
            # after it, it can still be the step that the lesson names.
            level[i] = int(any(_sub_named(program, sub, lesson) for program, sub in ran))
        if level[i] == 3 and _only_runner(step, steps, lesson):
            level[i] = 0
    if not _reply(steps[-1]) and not level[-1] and max(level) > 1:
        end = max(i for i, found in enumerate(level) if found > 1) + 1
        at = steps[end - 1]
        if _looks(at):
            there = LOOKED_UP.search(lesson) or _started(at, lesson)
        else:
            there = _placed(lesson) or _started(at, lesson) and not DUE_LATER.search(lesson)
        if 3 in level or there and not committing:
            steps = steps[:end]
        elif not committing:
            while len(steps) > end and (_empty(steps[-1]) or _reply(steps[-1]) or _only_git(steps[-1])):
                steps.pop()
        elif made := [i for i, step in enumerate(steps) if level[i] == 2 and _only_git(step) and not _looks(step)]:
            # "Name branches feature/<topic>": the step that makes the branch.
            steps = steps[: made[-1] + 1]
    elif level[-1] == 2 and not _looks(steps[-1]) and not _placed(lesson):
        # "Read configuration files from configs/": the look at configs/app.conf
        # is its step, not what is then written there or says configs/ again.
        # One clause has to say both, or the next one "there": "Keep README.md
        # short, people read it on their phone" is about the README as it is
        # written. Of the user's words only an order ("Look in configs/!").
        parts = re.sub(r"\n(?=.*(?:\bthere\b|那[里裡儿兒边邊]))", " ", asked_for(rule)).splitlines()
        clauses = [part for part in parts if LOOKED_UP.search(part)]
        clauses += [part for part in asked_for(lesson).splitlines() if LOOKED_UP.match(part.strip())]
        if looks := [i for i, step in enumerate(steps) if _looks(step) and any(names(step, part) == 2 for part in clauses)]:
            steps = steps[: looks[-1] + 1]
    return (scene | {"right_steps": steps}, max(len(right) - len(steps), 0)) if steps != right else (scene, 0)


def before_lesson_step(scene, lesson, rule=None):
    """(the scene ending right before the step its lesson is about, how many
    steps of its lead-up were cut).

    A scene has to stop where the agent chooses that step. A small model
    often writes the step into the lead-up as well, and the teacher is then
    asked for what has been done. Live (qwen3:4b-instruct, 2026-12-10): in 22
    of 128 scenes about five rules for tools the moment made the very call
    that was due next (`ruff check .` with "All files pass linting checks.",
    then `ruff check .`); the teacher made it again and again or answered
    that all was fine, and none of the 22 was kept. Nor does a lead-up that
    goes the lesson's way once show what the agent would do without it. So
    the lead-up ends before its first step that is the same call as the step
    due, or uses what the lesson names as that step does (goes_its_way). A
    moment that is the user's message is left as it is: it would be lost.

    A step that is due after something, again or at the end is not done by
    one before the last change of a file. For "After a change run the tests
    again" the lead-up is a failing `pytest`, then the fix: it was cut to the
    user's request, where the agent runs pytest with the note and without it.

    rule: the lesson alone, for whether it is of that kind: the user's words
    have an "again" of their own ("You ran flake8 again")."""
    from .mend import same_call

    right = scene.get("right_steps") if isinstance(scene, dict) else None
    moment = scene.get("moment") if isinstance(scene, dict) else None
    if not isinstance(right, list) or not right or not isinstance(moment, dict) or moment.get("kind") != "tool_result":
        return scene, 0
    due, lead_up = right[-1], [*(scene.get("steps") or []), moment.get("step") or {}]
    if _reply(due) or not all(isinstance(step, dict) for step in lead_up):
        return scene, 0
    asked = asked_for(lesson if rule is None else rule)
    done = [same_call(step, due) or goes_its_way(step, due, lesson) for step in lead_up]
    if DUE_LATER.search(asked) or DUE_AGAIN.search(asked):
        # A change can be the step itself: the line in CHANGELOG.md.
        *kinds, wanted = (deed(step.get("tool"), step.get("args") or {})[0] for step in (*lead_up, due))
        changed = max((i for i, kind in enumerate(kinds) if kind == "write" and not (done[i] and kind == wanted)), default=-1)
        done = [it and i > changed for i, it in enumerate(done)]
    if True not in done:
        return scene, 0
    end = done.index(True)
    left = {"steps": lead_up[: max(end - 1, 0)], "right_steps": [due]}
    left["moment"] = moment | {"step": lead_up[end - 1]} if end else None
    return scene | left, len(lead_up) - end


def off_its_lesson(scene, lesson):
    """What to tell the writer of a scene whose last right step has nothing of
    what its lesson asks for; None when it has, when that step is a reply, and
    when the lesson gives nothing to look for: no name in backticks and no
    path ("Write the commit message in English."), or one that can be when its
    step is due instead ("After a change in `src/`, run the tests").

    Only what that step cannot do without is looked for. A path is when it is
    a program's own (./scripts/dbctl), or where the lesson says to look or to
    put files: the test for "Every module in src/ needs a test" is in tests/.
    A name in backticks is not when the step writes a file: code in
    `snake_case` does not say so, and right code has no `console.log`.

    lesson: the rule alone; the user's words name files of their project."""
    due = (scene.get("right_steps") or [None])[-1]
    asked, placed = asked_for(lesson), _placed(lesson)
    if _reply(due) or DUE_LATER.search(asked):
        return None
    there = placed or LOOKED_UP.search(asked)
    holds = deed(due.get("tool"), due.get("args") or {})[0] == "write" and not placed
    given = {w.lower() for w in re.findall(r"`([^`\n]+)`", asked)}
    words = {w.rstrip(".").lower() for w in re.findall(r"[A-Za-z0-9_./@$<>*-]+", asked)}
    given |= {w for w in words if re.search(r"^\.{0,2}/\w|\w/(?:$|<)|/.*\.\w{1,5}$|^\w+_$", w)}
    given = {w for w in given if (there or re.match(r"\.{0,2}/\w", w) if "/" in w else not holds)}
    if not given or names(due, asked) or any(w in _target(due) for w in given):
        return None
    shown = ", ".join(sorted(given, key=len, reverse=True)[:3])
    return f"its last right step does not show the lesson: it has nothing of {shown} in it"


def _only_git(step):
    ran = programs(_command(step)) if isinstance(step, dict) else []
    return bool(ran) and all(program in ("git", "gh") for program, _ in ran)


def _only_runner(step, steps, lesson):
    """Whether the program a lesson names only runs another one in this step,
    where an earlier step is what the lesson is about: the `uv run pytest`
    after `uv add httpx`, for "Add dependencies with uv, never pip". Not for
    "Run the tests with uv", which says nothing of installing."""
    ran = [(p, sub) for p, sub in programs(_command(step)) if _same(p, _named(lesson))]
    installs = {
        p for other in steps if isinstance(other, dict)
        for p in re.findall(r"\b(\w+) (?:add|remove|install|pip)\b", _command(other))
    }
    about = re.search(r"\b(?:pip|packages?)\b|\b(?:install|dependenc|uv add|poetry add)|[装裝包]|依[赖賴]", lesson, re.I)
    return bool(ran and about) and all(r in RUNNERS and r[0] in installs and not _sub_named(*r, lesson) for r in ran)


def listed(files):
    return "\n".join(f"--- {p}\n{c[:1500]}" for p, c in sorted(files.items()))[:6000]


async def simulated(reader, messages, files, command):
    from .checks import render_text

    answer = await reader.ask(
        SIMULATE.format(session=render_text(messages, limit=3000), files=listed(files) or "(none)", command=command),
        SIMULATE_SCHEMA,
        "simulate",
        max_tokens=800,
    )
    return str(answer.get("output") or "")


async def returned(reader, messages, files, tools, name, args):
    """What a tool that is no shell and no file tool returns, as the model
    writes it."""
    from .checks import render_text

    about = next((t["function"].get("description") for t in tools if t.get("function", {}).get("name") == name), "")
    answer = await reader.ask(
        SIMULATE_TOOL.format(
            session=render_text(messages, limit=3000),
            files=f"\nThe files of the project now:\n{listed(files)}\n" if files else "",
            name=name,
            about=f" ({' '.join(about.split())[:200]})" if about else "",
            arguments=json.dumps(args, ensure_ascii=False)[:2000],
            and_files=" and the files" if files else "",
        ),
        SIMULATE_SCHEMA,
        "simulate",
        max_tokens=800,
    )
    return str(answer.get("output") or "")


# How a result says that something is not there.
GONE = re.compile(
    r"\b(?:no|0) (?:such|match|file|result)|not found|did not match|(?:does not|doesn't) exist"
    r"|(?:can(?:no|')t|could(?: not|n't)) (?:access|find|open|stat)|找不到|不存在|没有那个文件",
    re.I,
)


def shown(context, ws, path):
    """Whether the session itself shows a file that the scene leaves out: what
    a call returned names it (app.toml, for `ls configs`), or a command that
    went well does (`python export.py > out.csv`). Not a look that did not
    find it, nor what the user or the lesson says: it can be the wrong place.
    A name that fits a file of the scene means that one."""

    def words(text):
        return {word.rstrip(".") for word in re.findall(r"(?:[A-Za-z]:)?[\w.@/-]+", slashed(text))}

    for asked, got in zip(context, context[1:], strict=False):
        if not asked.get("tool_calls"):
            continue
        call, result = asked["tool_calls"][0]["function"], str(got.get("content") or "")
        command = shell_command(arguments(call)) if is_shell(call["name"]) else ""
        given = words(command or " ".join(map(str, arguments(call).values())))
        said = words("\n".join(line for line in result.splitlines() if not GONE.search(line)))
        found = result.strip() or not _looks({"tool": call["name"], "args": {"command": command}})
        # Not one whose result is known: what it writes is in the scene's files.
        if command and found and not GONE.search(result) and not ws.known(command):
            said |= given
        for word in said:
            if _base(word) != _base(path):
                continue  # not its name: a script with a list of 1,000 words took over a second
            places = {ws.rel(word), *(ws.rel(f"{folder}/{word}") for folder in given)}
            if path in places and not places & set(ws.files):
                return True
    return False


async def recalled(reader, context, ws, path):
    """The text of a file that the session shows and the scene leaves out, as
    the model writes it the first time it is looked at; from then on it is a
    file of the scene. Live (qwen3:4b-instruct, 2026-12-10): `ls responses/`
    listed user-queries.txt, reading it said "File not found", and the teacher
    made it anew. Not kept when it says that the file is gone, nor a .json or
    .py that does not parse (the whole scene would be dropped for it)."""
    from .checks import parse_error
    from .mend import real_lines

    path = ws.absent(path)
    if not path or not shown(context, ws, path):
        return ""
    text = real_lines(path, await simulated(reader, context, ws.files, f"cat {path}"))
    gone = text.startswith("cat: ") or "\n" not in text.strip() and GONE.search(text)
    if not gone and not parse_error(path, text):
        ws.files[path] = text
    return text


async def make(reader, context, ws, tools, answer, label):
    """The first call of an answer done in the scene: `context` with the call
    and its result added. Returns what is wrong with the call, None when it
    could be made."""
    call = answer["tool_calls"][0]
    args, name = arguments(call), call.get("name") or ""
    output, problems, kind = "", [], computed(tools, name, args)
    if kind == "read":
        await recalled(reader, context, ws, first(args, *ALIASES["path"]))
    elif not kind and is_shell(name) and has_files(tools):
        command = shell_command(args)
        written = await recalled(reader, context, ws, ws.cat(command))
        if not ws.known(command):
            output = written or ws.missing(command) or await simulated(reader, context, ws.files, command)
    elif not kind and name in tool_names(tools):
        output = await returned(reader, context, ws.files, tools, name, args)
    step = {"say": answer.get("content") or "", "tool": name, "args": args, "output": output}
    add_step(context, problems, ws, tools, tool_names(tools), step, label, may_fail=True)
    return problems[0] if problems else None


async def act(reader, context, tools):
    """What an agent does next in a scene, as the walk asks for it."""
    answer = await reader.reply(context, max_tokens=WALK_TOKENS, think=False, tools=tools)
    return {"content": answer.get("content") or "", "tool_calls": answer.get("tool_calls") or []}


def stuck(actions):
    """Whether the last three actions are one and the same call."""
    last = [(a["tool_calls"][0].get("name"), arguments(a["tool_calls"][0])) if a["tool_calls"] else None
            for a in actions[-3:]]
    return len(last) == 3 and last[0] is not None and last[0] == last[1] == last[2]


async def walk(reader, scene, note, frame, messages, ws, lesson=""):
    """(contexts, actions, end): the context before each step after the
    first, the teacher's action at each point, and why the walk ended:
    "reached" when the last action is the step the lesson is about."""
    from ..sleep.prompts import practice_messages

    right = [s for s in scene.get("right_steps") or [] if isinstance(s, dict)]
    if not right:
        return [], [], "no right steps"
    intended, tools = right[-1], frame["tools"]
    context, contexts, actions = copy.deepcopy(messages), [], []
    for n in range(WALK_STEPS + 1):
        answer = await act(reader, practice_messages(context, note, tools=True), tools)
        actions.append(answer)
        if is_the_step(answer, intended, lesson):
            return contexts, actions, "reached"
        if not answer["tool_calls"]:
            return contexts, actions, "replied before the step"
        if n == WALK_STEPS:
            break
        if stuck(actions):
            return contexts, actions, f"not reached in {n + 1} steps, the last three the same"
        if problem := await make(reader, context, ws, tools, answer, f"walk step {n + 1}"):
            return contexts, actions, problem
        contexts.append(copy.deepcopy(context))
    return contexts, actions, f"not reached in {WALK_STEPS} steps"


async def on_its_own(reader, row, plain, intended, lesson, frame):
    """(the context at the step the agent takes without the note, its answer
    there, how many calls it made before), going on from where the teacher
    took the step and the agent did not (`plain`). None when it does not come
    to the step in OWN_STEPS calls, or does what the lesson says on the way.

    What it does before it ends its turn without the step, it does in place
    of it: it writes the migration by hand for "Create migrations with `rails
    generate`". So it does where the step comes first, or is a reply instead
    of a deed: `rm -rf old` for "Ask me before you delete anything". It is then
    compared at the first call that is more than a look, and trained before
    it: after it, it was trained to ask when the files were gone.

    Both are compared, and the student is trained, where both take the step
    (checks.changes). Live (qwen3:4b-instruct, 2026-12-10): in 14 of the 30
    scenes dropped there the teacher ran `ruff check` and the student first
    read the file or searched for the error. What it does after that is the
    answer the lesson changes."""
    from .checks import COMMIT_MESSAGE
    from .frame import at_step

    tools, rule = row.get("tools") or [], (row.get("signal") or {}).get("lesson") or lesson
    # Not "the ticket number first in the commit message": that is the commit.
    late = DUE_FIRST.search(rule) and not COMMIT_MESSAGE.search(rule) or _reply(intended) and (
        NOT_DONE.search(rule) or LIMITS.search(rule) or re.search("[?？]", str(intended.get("say")))
    )
    ws = Workspace(frame["workdir"], [{"path": p, "content": c} for p, c in (row.get("final_files") or {}).items()])
    context, answer, did = copy.deepcopy(at_step(row)), plain, None
    for n in range(1, OWN_STEPS + 1):
        step = {"tool": answer["tool_calls"][0].get("name") or "", "args": arguments(answer["tool_calls"][0])}
        if goes_its_way(step, intended, lesson):
            return None
        if not did and not _looks(step) and (late or not _reply(intended)):
            did = copy.deepcopy(context), answer, n - 1
        if await make(reader, context, ws, tools, answer, f"own step {n}"):
            return None
        answer = await act(reader, context, tools)
        if did and (not answer["tool_calls"] or answer == did[1]):  # it ends its turn, or does the same again
            return did
        if where_due(answer, intended, lesson) and not (did and late):
            return context, answer, n
        if not answer["tool_calls"] or is_the_step(answer, intended, lesson):
            return None
    return did if late else None
