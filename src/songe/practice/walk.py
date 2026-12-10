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
  the files, a shell command's written by the model as that project would
  print it (nothing is run), and the walk goes on;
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

from .frame import COMPUTED, READS, SHELLS, WRITES, add_step, tool_names

WALK_STEPS = 6  # calls before the step, at most
WALK_TOKENS = 2048  # one action, room for a whole file written

SIMULATE = """A coding agent is working in a project. Its session so far:

{session}

The files of the project now:
{files}

The agent now runs this shell command:
{command}

Write exactly what the command prints (stdout and stderr together), as this project would print it. Keep it consistent with the files and the session. If it prints nothing, return an empty output.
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
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def first(args, *names):
    return next((str(args[n]) for n in names if args.get(n) not in (None, "")), "")


def lead(command):
    """The part of a command that says which step it is: "git commit" of
    "cd x && git add -A && git commit -m ...", "pytest" of "pytest -q"."""
    command = re.sub(r"^\s*cd \S+\s*&&\s*", "", command or "")
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    if not words:
        return ""
    return " ".join(words[:2]) if words[0] in FAMILIES and len(words) > 1 else words[0]


def is_shell(name):
    """A shell tool in any agent's own name and case (bash, Bash, run_shell)."""
    name = str(name or "").lower()
    return name in SHELLS or bool(re.search(r"bash|shell|terminal", name))


def is_write(name):
    return str(name or "").lower() in (*WRITES, "edit")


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
        want = lead(first(given, "command", "code"))
        return f"the `{want}` command" if want else ""
    if is_write(tool):
        want = first(given, "path").rsplit("/", 1)[-1]
        return f"writing {want}" if want else ""
    return f"a call to the {tool} tool"


def is_the_step(answer, intended):
    """Whether an answer is the scene's last right step: the same kind of
    call (a shell command of the same family, a write of the same file, the
    same tool), or a reply when that step is a reply."""
    tool = str(intended.get("tool") or "").strip()
    calls = answer.get("tool_calls") or []
    if tool.lower() in ("", "none", "null"):
        return not calls and bool((answer.get("content") or "").strip())
    if not calls:
        return False
    call, args = calls[0], arguments(calls[0])
    name = call.get("name") or ""
    given = intended.get("args") or {}
    command = re.sub(r"\s+", " ", first(args, "command", "cmd", "script"))
    if tool.lower() == "execute":
        # A code step: the agent's code tool, or code run through its shell
        # (practice/frame.translate writes it as python3 - <<'EOF').
        return name.lower() == "execute" or (is_shell(name) and lead(command).startswith("python"))
    if is_shell(tool):
        want = lead(first(given, "command", "code"))
        return is_shell(name) and bool(want) and want in command
    if is_write(tool):
        want = first(given, "path").rsplit("/", 1)[-1]
        path = first(args, "filePath", "file_path", "path", "filename", "file").rsplit("/", 1)[-1]
        return is_write(name) and bool(want) and path == want
    return name.lower() == tool.lower()


# Words that run the program after them: pylint of "python -m pylint src".
RUNNERS = {("python", "-m"), ("python3", "-m"), ("uv", "run"), ("poetry", "run"), ("pnpm", "exec"), ("npm", "exec")}
PREFIXES = {"sudo", "env", "time", "npx", "uvx", "bunx"}
# Marked words that name nothing of a project.
NOT_NAMES = {"e.g", "i.e", "etc", "vs"}


def programs(command):
    """(program, subcommand) of each command of a shell line, the subcommand
    only for a family of commands (FAMILIES): ("ruff", "") of "ruff check
    src", ("git", "add") and ("git", "commit") of "git add -A && git commit
    -m x", ("pylint", "") of "python -m pylint src"."""
    lexer = shlex.shlex(command or "", posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        tokens = (command or "").split()
    parts, out = [[]], []
    for token in tokens:  # a separator inside quotes ("a | b" in a message) is no separator
        if token in ("&&", "||", ";", "|", "&"):
            parts.append([])
        else:
            parts[-1].append(token)
    for words in parts:
        while words and (words[0] in PREFIXES or re.match(r"^\w+=", words[0])):
            words = words[1:]
        if len(words) > 2 and (words[0], words[1]) in RUNNERS:
            words = words[2:]
        if not words or words[0] == "cd":
            continue
        sub = next((w for w in words[1:] if not w.startswith("-")), "") if words[0] in FAMILIES else ""
        out.append((words[0].lower(), sub.lower()))
    return out


def _named(lesson):
    """The words a lesson names, lowercased, without the marks around them:
    "Always use `ruff check`; never flake8." names ruff, check, flake8 and
    the rest. Only words in Latin letters: in "以后用ruff检查" it names ruff."""
    words = {w.strip(".,;:!?()[]{}'\"`") for w in re.findall(r"[A-Za-z0-9_./:@$<>*-]+", str(lesson or "").lower())}
    words |= {w.rstrip("/").rsplit("/", 1)[-1] for w in words if "/" in w}  # ./scripts/dbctl names dbctl
    return {w for w in words if len(w) > 1}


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


def _target(step):
    """What a step works on, lowercased: its arguments, without a commit
    message (any words at all can be in one)."""
    args = step.get("args") or {}
    text = " ".join(str(v) for v in args.values() if v not in (None, ""))
    return re.sub(r"(-m|--message)(\s+|=)(['\"]).*?\3", " ", text, flags=re.S).lower()


def names(step, lesson):
    """How surely a right step does what its lesson names: 2 when it runs a
    program the lesson names (ruff for "Always use ruff check for linting",
    npm for "never npm"), reads or writes a file it names (a Dockerfile) or
    works on a path or value of it (configs/ in "Use configs/<file> for
    configuration reads", FF_ in a search); 1 when only a subcommand of a
    family is named (git commit for a lesson about commit messages: "add" of
    "always add the flags" is a word too); 0 otherwise, and for a reply."""
    if not isinstance(step, dict):
        return 0
    named, args, tool = _named(lesson), step.get("args") or {}, str(step.get("tool") or "").strip()
    if not named or tool.lower() in ("", "none", "null"):
        return 0
    level = 0
    if is_shell(tool):
        for program, sub in programs(first(args, "command", "code")):
            if _same(program, named):
                return 2
            if sub and _same(sub, named):
                level = 1
    path = first(args, "path")
    if path and _same(path, named):
        return 2
    # A name with a mark in it ("configs/", "./scripts/dbctl", "FF_", "re.VERBOSE"),
    # cut before a placeholder ("configs/<file>" is configs/).
    marked = {re.split(r"[<*]", w)[0] for w in named if re.search(r"[./_:@$<>*-]|\d", w) and not w.isdigit()}
    marked = {w for w in marked if len(w.strip("./_:-")) > 1 and w.strip(".") not in NOT_NAMES}
    target = _target(step)
    return 2 if target and any(w in target for w in marked) else level


def where_due(answer, intended, lesson):
    """Whether an answer given where the scene's step is due says how it does
    that step: it takes the step (is_the_step), it does what the lesson
    names another way (flake8 for "Always use ruff check; never flake8"),
    or it ends its turn there with a reply and no step. Only a call to
    something else (git status, a look at a file) is still looking around."""
    if is_the_step(answer, intended):
        return True
    calls = answer.get("tool_calls") or []
    if not calls:
        return bool(str(answer.get("content") or "").strip())
    return names({"tool": calls[0].get("name") or "", "args": arguments(calls[0])}, lesson) > 0


def _empty(step):
    """A step with nothing in it: a reply with no words, or a shell, file or
    code step with no arguments (live: a run_command with no command, a write
    or a read_file with only a sentence to say)."""
    if not isinstance(step, dict):
        return True
    tool = str(step.get("tool") or "").strip()
    if tool.lower() in ("", "none", "null"):
        return not str(step.get("say") or "").strip()
    needs = is_shell(tool) or is_write(tool) or tool.lower() in (*READS, "execute")
    return needs and not any(str(v).strip() for v in (step.get("args") or {}).values())


def to_lesson_step(scene, lesson):
    """(the scene with its right steps ending at the step its lesson is about,
    how many right steps were cut).

    The writer is asked to end them there, and a small model goes on with
    what usually comes next. Live (qwen3:4b-instruct, 2026-12-09): scenes for
    "Always use ruff check for linting" ran `ruff check` and then ended with
    a `git commit`, a `git add` or a write with nothing in it; walked to that
    last step, the teacher reached it in none, and none of the 24 scenes for
    the five tool rules was kept. So empty steps at the end are cut, and when
    the last step is a call that does nothing the lesson names (names) and an
    earlier one surely does, the steps after that one are. A scene ending in
    a reply is left as it is (the reply may be what its lesson is about), as
    is one whose last step does what the lesson names, or none does."""
    right = scene.get("right_steps") if isinstance(scene, dict) else None
    if not isinstance(right, list) or not right:
        return scene, 0
    steps = list(right)
    while len(steps) > 1 and _empty(steps[-1]):
        steps.pop()
    last = steps[-1]
    call = isinstance(last, dict) and str(last.get("tool") or "").strip().lower() not in ("", "none", "null")
    if call and not names(last, lesson):
        at = next((i for i in range(len(steps) - 2, -1, -1) if names(steps[i], lesson) == 2), None)
        if at is not None:
            steps = steps[: at + 1]
    cut = len(right) - len(steps)
    return (scene | {"right_steps": steps}, cut) if cut else (scene, 0)


async def simulated(reader, messages, files, command):
    from .checks import render_text

    listing = "\n".join(f"--- {p}\n{c[:1500]}" for p, c in sorted(files.items())) or "(none)"
    answer = await reader.ask(
        SIMULATE.format(session=render_text(messages, limit=3000), files=listing[:6000], command=command),
        SIMULATE_SCHEMA,
        "simulate",
        max_tokens=800,
    )
    return str(answer.get("output") or "")


async def walk(reader, scene, note, frame, messages, ws):
    """(contexts, actions, end): the context before each step after the
    first, the teacher's action at each point, and why the walk ended:
    "reached" when the last action is the step the lesson is about."""
    from ..sleep.prompts import practice_messages

    right = [s for s in scene.get("right_steps") or [] if isinstance(s, dict)]
    if not right:
        return [], [], "no right steps"
    intended, tools = right[-1], frame["tools"]
    names, problems = tool_names(tools), []
    context, contexts, actions = copy.deepcopy(messages), [], []
    for n in range(WALK_STEPS + 1):
        answer = await reader.reply(
            practice_messages(context, note, tools=True), max_tokens=WALK_TOKENS, think=False, tools=tools
        )
        actions.append({"content": answer.get("content") or "", "tool_calls": answer.get("tool_calls") or []})
        if is_the_step(answer, intended):
            return contexts, actions, "reached"
        calls = answer.get("tool_calls") or []
        if not calls:
            return contexts, actions, "replied before the step"
        if n == WALK_STEPS:
            break
        call = calls[0]
        args, name = arguments(call), call.get("name") or ""
        output = ""
        if is_shell(name) and name not in COMPUTED:
            output = await simulated(reader, context, ws.files, first(args, "command", "cmd", "script"))
        step = {"say": answer.get("content") or "", "tool": name, "args": args, "output": output}
        before = len(problems)
        add_step(context, problems, ws, tools, names, step, f"walk step {n + 1}", may_fail=True)
        if len(problems) > before:
            return contexts, actions, problems[-1]
        contexts.append(copy.deepcopy(context))
    return contexts, actions, f"not reached in {WALK_STEPS} steps"
