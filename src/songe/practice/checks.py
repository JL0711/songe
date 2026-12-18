"""Checks a practice scene must pass to be trained on (ported from
scripts/dream/validate.py). Nothing in a scene is ever run: files are only
parsed.

- built: the frame rendered every step (real tools, valid arguments, files
  that exist, edits that apply)
- decision: the scene ends where the agent must act (a user message or a
  tool result is last)
- parses: made-up Python and JSON files parse
- not_copy: no function names or request wording shared with the real
  session it came from (a shared file name alone is not a copy)
- matters (a scene without right steps): shown the scene, its own lesson
  and a distinct lesson from another session, the model picks its own. Asked about a single lesson,
  the model said yes to every scene. With no other session's lesson to
  compare with (a first session), a stock lesson stands in, so the check
  always runs. Not asked of a plain chat's scenes: they never state the
  lesson, and the model then picked "neither" for 165 of 183 good ones.
- changes (a plain chat's scenes): the served model answers the scene twice,
  alone and with the scene's note, and a judge is asked in both orders
  which answer does what the user's feedback asks. Kept when it picks the
  answer with the note in at least one order and the other answer in
  none: the scene is one where the lesson changes what the model does.
  That answer is stored with the scene.
- reached (an agent's scene, practice/walk): the teacher walked the scene
  to the step its lesson is about (its own steps on the way done in the
  scene, nothing run).
- changes (an agent's scene): the same question at its last right step,
  the step the lesson is about, with the agent's tools: the model acting
  alone and acting with the note, judged both ways. "matters" only asked
  whether a scene is about its lesson; scenes that stopped a step before
  the lesson applied (a git diff before the commit message) passed it and
  trained the step before (frontier-arms, 2026-11-27: commit scenes, the
  teacher's next action was the commit 0 times in 9).

Drop codes are the first failed check, in this order (docs/CONTRACTS.md).
"""

import ast
import hashlib
import json
import re
import unicodedata

from ..reading.timeline import clip

GENERIC_NAMES = {"main", "test", "run", "parse", "load", "init", "__init__", "setup", "helper"}

MATTERS_SCHEMA = {
    "type": "object",
    "properties": {
        "why": {"type": "string"},
        "answer": {"type": "string", "enum": ["A", "B", "neither"]},
    },
    "required": ["why", "answer"],
}

MATTERS = """Here is a practice situation for an AI agent. It stops where the agent must choose its next action.

{dream}

Two lessons:
A: {a}
B: {b}

Which lesson is about the agent's next action in this situation? Answer "neither" if neither applies.
Answer with JSON: why (one sentence), then answer (A, B or neither)."""

ORDER = ("built", "decision", "parses", "not_copy", "reached", "matters", "changes")

# Each of the two answers of the changes check, in tokens at most: the same
# room the gate gives an answer it judges (sleep/judged.py).
ANSWER_TOKENS = 384
AGENT_TOKENS = 2048  # an agent's step can be a whole file written
AGENT_SHOWN = 6000  # characters of each answer the judge reads
# A server that reasons first can spend all of that reasoning and return no
# reply. The two answers are then asked again with the reader's reasoning
# switches off, and, where the server ignores those, the way its users ask
# with this much more room. (HOW_ASKED, in the order tried.)
REASONING_ROOM = 2048
HOW_ASKED = ({}, {"think": False}, {"max_tokens": ANSWER_TOKENS + REASONING_ROOM})
FOLLOWS_SCHEMA = {
    "type": "object",
    "properties": {"follows": {"type": "string", "enum": ["A", "B", "both", "neither"]}},
    "required": ["follows"],
}

# Stand-ins for "a lesson from another session" when there is none yet: plain
# coding-agent advice on unrelated subjects.
STOCK_LESSONS = (
    "Write commit messages in the imperative mood, under 72 characters.",
    "Pin dependency versions in the lockfile before a release.",
    "Add a docstring to every public function.",
    "Store timestamps in UTC and convert them only for display.",
    "Give database migrations a matching rollback step.",
)


def render_text(messages, limit=4000):
    """The scene as the agent would see it, minus the system prompt."""
    out = []
    for m in messages or []:
        if m["role"] == "user":
            out.append(f"USER: {m['content']}")
        elif m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                args = json.loads(c["function"]["arguments"] or "{}")
                shown = ", ".join(f"{k}={clip(str(v), 300)!r}" for k, v in args.items())
                out.append(
                    f"AGENT: {m['content'] or ''}\n  calls {c['function']['name']}({shown})".replace(
                        "AGENT: \n", "AGENT:\n"
                    )
                )
            if not m.get("tool_calls"):
                out.append(f"AGENT: {m['content'] or ''}")
        elif m["role"] == "tool":
            out.append(f"  result: {clip(m['content'], 600)}")
    out.append("(the agent acts next)")
    return clip("\n".join(out), limit)


_TRIGRAM_TOKENS = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff]|\w+")


def words(text):
    return set(re.findall(r"[a-z_][a-z0-9_]{2,}", (text or "").lower()))


def trigrams(text):
    norm = unicodedata.normalize("NFKC", (text or "").lower())
    cleaned = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn" and ch != "\u0640")
    w = _TRIGRAM_TOKENS.findall(cleaned)
    return {tuple(w[i : i + 3]) for i in range(len(w) - 2)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


# A definition, not prose: the keyword as a word, then the name, then what
# follows a name in code. Tool output also holds English ("the function the
# agent called"), and "the" was then a shared identifier for every scene.
DEFINITION = re.compile(
    r"\b(?:def|function|fn|class|struct)\s+([A-Za-z_]\w*)"
    r"\s*(?:[(:{<;]|(?:extends|implements)\b)"
)


def identifiers(texts):
    """Function and class names defined in some code."""
    names = set()
    for text in texts:
        names.update(DEFINITION.findall(text or ""))
    return names - GENERIC_NAMES


def parse_error(path, text):
    """None when the file parses or is not a kind we check (Python, JSON)."""
    try:
        if path.endswith(".py"):
            ast.parse(text)
        elif path.endswith(".json"):
            json.loads(text)
    except SyntaxError as e:
        return f"{path}: {e.msg} (line {e.lineno})"
    except (ValueError, MemoryError, RecursionError) as e:  # half an emoji; brackets in brackets without end
        return f"{path}: {str(e) or type(e).__name__}"
    return None


def source_of(items):
    """What the real session showed: its user requests and every bit of code
    the agent read or wrote, for the copy check."""
    requests = [it["content"] for it in items if it["kind"] == "user"]
    code = [it["content"] for it in items if it["kind"] == "tool_result"]
    for it in items:
        for c in it.get("tool_calls") or []:
            code.append(c.get("arguments") or "")
    return requests, code


def copy_evidence(scene, files, requests, code):
    shared = identifiers(code) & (identifiers(files.values()) | words(scene.get("request")))
    # Against each user message on its own: joining them dilutes a copy.
    asked = trigrams(scene.get("request"))
    overlap = max((jaccard(trigrams(r), asked) for r in requests), default=0.0)
    return sorted(shared) + ([f"request overlap {overlap:.2f}"] if overlap > 0.3 else [])


def placebo_for(practice_id, signal, lessons):
    """A deterministic, distinct lesson from another session (a stock lesson
    when there is none) and the prompt order."""
    real = signal["lesson"].strip()
    others = sorted({
        text for session, lesson in lessons
        if session != signal["session"] and (text := lesson.strip()) and text != real
    }) or [text for text in STOCK_LESSONS if text != real]
    h = int(hashlib.sha256(practice_id.encode()).hexdigest(), 16)
    return others[h % len(others)], h % 2 == 0


async def teacher_reply(reader, row, context=None, **how):
    """The served model's answer to the scene (or to `context`, a later
    point of it) with its note shown; with tools, asked for its action."""
    import httpx

    from ..sleep.prompts import practice_messages

    context = row["messages"] if context is None else context
    agent = bool(how.get("tools"))
    how = {"max_tokens": ANSWER_TOKENS} | how
    try:
        return await reader.reply(practice_messages(context, row["teacher_note"], tools=agent), **how)
    except httpx.HTTPStatusError as exc:
        if not 400 <= exc.response.status_code < 500:
            raise
        # A chat template that takes no second user message in a row.
        return await reader.reply(practice_messages(context, row["teacher_note"], merged=True, tools=agent), **how)


def lost_in_reasoning(answer):
    """The reply was cut off with reasoning in it and nothing to show."""
    from ..quick import visible

    return answer["reasoned"] and not answer["finished"] and not visible(answer["content"])


async def two_answers(row, reader, context=None, tools=None):
    """(the served model's answer to the scene, its answer with the note
    shown), asked the way its users ask.

    On a server that reasons first the reasoning can take all of
    ANSWER_TOKENS, and an empty reply made every scene look unchanged: such
    a server got no plain-chat practice at all. Both answers are then asked
    again down HOW_ASKED, and the reader remembers what worked for the scenes
    that follow. An answer asked any other way than the first counts as
    reasoned, so it is judged and not stored to train along."""
    first = getattr(reader, "reply_how", 0)
    context = row["messages"] if context is None else context
    extra = {"tools": tools, "max_tokens": AGENT_TOKENS} if tools else {}
    for how in range(first, len(HOW_ASKED)):
        plain = await reader.reply(context, **({"max_tokens": ANSWER_TOKENS} | HOW_ASKED[how] | extra))
        taught = await teacher_reply(reader, row, context, **(HOW_ASKED[how] | extra))
        if not (lost_in_reasoning(plain) or lost_in_reasoning(taught)):
            break
    reader.reply_how = how
    return plain, taught | {"reasoned": taught["reasoned"] or how > 0}


def acted(answer):
    """An answer as the judge sees it: its text and its tool calls."""
    return {"text": answer["content"], "tool_calls": answer.get("tool_calls") or []}


def whole(answer):
    """All of what an answer shows, to tell two apart: shown() cuts long
    ones, and two writes of one file differed only past the cut (frontier v4:
    29 scenes "same"). Reasoning is not compared: two answers that say and do
    the same are the same."""
    from ..sleep.judged import visible

    calls = [((c.get("function") or c).get("name"), (c.get("function") or c).get("arguments"))
             for c in answer["tool_calls"]]
    return json.dumps([visible(answer["text"] or "").strip(), calls], sort_keys=True)


# Writing systems a user can write in that an English answer has none of;
# Latin letters stand for too many languages to tell them apart by.
SCRIPTS = (
    re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"),  # Chinese, Japanese
    re.compile(r"[\u1100-\u11ff\uac00-\ud7af]"),  # Korean
    re.compile(r"[\u0400-\u04ff]"),  # Cyrillic
    re.compile(r"[\u0370-\u03ff]"),  # Greek
    re.compile(r"[\u0590-\u05ff]"),  # Hebrew
    re.compile(r"[\u0600-\u06ff]"),  # Arabic
    re.compile(r"[\u0900-\u097f]"),  # Devanagari
    re.compile(r"[\u0e00-\u0e7f]"),  # Thai
)
# A language of Latin letters asked for by name, or a translation ("Always
# answer in English.", "翻译成英文"); not the 法文 of 方法文档 (the docs of a
# method) and 语法文件 (a grammar file), nor the 法语 of 语法语义.
TONGUE = re.compile(
    r"\b(?:english|spanish|french|german|portuguese|italian|dutch|turkish|vietnamese|indonesian|translat\w*)\b"
    r"|(?:英|德|西班牙|葡萄牙|意大利|荷兰|土耳其|越南|印尼)[语語文]"
    r"|(?:(?<=[对對]方)|(?<![方语語算]))法(?:[语語]|文(?![件档檔]))"
    r"|翻译|翻譯|翻訳|영어|번역|английск|перев[ео]д",
    re.I,
)
# A line of code written without a fence: a comment, a bracket, a quoted
# string, a keyword or a "name: value" starts it, or a call, an assignment, a
# flag or the end of a statement is in it. So is a name alone, and a command
# or a piece of SQL ("git merge origin/main", "where active order by name")
# with no end or word of a sentence in it.
CODE_LINE = re.compile(
    r"^\s*(?:[#${}\[\]()<'\"/^@]|--|[A-Z]{3,} [A-Za-z0-9./$({\[-]|[\w.-]+:(?: \S+){0,2}$"
    r"|(?:import|from|def|class|return|const|let|var|if|for|while|else|try|export|async|public|private)\b)"
    r"|[;{}\\]\s*$|=>|&&| =|\w\(|://| --?[a-z]|^\s*\S+\s*$"
    r"|^\s*(?:git|docker|kubectl|npm|npx|pnpm|yarn|pip3?|uv|python3?|node|cargo|go|make|brew|apt(?:-get)?|sudo|cd|ls|cp|mv"
    r"|rm|mkdir|curl|ssh|select|insert into|update|delete from|where|order by|group by|(?:left |inner )?join|values|set)"
    r" (?!.*(?:[.!?:]\s*$|\b(?:the|an?|is|are|you|your|it|its|this|that)\b))"
)
# Words kept inside code: a docstring, a block comment.
CODE_DOC = re.compile(r'""".*?"""|\'\'\'.*?\'\'\'|/\*.*?\*/', re.S)
# A message that asks for a commit message, which is English in most projects
# whatever language its author speaks.
COMMIT_MESSAGE = re.compile(
    r"(?<![a-z])commit\s*(?:message|msg|title|信息|说明|說明|消息|描述)|提交(?:信息|訊息|说明|說明|消息|描述)"
    r"|[写寫][^，。\n]{0,6}提交(?:记录|記錄|日志)"
    r"|コミットメッセージ|커밋 ?메시지|сообщени\w* (?:к |для )?коммит",
    re.I,
)
# An answer that starts with such a message, in a block or not: a line with a
# type ("fix(cart): ..."), or one short line that is no bullet, no heading and
# no sentence.
MESSAGE_FIRST = re.compile(
    r"\s*(?:```\w*\s*)?(?:\**(?:feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(?:\([^)\n]*\))?!?: "
    r"|(?![-*#|>])[^\n]{0,100}[^\n.:](?:\n|\s*$))"
)


def prose(text):
    """What a message says in words: without its code, in blocks or inline."""
    text = re.sub(r"```.*?(```|$)", " ", str(text or ""), flags=re.S)
    return re.sub(r"`[^`\n]*`", " ", text)


def latin(answer, script):
    """Whether an answer is words in Latin letters, 40 letters or more beside
    its code (CODE_LINE), with nothing in the writing system script."""
    from ..quick import visible

    text = prose(visible(answer or ""))
    words = [line for line in CODE_DOC.sub(" ", text).splitlines() if not CODE_LINE.search(line)]
    return len(re.findall(r"[A-Za-z]", " ".join(words))) >= 40 and not script.search(text)


def switched(messages, before, after, about):
    """Whether the note takes the answer out of the user's language: their
    last message is in a writing system other than Latin letters (SCRIPTS),
    and the answer with the note (after) is in Latin letters alone, where the
    one without it (before) is not. Never when the message asks for such a
    language by name, or the lesson (about: its words and the feedback it
    came from) is about the language of answers; nor when it asks for a commit
    message, the answer without the note has one in Latin letters with its
    words around it, and the one with the note is that message: "Just the
    commit message, no explanation." leaves it alone, and all its scenes were
    dropped. An explanation of commit messages is checked like any answer."""
    from ..quick import visible
    from ..sleep.judged import said

    last = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    asked = said((last or {}).get("content"))
    if TONGUE.search(f"{about}\n{asked}") or re.search(r"\blanguage\b|语言|語言", str(about), re.I):
        return False
    message = re.search(r"(?<![A-Za-z])[A-Za-z]+(?:\(\S+\))?:?(?: [A-Za-z]+){2,}", visible(before or ""))
    if message and COMMIT_MESSAGE.search(asked):
        # Its first line looks like a message, or is mostly the plain answer's
        # ("Fix duplicate orders caused by repeated callbacks.").
        first = words(visible(after or "").split("\n", 1)[0])
        if MESSAGE_FIRST.match(visible(after or "")) or len(first & words(message[0])) * 2 > len(first):
            return False
    return any(
        len(script.findall(prose(asked))) >= 2 and latin(after, script) and not latin(before, script)
        for script in SCRIPTS
    )


async def changes(row, signal, reader, *, agent=False, frame=None):
    """(kept, why, the answer with the note): does the scene's note change
    what the served model answers, towards the lesson? agent: asked at the
    scene's last right step, with its tools (frame: the scene's, to go on in
    it)."""
    from ..quick import verdict_of
    from ..sleep.judged import shown
    from .frame import at_step
    from .prompts import CHANGES

    walked = (row.get("walk") or {}).get("actions") if agent else None
    said = f"{signal.get('lesson') or ''}\n{signal.get('text') or ''}"
    intended = (row["scene"].get("right_steps") or [{}])[-1] if agent else None
    if walked:
        # The teacher's answer at the step is the walk's last action, and the
        # student is asked the same way at the same point (asked again
        # another way, the teacher went back to looking around: frontier v5,
        # 58 scenes "not both at the step").
        from .walk import WALK_TOKENS

        context = at_step(row)
        plain = await reader.reply(context, max_tokens=WALK_TOKENS, think=False, tools=row.get("tools"))
        taught = {"content": walked[-1]["content"], "tool_calls": walked[-1]["tool_calls"],
                  "finished": True, "reasoned": False}
        if frame:
            context, plain, taught = await at_its_own_step(row, reader, context, plain, taught, intended, said, frame)
    else:
        context = at_step(row) if agent else None
        plain, taught = await two_answers(row, reader, context, row.get("tools") if agent else None)
    before, after = acted(plain), acted(taught)
    why = {"plain": shown(before, 300), "taught": shown(after, 300)}
    if shown(after) == "(nothing)" or whole(before) == whole(after):
        return False, why | {"changes": "same"}, taught
    if not agent and switched(row["messages"], before["text"], after["text"], said):
        # The answer a plain chat's scene trains along, in another language
        # than the user's: it would teach answering them in that one.
        return False, why | {"changes": "another language"}, taught
    if agent:
        from .walk import after_named, all_of_it, is_the_step, way_of, where_due

        # Only what each does at the step the lesson is about is compared: an
        # answer that is still looking around says nothing about how it does
        # that step (live: kept because the teacher committed and the student
        # had not yet, dropped because the teacher looked at the log first).
        # The student's other way of doing it is the mistake the lesson is
        # about, not a look around: the command the lesson says not to use, or
        # a reply that ends the turn without the step (live, qwen3:4b-instruct,
        # 2026-12-09: the teacher ran ./scripts/dbctl history, the student said
        # alembic was missing and stopped, and the only tool scene of 24 that
        # was walked to its step was dropped here).
        # Where the student was followed, plain is what it did in place of the
        # step (at_its_own_step); not in a row that inherit asks again.
        own = frame and "own_steps" in (row.get("walk") or {})
        if not (is_the_step(taught, intended, said) and (own or where_due(plain, intended, said))):
            return False, why | {"changes": "not both at the step"}, taught
        # A lesson that names its program, path or prefix needs no judge where
        # only the answer with the note uses it: `ruff check src` against
        # `flake8 src`, or against a reply that the code is fine. Live
        # (qwen3:4b-instruct, 2026-12-10) the judge was asked about 23 such
        # scenes and kept 13: in 5 it preferred the answer without the step in
        # both orders, in 5 its two orders did not agree. By the lesson alone:
        # the user's words can quote the command that was wrong.
        rule = signal.get("lesson") or ""
        mine, due = way_of(taught, rule), way_of(intended, rule)
        # Not where the words of the call cannot show that it comes in the
        # order the lesson is about: it does the step due after another that
        # the lesson names (`make deploy` for "only after `make test`"), or
        # after another command of its own line (`git commit && npm test`).
        steps = row["scene"].get("right_steps") or []
        if due and due <= mine and not mine & way_of(plain, rule) and not after_named(steps, rule) and all_of_it(taught, intended, rule):
            return True, why | {"changes": "what the lesson names"}, taught
    # The user's own words when there are any: the lesson is a model's
    # reading of them, and a 4B reader's can miss the point ("Just the code."
    # became "ensure all explanatory text is complete").
    guide = clip(signal.get("text") or "", 400).strip() or signal["lesson"]
    limit = AGENT_SHOWN if agent else 1500  # a whole file written, not its first lines
    # Keep the source and current question together. A clipped first user
    # turn loses middle source facts and leaves agent tool results out.
    shown_context = context or row["messages"]
    if agent:
        # An agent's system prompt is its harness's (opencode's or Claude
        # Code's runs 10-30k characters on its own), not evidence about the
        # request: left in, it alone would put most real agent scenes over
        # the limit below.
        shown_context = [m for m in shown_context if m.get("role") != "system"]
    request = json.dumps(shown_context, ensure_ascii=False)
    if len(request) > 24000:
        return False, why | {"changes": "context too long to judge"}, taught
    picks = []
    for swap in (False, True):
        a, b = (after, before) if swap else (before, after)
        answer = await reader.ask(
            CHANGES.format(request=request, guide=guide, a=shown(a, limit), b=shown(b, limit)),
            FOLLOWS_SCHEMA,
            "changes",
            max_tokens=200,
        )
        picks.append(verdict_of(json.dumps(answer), swap))
    why["changes"] = picks
    # One order may come back "neither" or "both" (a 4B judge is unsure in
    # one order for one scene in ten); an order that prefers the answer
    # without the note, or the same position twice, drops the scene.
    return "after" in picks and "before" not in picks, why, taught


async def at_its_own_step(row, reader, context, plain, taught, intended, said, frame):
    """(context, plain, taught) where the two are compared: where the teacher
    took the step, or, when the model without the note did something else
    there, where it comes to the step itself or does another thing in its place
    (walk.on_its_own), if the teacher takes the step there too. The scene is
    then trained from that point, after `own_steps` calls of that model. An
    answer with no text and no call (a model that reasoned until its tokens
    were used up) looks at nothing, and is compared as it is."""
    from ..sleep.prompts import practice_messages
    from .frame import later_steps
    from .walk import act, is_the_step, on_its_own, where_due

    if where_due(plain, intended, said) or not plain.get("tool_calls"):
        return context, plain, taught
    found = await on_its_own(reader, row, acted_on(plain), intended, said, frame)
    if not found:
        return context, plain, taught
    there, own, steps = found
    if steps:
        noted = await act(reader, practice_messages(there, row["teacher_note"], tools=True), row.get("tools"))
        if not is_the_step(noted, intended, said):
            return context, plain, taught
        taught = noted | {"finished": True, "reasoned": False}
        row.update(later=later_steps(row) + steps, step_context=there)
    row["walk"]["own_steps"] = steps
    return there, own, taught


def acted_on(answer):
    return {"content": answer.get("content") or "", "tool_calls": answer.get("tool_calls") or []}


async def check(row, signal, items, reader, lessons, *, plain=False, frame=None):
    """The check results of one scene, its drop code (None when kept) and why.
    plain: a plain chat's scene (see the module docstring). frame: an agent's
    scene's (frame_from_request)."""
    scene, c = row["scene"], {}
    c["built"] = "error" not in scene and not row.get("problems")
    messages = row.get("messages") or []
    c["decision"] = bool(messages) and messages[-1]["role"] in ("user", "tool")
    files = {f["path"]: f["content"] for f in scene.get("files") or []
             if isinstance(f, dict) and isinstance(f.get("path"), str)}
    files.update(row.get("final_files") or {})
    errors = [e for p, t in files.items() if (e := parse_error(p, t or ""))]
    c["parses"] = not errors
    requests, code = source_of(items)
    evidence = copy_evidence(scene, files, requests, code) if c["built"] else []
    c["not_copy"] = not evidence
    c["matters"] = c["changes"] = None
    why = {"parse_errors": errors, "copy_evidence": evidence}
    agent = not plain and bool(scene.get("right_steps"))
    # practice/walk: the teacher walked the scene to the step its lesson is about.
    c["reached"] = (row.get("walk") or {}).get("end") == "reached" if agent and row.get("walk") else None
    if agent and row.get("walk"):
        why["walk"] = row["walk"]["end"]
    if (plain or agent) and all(c[k] for k in ORDER[:4]) and c["reached"] is not False:
        c["changes"], found, taught = await changes(row, signal, reader, agent=agent, frame=frame)
        why.update(found)
        # What a Deep Dream can train this scene along: the answer with the
        # note, unless the server reasons first (the scene's own prompt does
        # not lead into that reasoning).
        if plain and c["changes"] and not taught["reasoned"]:
            row["teacher_answer"] = {"content": taught["content"], "finished": taught["finished"]}
    elif all(c[k] for k in ORDER[:4]) and c["reached"] is not False:
        placebo, real_first = placebo_for(row["id"], signal, lessons)
        real = signal["lesson"]
        a, b = (real, placebo) if real_first else (placebo, real)
        answer = await reader.ask(
            MATTERS.format(dream=render_text(messages, limit=2500), a=a, b=b),
            MATTERS_SCHEMA,
            "matters",
            max_tokens=600,
        )
        c["matters"] = answer.get("answer") == ("A" if real_first else "B")
        why["matters_answer"] = (
            "real" if c["matters"] else "neither" if answer.get("answer") == "neither" else "placebo"
        )
        why["matters_why"] = answer.get("why")
    drop = next((k for k in ORDER if c[k] is False), None)
    return c, drop, why
