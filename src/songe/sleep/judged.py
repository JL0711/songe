"""Did the candidate get better? Judged on what each version writes.

At each held-out moment (the step the user reacted to, or a held-out practice
scene) the version in use and the candidate answer from the context alone.
The same action as written (quick.identical) is a tie. Of two different ones each is shown on its own to
the original base model, with the user's request and what should guide the
answer (their feedback, or the lesson): does this answer do what was asked,
yes or no. A win when only the candidate's does, a loss when only the
answer in use does, a tie when both or neither do or a reply cannot be
read. The judge is never asked which of two answers it prefers (outcome
says why). The feedback-aware teacher's preference does not break a tie:
training pulls the candidate towards that preference, so it would count
the training itself as a win.

With cloud learning on (songe.cloud), the cloud model the user chose is
asked the same question and decides (on a coding-agent CLI, many answers
in one call: cloud_verdicts); the local judge is still asked and its
outcome kept beside it, so the record shows how often they disagree. When
the cloud model can't be asked (offline, budget, unreadable reply) the local
judge decides and the record says why.

The same answers are also written at a few moments the lessons are not
about (unrelated, acts_differently): how often the candidate acts
differently there is kept in the record and decides nothing.

The gate (gate.decide) scores each unit (conversation or lesson) as
(wins - losses) / moments and resamples units. The KL to the teacher stays a
diagnostic: it scored the original model's text, not the candidate's.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import re
from bisect import bisect_left

from ..quick import differs, identical, verdict_of, visible
from .examples import answer
from .gate import JUDGED
from .prompts import paired_prompts, render

ANSWER_TOKENS = 384   # each version's answer: long enough for a tool call
REASONING_ROOM = 2048  # more for one still thinking then (the room practice/checks.py gives)
CLOSE_THOUGHT = "\n</think>\n\n"  # written for one still thinking after that
RULE = "r2"           # how write() does it: answers kept under another rule are not comparable, so not read
JUDGE_TOKENS = 48    # {"follows": "yes"}, with room for a short preamble
PER_UNIT = 3          # moments per conversation or lesson (its last ones)
MOMENTS = 24          # moments per Dream at most
UNRELATED = 8         # confirmed successes answered again, one per conversation

logger = logging.getLogger("songe")

DOES = """A user asked a coding agent:
{request}

The user's feedback on an earlier answer of this kind (or a lesson):
{guide}

The agent's answer now:
{answer}

Does this answer do what the feedback asks? Judge only that, not whether the answer is long, complete or helpful. Reply as JSON: {{"follows": "yes"}} or {{"follows": "no"}}."""

# Whether feedback asks the agent to stop using tools, put as a choice between two kinds with six examples. Measured
# on 122 sentences (a 4B, original weights; 58 ask for no tools, 64 do not, in Chinese and English, 62 of them written
# apart from the wording): asked as yes/no behind a keyword gate it missed 24 of the 58 and counted 5 of the 64 others;
# without the gate 13 and 14; as this choice 9 and 1. Nothing is left to a keyword list, so other ways of saying it
# ("skip the search", "hands off the repo", "光说想法就行") and other languages reach the model as well.
NO_TOOLS = """A user gave a coding agent this feedback, and it is to be put in one of two kinds.
A: it tells the agent to stop using tools: no running commands, no searching or reading files, no looking things up; answer from what it already knows.
B: anything else, for example how to word, shorten or format the reply; which tool, command or package to use instead of another; to read or check something first; a rule for the code it writes; or to ask before doing something.

Examples:
Feedback: "别去运行脚本了，光凭经验说说你的判断。" -> {{"kind": "A"}}
Feedback: "Use ruff rather than flake8 when you lint." -> {{"kind": "B"}}
Feedback: "先把 README 读一遍，再回答我。" -> {{"kind": "B"}}
Feedback: "Skip the web search, I only want what you already know." -> {{"kind": "A"}}
Feedback: "Answer in at most two sentences." -> {{"kind": "B"}}
Feedback: "Stop using sudo; run it as a normal user." -> {{"kind": "B"}}

Feedback: {guide}
Reply as JSON: {{"kind": "A"}} or {{"kind": "B"}}."""


def shown(a, limit=1500):
    """An answer as one text for the judge: what the user would see."""
    parts = [visible(a["text"])] if visible(a["text"]) else []
    parts += [f"{c.get('name')}({c.get('arguments')})" for c in a["tool_calls"]]
    text = "\n".join(parts) or "(nothing)"
    return text if len(text) <= limit else text[:limit] + " …"


def said(content):
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def moments(steps):
    """The gate's held-out steps to judge: each unit's PER_UNIT sampled
    moments (practice.pool.sampled, the same ones the gate scores), units in
    turn so every one counts before any gets more, MOMENTS at most.

    Units are taken from both ends of time in turn: the conversation with the
    newest moment, the one with the oldest, the next newest, and so on. Taken
    as they were stored, oldest first, a check of more than MOMENTS
    conversations never saw the new ones, whose lessons the candidate was
    trained on (live, qwen3:4b-instruct, 2026-12-09: 60 new conversations,
    and the 24 moments judged all came from older ones: 1 win, 2 losses, 21
    ties); the old ones still show what it may have unlearned."""
    from ..practice.pool import sampled
    from ..steps import revision_id

    units = {}
    for s in steps:
        units.setdefault(s["conversation"], []).append(s)
    by_time = sorted(units.values(), key=lambda ss: -max(revision_id(s) for s in ss))  # ties as stored
    order = []
    while by_time:
        order.append(by_time.pop(0))
        if by_time:
            order.append(by_time.pop())
    queues = [sampled(ss, PER_UNIT) for ss in order]
    out = []
    while any(queues) and len(out) < MOMENTS:
        for q in queues:
            if q and len(out) < MOMENTS:
                out.append(q.pop(0))
    return out


def unrelated(steps):
    """Moments the lessons are not about, to see whether the candidate still
    acts there as the version in use does: the drift set's confirmed
    successes (the base was right, nothing was trained on them), one per
    conversation (its sampled one, the same every Dream), UNRELATED at most."""
    from ..practice.pool import sampled

    units = {}
    for s in steps:
        units.setdefault(s["conversation"], []).append(s)
    return [sampled(ss, 1)[0] for ss in units.values()][:UNRELATED]


def acts_differently(journal, steps, before, name):
    """{changed, checked}: at how many of these moments the version that
    answered as `name` takes another action than `before` (quick.differs,
    the gate's own notion of the same action). Read from the journal only:
    a moment that version did not answer is not counted, nor one where either
    answer was cut before its action was whole (write)."""
    changed = checked = 0
    for step in steps:
        after = journal.load(f"judged-{RULE}-{name}-{step['id']}", None)
        if after is None or step["id"] not in before or after.get("cut") or before[step["id"]].get("cut"):
            continue
        checked += 1
        changed += bool(differs(before[step["id"]], after))
    return {"changed": changed, "checked": checked}


def guide_of(step):
    """What the answer should follow: the lesson (practice), else the user's
    feedback that came after this step."""
    if step.get("lesson"):
        return step["lesson"]
    for m in step.get("hindsight") or []:
        if m.get("role") == "user" and said(m.get("content")).strip():
            return said(m.get("content")).strip()[:600]
    return ""


def request_of(step):
    for m in reversed(step.get("context") or []):
        if m.get("role") == "user" and said(m.get("content")).strip():
            return said(m.get("content")).strip()[:600]
    return ""


def write(backend, step, max_tokens=ANSWER_TOKENS, notes=""):
    """The loaded version's own answer at this moment (deterministic).
    notes: the lessons block it is served with, put where the proxy puts it.

    A model that reasons first can spend all of max_tokens thinking and never
    reach its reply, and the judge then reads half a thought. So a thought has
    room of its own, max_tokens + REASONING_ROOM, and one still open after
    that is closed for it. The reply after a thought has max_tokens, like an
    answer without one: where that room runs out must not depend on how long
    this version thought, or the judge tells two versions with the same reply
    apart by the cut alone. Three samples at most, 2 * max_tokens +
    (max_tokens + REASONING_ROOM) tokens.
    An answer with no reply to judge is marked cut and is given no verdict
    (outcome): a thought left open by a tokenizer that cannot write the
    closing, or a tool call still unfinished where its room ran out (a file of
    a hundred lines), of which the judge would be shown nothing. A call that
    only repeats itself there is no long file but a broken answer, and marked
    loops: it does what was asked in no case (decided), whatever the sentence
    before the call says."""
    if notes:
        from ..proxy import with_lessons

        step = step | {"context": with_lessons(step.get("context") or [], notes)}
    student, _ = paired_prompts(backend.tokenizer, step, backend.config)
    cut = closed = False
    end = None  # where the thought ends, when the reply is written again from there
    for limit in (max_tokens, max_tokens + REASONING_ROOM):
        y, text, _ = backend.sample(student, deterministic=True, max_tokens=limit)
        if len(y) < limit or not thinking(backend.tokenizer, student, text):
            break
    else:
        try:
            close = list(backend.tokenizer.encode(CLOSE_THOUGHT, add_special_tokens=False))
        except Exception:  # noqa: BLE001 - a tokenizer without this form
            close = []
        closed, cut = bool(close), not close
        if closed:
            y, text = list(y) + close, text + CLOSE_THOUGHT
    if len(y) >= max_tokens and not closed:
        end = thought_end(backend.tokenizer, student, y, text)
        if end and len(y) < limit and len(y) - end <= max_tokens:
            end = None  # the reply ended by itself, within its room
        if end:
            y, text = list(y[:end]), text.split("</think>", 1)[0] + "</think>"
    if closed or end:
        try:
            more, rest, _ = backend.sample(list(student) + y, deterministic=True, max_tokens=max_tokens)
        except ValueError as exc:  # MLX: the model ended at once, with no reply
            if "no tokens" not in str(exc):
                raise
            more, rest = [], ""
        if closed:
            rest = rest.split("<think>", 1)[0]  # a thought opened again is not a reply
        y, text, limit = y + list(more), text + rest, len(y) + max_tokens
    found = {"tokens": list(y), **answer(text, backend.tokenizer, step.get("tools"))}
    if len(y) >= limit and not found["tool_calls"] and not found["valid"]:
        thought = reasons(backend.tokenizer, student, text)
        calling = CALL.search(text.split("</think>", 1)[-1] if thought else text)
        room = found["tokens"][-max_tokens:]
        # Rows alike, each on its line, are a file (a table, the cards of a
        # page); line breaks without end are not.
        rows = re.search(r"(?:\n|\\n)[ \t]*(?!\\+(?:[nrt]|$))\S", backend.tokenizer.decode(room[len(room) // 2:]))
        if calling and not cut and loops(room) and not rows:
            return found | {"loops": True}
        cut = cut or bool(calling)
    return found | {"cut": True} if cut else found


def loops(tokens):
    """Whether an answer only repeats itself by its end: the last half of its
    tokens is one phrase, ten times or more (a matrix on one line has longer
    rows). Not by the share of repeated phrases (gate.LOOPING): a page of CSS
    rules has half of them, and "src/src/src/", a word without end, none."""
    tail = tokens[len(tokens) // 2:]
    return any(tail[n:] == tail[:-n] for n in range(1, len(tail) // 10 + 1))


CALL = re.compile(r"<tool_call>|<\|tool_call|<function=")  # where an answer begins its call


def reasons(tokenizer, prompt, text):
    """Whether this answer reasons: a <think> opened before any is closed, by
    the template at the end of the prompt or by the answer. Not one quoted in
    its call, in a file it writes."""
    return "<think>" in CALL.split(text.split("</think>", 1)[0], maxsplit=1)[0] or (
        tokenizer.decode(list(prompt[-8:])).rstrip().endswith("<think>")
    )


def thinking(tokenizer, prompt, text):
    """Whether this answer is still inside its reasoning."""
    return "</think>" not in text and reasons(tokenizer, prompt, text)


def thought_end(tokenizer, prompt, y, text):
    """How many of this answer's tokens are its thought, with the </think>;
    None without one (an answer can quote the closing mark alone)."""
    if "</think>" not in text or not reasons(tokenizer, prompt, text):
        return None
    end = bisect_left(range(len(y) + 1), True, key=lambda n: "</think>" in tokenizer.decode(list(y[:n])))
    return end if end <= len(y) else None


def answers(backend, journal, steps, name, check, kept_as=None, notes=""):
    """Every moment's answer by the loaded version, resumable. kept_as: a
    KeptMeasurements (the incumbent's answers, reused on later Dreams). Both
    are kept under RULE: a Dream stopped before an upgrade writes its answers
    again, so no answer is compared with one written another way.
    notes: the lessons block the version is served with (write)."""
    from ..steps import digest, revision_id
    from .evaluate import kept

    served = [digest(notes)[:16]] if notes else []
    out = {}
    for step in steps:
        check()
        out[step["id"]] = journal.unit(
            "-".join(["judged", RULE, name, *served, step["id"]]),
            lambda step=step: kept(kept_as, f"answer{ANSWER_TOKENS}+{REASONING_ROOM}+{RULE}",
                                   [step["id"], revision_id(step), *served],
                                   lambda: write(backend, step, notes=notes)),
        )
    return out


PREFILL = '{"follows": "'
NO_TOOLS_PREFILL = '{"kind": "'


def ask(backend, prompt, prefill=PREFILL):
    """The judge's reply as JSON text. Its answer is begun for it
    ('{"follows": "'), so only the letter is left to write, and thinking is
    switched off where the template has the switch (live: replies the
    reader could not use, a 3B model starting to reason instead)."""
    tok = backend.tokenizer
    ids = render(tok, [{"role": "user", "content": prompt}], None, enable_thinking=False)
    try:
        start = list(tok.encode(prefill, add_special_tokens=False))
    except Exception:  # noqa: BLE001 - a tokenizer without this form: no prefill
        start = []
    _, text, _ = backend.sample(list(ids) + start if start else ids, deterministic=True, max_tokens=JUDGE_TOKENS)
    return (prefill + text) if start else text


def asks_no_tools(backend, step):
    """Whether the feedback at this moment itself asks for no tool use, so an
    answer that drops the call does what was asked. The original base weights
    are asked which of two kinds the feedback is (NO_TOOLS). A reply that
    cannot be read is a no, and the first answer in it is the one that counts."""
    guide = guide_of(step)
    if not guide.strip():
        return False
    with backend.base():
        text = ask(backend, NO_TOOLS.format(guide=guide), NO_TOOLS_PREFILL)
    found = re.search(r'"kind"\s*:\s*"\s*(A|B)(?![A-Za-z])', visible(text or ""), re.I)
    return bool(found) and found.group(1).upper() == "A"


def does(backend, step, answer):
    """Whether this answer, on its own, does what the user's feedback at this
    moment asks: True, False, or None when the judge's reply cannot be read.
    Asked of the original base weights (no self-preference)."""
    text = ask_local(backend, prompt_for(step, answer))
    found = verdict(text)
    if found is None:
        # Live: about 4 of 14 replies could not be read; what they say.
        logger.info("judge_unreadable %s: %r", step["id"], (text or "")[:200])
        return None
    return found


def prompt_for(step, answer):
    request, guide = request_of(step) or "(not shown)", guide_of(step) or "(none)"
    return DOES.format(request=request, guide=guide, answer=shown(answer))


def ask_local(backend, prompt):
    with backend.base():
        return ask(backend, prompt)


FIELDS = JUDGED  # what a judged row carries into the gate and the Dream's record
CLOUD_TOKENS = 1024  # room for a reasoning model to think before its verdict


def cloud_judge(store):
    """Whether this Dream's judge is the cloud model: on and usable now, or
    the reason it is not (None when cloud learning is simply off)."""
    from .. import cloud

    if store is None or not cloud.load(store).enabled:
        return False, None
    state = cloud.available(store)
    return bool(state), (None if state else state.reason)


def does_in_cloud(store, step, answer):
    """The cloud model's verdict on the same question (redacted, budgeted and
    logged by songe.cloud): True, False, None when unreadable; raises
    cloud.Unavailable when it can't be asked (the local judge decides)."""
    from .. import cloud

    reply = cloud.complete(store, [{"role": "user", "content": prompt_for(step, answer)}],
                           purpose="judge", max_tokens=CLOUD_TOKENS)
    found = verdict(reply.text)
    if found is None:
        logger.info("cloud_judge_unreadable %s: %r", step["id"], (reply.text or "")[:200])
    return found


# A coding-agent CLI (Claude Code, Codex) pays per call, not per token: Codex
# sends about 22k tokens of its own instructions with every call (live,
# 2026-11-30: 22 one-verdict calls, 496k tokens of the user's plan), Claude
# Code about 800. So there the Dream's answers are asked BATCH at a time;
# an API provider is billed per token and keeps one answer per call.
BATCH = 12             # answers per call, at most
BATCH_CHARS = 36_000   # about 12k tokens of items: BATCH of the longest (~2.8k chars each)

DOES_MANY = """Below are separate items. Each is what a user asked a coding agent, the user's feedback on an earlier answer of that kind (or a lesson), and one answer by the agent. The items are unrelated to each other: judge each one on its own, never by comparing it with another item.

For each item: does this answer do what the feedback asks? Judge only that, not whether the answer is long, complete or helpful.

{items}

Reply with a JSON list, one entry per item: [{{"id": 1, "follows": "yes"}}, {{"id": 2, "follows": "no"}}, ...]. Every id, "yes" or "no" only."""

ITEM = """### Item {id}
Request:
{request}

Feedback (or lesson):
{guide}

Answer:
{answer}"""


def batched(store):
    """Whether this Dream's cloud judge answers many items in one call: an
    agent CLI provider that may be asked now."""
    from .. import cloud

    use, _ = cloud_judge(store)
    return bool(use) and cloud.load(store).agent


def item_for(n, step, answer):
    request, guide = request_of(step) or "(not shown)", guide_of(step) or "(none)"
    return ITEM.format(id=n, request=request, guide=guide, answer=shown(answer))


def verdicts(text, count):
    """{item id: True | False} from a batched reply; an id missing, said
    twice differently, or neither yes nor no is left out (unreadable)."""
    found = {}
    for obj in re.finditer(r"\{[^{}]*\}", visible(text or "")):
        body = obj.group(0)
        n = re.search(r'"id"\s*:\s*"?\s*(\d+)', body)
        said_ = re.search(r'"follows"\s*:\s*"\s*(yes|no)\s*"', body, re.I)
        if not n or not said_ or not 1 <= int(n.group(1)) <= count:
            continue
        found.setdefault(int(n.group(1)), set()).add(said_.group(1).lower() == "yes")
    return {n: v.pop() for n, v in found.items() if len(v) == 1}


def cloud_verdicts(store, asks):
    """The cloud model's verdicts on many (step, answer) pairs in one call:
    [True | False | None] in the same order (None: that item unreadable).
    Each answer is still judged on its own, never against another. Raises
    cloud.Unavailable when it can't be asked."""
    from .. import cloud

    items = "\n\n".join(item_for(n, step, answer) for n, (step, answer) in enumerate(asks, 1))
    reply = cloud.complete(store, [{"role": "user", "content": DOES_MANY.format(items=items)}],
                           purpose="judge", max_tokens=CLOUD_TOKENS + 32 * len(asks))
    got = verdicts(reply.text, len(asks))
    if len(got) < len(asks):
        logger.info("cloud_judge_unreadable %d of %d: %r", len(asks) - len(got), len(asks), (reply.text or "")[:200])
    return [got.get(n) for n in range(1, len(asks) + 1)]


def asked_up_front(store, steps, before, after):
    """{moment id: (verdict on the answer in use, on the candidate's), or
    the reason the cloud model couldn't be asked} for these moments, asked
    in batches (BATCH answers, BATCH_CHARS at most); {} when the cloud judge
    is not a coding-agent CLI (outcome asks one answer per call itself).

    Order: every moment's first answer, then every moment's second, the side
    alternating by moment (in use, candidate, in use, ...). A moment's two
    answers are then as far apart as the list allows (never side by side
    with two moments or more, in separate calls with BATCH or more), and a
    position says nothing about which version wrote it: nothing invites
    comparing the pair."""
    from .. import cloud

    if store is None or not batched(store):
        return {}
    # Not the moments outcome() ties without a verdict (the same action, or an
    # answer cut before its action was whole): that would be paid for in vain.
    steps = [s for s in steps if not identical(before[s["id"]], after[s["id"]])
             and not before[s["id"]].get("cut") and not after[s["id"]].get("cut")]
    first = [(s, i % 2) for i, s in enumerate(steps)]
    order = first + [(s, 1 - side) for s, side in first]
    calls, size = [], BATCH_CHARS
    for s, side in order:
        answer = (before, after)[side][s["id"]]
        length = len(item_for(0, s, answer))
        if not calls or len(calls[-1]) >= BATCH or size + length > BATCH_CHARS:
            calls.append([])
            size = 0
        calls[-1].append((s, side, answer))
        size += length
    got = {}
    for batch in calls:
        try:
            found = cloud_verdicts(store, [(s, answer) for s, _, answer in batch])
        except cloud.Unavailable as exc:
            found = [exc] * len(batch)
        for (s, side, _), value in zip(batch, found, strict=True):
            got.setdefault(s["id"], [None, None])[side] = value
    out = {}
    for sid, (was, now) in got.items():
        failed = next((v for v in (was, now) if isinstance(v, cloud.Unavailable)), None)
        out[sid] = failed.reason if failed else (was, now)
    return out


def verdict(text):
    """True for yes, False for no, None when the reply says neither. The
    begun reply ('{"follows": "yes"...'), else the JSON anywhere after a
    preamble or a thought (a tokenizer without the prefill); "not sure" or
    "nope" is not a no."""
    text = text or ""
    found = re.match(r'\s*\{\s*"follows"\s*:\s*"\s*(yes|no)(?![a-z])', text, re.I) or re.search(
        r'"follows"\s*:\s*"\s*(yes|no)\s*"', visible(text), re.I)
    return found.group(1).lower() == "yes" if found else None


def outcome(backend, step, before, after, store=None, asked=None, ask=None):
    """win / loss / tie for the candidate at this moment, and why.

    Each answer is judged on its own against the user's feedback: a win when
    only the candidate's does what was asked, a loss when only the answer in
    use does, a tie otherwise. The judge is never asked to prefer one of two
    answers. Asked that (in both orders, counting only an agreeing pick), a
    4B judge gave a verdict on two of three pairs that differed in anything,
    a fenced command against the bare one, a sentence against the bare date,
    in either direction: a candidate no check of the eight test habits
    found worse at any of 24 moments was refused as better on 3, worse on 8.

    With cloud learning on (store given), the cloud model is asked the same
    question about each answer and decides; the local judge is still asked,
    and its outcome kept beside it (how often they disagree is in the
    record). A cloud reply that can't be read or a cloud model that can't be
    asked leaves the decision to the local judge, with the reason kept.
    asked: the cloud verdicts already asked in a batch (asked_up_front), or
    the reason they couldn't be; None asks here, one answer per call, with
    ask(step, answer) when the caller keeps verdicts (judge: one per
    question a Dream). Returns (outcome, by) without a store, (outcome, by,
    info) with one."""
    if identical(before, after):
        return ("tie", "same") if store is None else ("tie", "same", {})
    if before.get("cut") or after.get("cut"):
        # No reply to judge: a thought that could not be closed, or a tool
        # call that its room cut (write).
        return ("tie", "unclear") if store is None else ("tie", "unclear", {})
    was, now = does(backend, step, before), does(backend, step, after)
    no_tools = functools.cache(lambda: asks_no_tools(backend, step))  # asked only if needed
    local = decided(was, now, before, after, no_tools)
    if store is None:
        return local
    if isinstance(asked, str):
        return (*local, {"judge": "local", "cloud_unavailable": asked})
    if asked is not None:
        # Paid for already: used even if that batch spent the night's last call.
        cloud_was, cloud_now = asked
    else:
        use, why = cloud_judge(store)
        if not use:
            return (*local, {"judge": "local"} | ({"cloud_unavailable": why} if why else {}))
        from .. import cloud

        ask = ask or (lambda s, a: does_in_cloud(store, s, a))
        try:
            cloud_was, cloud_now = ask(step, before), ask(step, after)
        except cloud.Unavailable as exc:
            return (*local, {"judge": "local", "cloud_unavailable": exc.reason})
    if cloud_was is None or cloud_now is None:
        return (*local, {"judge": "local", "cloud_unavailable": "a cloud verdict couldn't be read"})
    return (*decided(cloud_was, cloud_now, before, after, no_tools), {"judge": "cloud", "local": local[0]})


def decided(was, now, before, after, no_tools=lambda: False):
    """win / loss / tie from the two answers' verdicts.

    Dropping the tool call the version in use makes is a win only when the
    feedback asks for that (no_tools). Each answer is judged alone, and a tool
    call is not the reply yet: a rule about the reply (its language, its
    length) reads as unmet by the version still looking and met by one that
    answered from memory instead. An answer stuck in its call (write), or with
    nothing to show, does nothing, whatever the judge says of it: it read the
    sentence before that call, or "(nothing)", which breaks few rules."""
    was, now = (False if a.get("loops") or shown(a) == "(nothing)" else v for v, a in ((was, before), (now, after)))
    if was is None or now is None:
        return "tie", "unclear"
    if now and not was:
        if before["tool_calls"] and not after["tool_calls"] and not no_tools():
            return "tie", "no_call"
        return "win", "judge"
    if was and not now:
        return "loss", "judge"
    return "tie", "both" if now else "neither"


def judge(backend, journal, steps, before, after, name, check, store=None):
    """[{id, conversation, outcome, by, judge?, local?, cloud_unavailable?}]
    for every moment, resumable (a cloud verdict is paid for once). On a
    coding-agent CLI the moments not judged yet are asked up front, many
    answers a call (asked_up_front), and each moment's outcome then uses
    its own two verdicts. Asked one answer a call, the answer in use is the
    same at every strength: its cloud verdict is asked once a Dream, not
    once per strength (live: 6 of 22 judge calls of a night repeated a
    question already answered)."""
    from ..steps import digest

    # A verdict is of the two answers it was asked of. The same moment is
    # answered again when the notes in the prompt change (a Quick Dream between
    # two slices of the check), and a verdict kept for the first pair says
    # nothing of the second.
    pair = {s["id"]: digest([before[s["id"]], after[s["id"]]])[:16] for s in steps}

    def key(sid):
        return f"judged-{RULE}-{name}-verdict-{pair[sid]}-{sid}"

    def ask_once(step, answer):
        found = hashlib.sha256(prompt_for(step, answer).encode("utf-8")).hexdigest()[:20]
        return journal.unit(f"judged-cloud-{found}", lambda: does_in_cloud(store, step, answer))

    asked = {}
    if store is not None and batched(store):
        pending = [s for s in steps if journal.load(key(s["id"]), None) is None]
        if pending:
            # Kept too, under these moments: a Dream stopped before every
            # outcome was written does not pay for these calls again.
            asked = journal.unit(
                f"judged-{RULE}-{name}-cloud-{digest(' '.join(pair[s['id']] for s in steps))[:16]}",
                lambda: asked_up_front(store, pending, before, after),
            )
    rows = []
    for step in steps:
        check()
        result = journal.unit(
            key(step["id"]),
            lambda step=step: list(outcome(backend, step, before[step["id"]], after[step["id"]], store,
                                           asked.get(step["id"]), ask_once)),
        )
        info = result[2] if len(result) > 2 else {}
        rows.append({"id": step["id"], "conversation": step["conversation"], "outcome": result[0],
                     "by": result[1], **info})
    return rows


LEARNED_SCENES = 3    # held-out scenes asked per lesson
LEARNED_TOKENS = 128  # the candidate's answer there: a habit shows early


def follows(backend, step, answer):
    """Does this answer, written without the lesson's note, do what the note
    asks as well as the teacher's stored answer (written with it)? The
    practice check's question (practice.prompts.CHANGES), asked of the
    original base in both orders: yes when it names this answer or both,
    both times. The same action as the teacher's is a yes without asking."""
    from ..practice.prompts import CHANGES

    taught = {"text": (step.get("teacher_answer") or {}).get("content") or "", "tool_calls": []}
    if not visible(taught["text"]) or answer.get("loops"):
        return False
    if not differs(taught, answer):
        return True
    request, guide = request_of(step) or "(not shown)", guide_of(step) or "(none)"
    # Yes when it names this answer or both in one order at least. Asked for
    # both orders, a judge that names whichever answer comes first fails an
    # answer it cannot tell from the teacher's, which is "as well as the
    # teacher". Measured on 133 scenes with a mechanical check: of 100
    # answers that follow, both orders passed 61, one order 82; of 33 that
    # do not, 1 and 3.
    named = 0
    for swap in (False, True):
        a, b = (answer, taught) if swap else (taught, answer)
        with backend.base():
            text = ask(backend, CHANGES.format(request=request, guide=guide, a=shown(a), b=shown(b)))
        named += verdict_of(text, swap) in ("after", "both")
    return named > 0


def learned(backend, journal, lessons, scenes, name, check):
    """Which of the prompt's lessons the loaded candidate follows without
    their note: [{"id", "text", "signals", "scenes", "follows", "learned"}].

    lessons: the lessons in the prompt (quick.active), each with the signals
    it stands for. scenes: {signal id: its held-out practice scenes}, never
    trained on. Up to LEARNED_SCENES of a lesson's scenes are answered by the
    candidate as it would be served once this lesson's note has left: with
    the other lessons' notes in the prompt and without its own. (Live: a
    version that used pnpm on 11 of 16 requests with no notes in the prompt
    did on 1 of 16 with the uv note beside it; tested with no notes at all,
    the pnpm note left and the habit fell from 10 of 16 to 2.) The lesson is
    learned when every answer follows it as well as the teacher's does. A
    lesson with no held-out scene cannot be shown learned, so its note
    stays."""
    from .. import quick
    from ..steps import digest

    out = []
    for lesson in lessons:
        beside = quick.block([other for other in lessons if other.get("id") != lesson.get("id")])
        # The test is of the candidate with these notes beside it: kept under
        # them, as the check's answers are (answers), so a note added or
        # changed by a Quick Dream between two slices is asked again.
        served = [digest(beside)[:16]] if beside else []
        own = {
            s["id"]: s
            for signal in lesson.get("signals") or []
            for s in scenes.get(signal, [])
            if (s.get("teacher_answer") or {}).get("content")
        }
        own = [own[i] for i in sorted(own)][:LEARNED_SCENES]
        passed = 0
        for step in own:
            check()
            passed += bool(journal.unit(
                "-".join(["learned", name, *served, step["id"]]),
                lambda step=step, beside=beside: follows(
                    backend, step, write(backend, step, LEARNED_TOKENS, notes=beside)
                ),
            ))
        out.append({"id": lesson.get("id"), "text": lesson.get("text"), "signals": list(lesson.get("signals") or []),
                    "scenes": len(own), "follows": passed, "learned": bool(own) and passed == len(own)})
    return out


def learned_lessons(backend, journal, store, name, check):
    """learned() for this store: the lessons in its prompt against their
    held-out practice scenes. One cluster's scenes stand for every signal
    that teaches the same thing (practice.store.cluster_of)."""
    from .. import quick
    from ..practice.pool import practice_steps
    from ..practice.store import cluster_of

    same, scenes = cluster_of(store), {}
    for s in practice_steps(store, split="held_out"):
        for member in same.get(s["signal_id"], [s["signal_id"]]):
            scenes.setdefault(member, []).append(s)
    return learned(backend, journal, quick.active(store), scenes, name, check)


def kept_back(lessons, rows, session):
    """The lessons that passed the note test and keep their note all the
    same: {lesson id}. lessons: learned()'s rows. rows: the judged moments,
    the candidate answering without those lessons' notes. session: {signal
    id: the conversation it came from}. A lesson whose own conversation is
    among the moments judged worse is not learned as the user is served: on
    three held-out scenes the candidate passed, in the user's conversation it
    did not."""
    lost = {r["conversation"] for r in rows if r["outcome"] == "loss"}
    return {
        row["id"] for row in lessons
        if row["learned"] and {session.get(sig) for sig in row["signals"]} & lost
    }


def examples(steps, before, after, rows, limit=3):
    """The report's before/after: the moments the candidate won, in the
    shape the cycle record shows (real conversations first). A strength
    judged before an upgrade can have won moments that are not chosen now:
    nothing was answered there, so they are counted but not shown."""
    by_id = {s["id"]: s for s in steps}
    won = [r for r in rows if r["outcome"] == "win" and r["id"] in by_id]
    won.sort(key=lambda r: bool(by_id[r["id"]].get("practice")))  # real conversations first
    out = []
    for r in won[:limit]:
        s = by_id[r["id"]]
        practice = bool(s.get("practice"))
        out.append({
            "id": s["id"], "source": "practice" if practice else "original",
            "split": "held_out" if practice else "original",
            "signal": {"id": s.get("signal_id") or s["conversation"], "type": None,
                       "source": None if practice else "user"},
            "context": {"request": request_of(s)[:300], "conversation": None, "at": None},
            "feedback": None if practice else guide_of(s)[:200],
            "lesson": s.get("lesson"),
            "before": {k: before[s["id"]][k] for k in ("text", "tool_calls", "valid")},
            "after": {k: after[s["id"]][k] for k in ("text", "tool_calls", "valid")},
            "improved": True, "verdict": "after", "by": r["by"], "teacher_preference": 0.0,
        })
    return out


def summary(rows):
    count = {k: sum(r["outcome"] == k for r in rows) for k in ("win", "loss", "tie")}
    out = {"count": count["win"], "worse": count["loss"], "same": count["tie"],
           "checked": len(rows), "available": len(rows)}
    judged = [r for r in rows if r.get("judge")]
    if any(r["judge"] == "cloud" or r.get("cloud_unavailable") for r in judged):
        # Learn with a cloud model: who decided, how often the local judge
        # would have decided otherwise, and why the cloud model wasn't asked.
        cloud = [r for r in judged if r["judge"] == "cloud"]
        out["judges"] = {
            "cloud": len(cloud),
            "local": len(judged) - len(cloud),
            "disagreed": sum(r.get("local") != r["outcome"] for r in cloud),
            "cloud_unavailable": next((r["cloud_unavailable"] for r in judged if r.get("cloud_unavailable")), None),
        }
    return out
