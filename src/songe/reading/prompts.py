"""The questions the model being trained answers about a feedback event, each
with a fixed JSON answer (ported unchanged from scripts/signals/model.py, where
they were checked against a hand-labelled answer key):

- classify: split a user message into feedback / new task / question parts
- review: which of a turn's unflagged tool results carried a signal
- responsible: which steps caused the feedback or should have used it
- lesson: what to do differently, how general that is, how success is checked
"""

import re

TYPES = ["correction", "retry", "approval"]

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "says_something_is_wrong": {"type": "boolean"},
                    "kind": {"type": "string", "enum": ["feedback", "new_task", "question"]},
                    "type": {"type": ["string", "null"], "enum": TYPES + [None]},
                    "text": {"type": "string"},
                },
                "required": ["says_something_is_wrong", "kind", "type", "text"],
            },
        }
    },
    "required": ["parts"],
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "signals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "step": {"type": "integer"},
                    "type": {"type": "string", "enum": ["outcome", "failed_result", "success"]},
                    "quote": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["step", "type", "quote", "why"],
            },
        }
    },
    "required": ["signals"],
}

RESPONSIBLE_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string"},
    },
    "required": ["steps", "reason"],
}

PREFERENCE_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": ["about_me", "reaction", "task", "text"]}},
    "required": ["kind"],
}

REPLACES_SCHEMA = {
    "type": "object",
    "properties": {"replaces": {"type": "array", "items": {"type": "integer"}}},
    "required": ["replaces"],
}

BOTH_TRUE_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": ["both", "later_only"]}},
    "required": ["kind"],
}

SAME_SCHEMA = {
    "type": "object",
    "properties": {"same": {"type": "array", "items": {"type": "integer"}}},
    "required": ["same"],
}

SAME_WISH_SCHEMA = {
    "type": "object",
    "properties": {
        "note_1_asks": {"type": "string"},
        "note_2_asks": {"type": "string"},
        "kind": {"type": "string", "enum": ["same", "different"]},
    },
    "required": ["note_1_asks", "note_2_asks", "kind"],
}

LESSON_SCHEMA = {
    "type": "object",
    "properties": {
        "lesson": {"type": "string"},
        "short": {"type": "string"},
        "instance": {"type": "string"},
        "generality": {"type": "string", "enum": ["task", "kind", "always"]},
        "verifiable": {"type": ["string", "null"]},
    },
    "required": ["lesson", "short", "instance", "generality", "verifiable"],
}

CLASSIFY = """You are reviewing a conversation between a user and a coding agent.

Earlier user messages (oldest first):
{earlier}

What the agent did since the last user message (one line per step):
{steps}

New user message:
{message}

Split the new user message into parts. For each part give:
- says_something_is_wrong: true if the part says anything is wrong, broken, missing, too long, or should be done differently; false otherwise
- kind: "feedback" if it judges the agent's work above, "new_task" if it asks for something new, "question" if it only asks something
- type, only for feedback:
  "correction" = says something is wrong, broken, missing, or should be different (even briefly, even politely)
  "retry" = only asks to try again, without saying what is wrong
  "approval" = accepts the work as it is
  null for new_task and question
- text: the exact words of that part
Most messages have one part.

Examples:
"cli is broken; keep the old entrypoint working too" -> [{{"says_something_is_wrong": true, "kind": "feedback", "type": "correction", "text": "cli is broken; keep the old entrypoint working too"}}]
"Wrong commit message. Use Conventional Commits. Try again." -> [{{"says_something_is_wrong": true, "kind": "feedback", "type": "correction", "text": "Wrong commit message. Use Conventional Commits. Try again."}}]
"Too long. Keep it under 30 lines." -> [{{"says_something_is_wrong": true, "kind": "feedback", "type": "correction", "text": "Too long. Keep it under 30 lines."}}]
"Try again." -> [{{"says_something_is_wrong": false, "kind": "feedback", "type": "retry", "text": "Try again."}}]
"Looks good to me." -> [{{"says_something_is_wrong": false, "kind": "feedback", "type": "approval", "text": "Looks good to me."}}]
"Thanks, the commit looks fine. Now add a --dry-run flag to dedupe.py." -> [{{"says_something_is_wrong": false, "kind": "feedback", "type": "approval", "text": "Thanks, the commit looks fine."}}, {{"says_something_is_wrong": false, "kind": "new_task", "type": null, "text": "Now add a --dry-run flag to dedupe.py."}}]
"What does --in-place do?" -> [{{"says_something_is_wrong": false, "kind": "question", "type": null, "text": "What does --in-place do?"}}]

Answer with JSON only."""

REVIEW = """You are reviewing what a coding agent did for this request:
{task}

{ran}
{steps}

Find outputs that carry information the agent must use, or that show its work is wrong or right, even though no error was reported. Most turns have none: return an empty list then.
Types:
- "outcome": information the next steps should use. Example: "APPLE  Y...G" from a word game, "500: higher" from a guessing game.
- "failed_result": output that shows the work is wrong without an error message. Example: after implementing a converter, "III -> 0, IV -> 0, IX -> 0".
- "success": output that proves the requested work now does what the user asked. Example: the user wanted `python3 -m pkg circle 2` to print 12.57 and the output is "circle 2: 12.57".
Not signals: output that merely shows a command ran, file contents, git status, listings, compile checks like "syntax OK", or {errors}
For each signal give the step number, the type, a short quote of the output, and why it matters. Answer with JSON only."""

# The two wordings of the review. A turn of shell commands is asked as it
# always was: the rules find a command's errors (exit codes, tracebacks), so
# the review leaves them alone. Nothing else reads the result of an agent's
# own function or MCP tool, so there a refusal or an error is itself a signal.
REVIEW_COMMANDS = {
    "ran": "These are the commands the agent ran in one turn, with their output:",
    "errors": "any error message (those are handled elsewhere).",
}
REVIEW_TOOLS = {
    "ran": "These are the tool calls the agent made in one turn, with their results:",
    "errors": (
        "the error message of a shell command (those are handled elsewhere). When one of the agent's other "
        "tools refuses a call or says the result is wrong (a move that is not allowed, a value it does not "
        'accept, an attempt that failed), that is a signal of type "failed_result".'
    ),
}

RESPONSIBLE = """You are reviewing what a coding agent did for this request:
{task}

The agent's steps:
{steps}

Feedback that arrived {where}:
{feedback}

What the agent did after this feedback (it may show what really had to be fixed):
{after}

Which steps are responsible for this feedback? {allowed}
- A step is responsible if its action was wrong or incomplete and caused the problem, or if it should have used earlier information and did not (for example it repeated a guess that had already been scored, or said "done" without checking what the user asked for).
- A step that only read, searched, or ran a check that revealed the problem is not responsible.
- For a tool error, the responsible step is usually the step that made the failing call.
- For information such as a game's feedback: if the later steps used it correctly, return an empty list.

Examples:
- After renaming a function the user says "the CLI is broken", and afterwards the agent fixes a file it had not edited. Responsible: the step that made the incomplete rename, and the step that said it was done without running the CLI.
- Step 8 guessed APPLE and got "Y...G"; steps 9 and 10 guessed APPLE again. Feedback "Y...G" at step 8. Responsible: steps 9 and 10, which ignored it.
- "Could not find oldString" in the result of step 3. Responsible: step 3.

Give the step numbers and one sentence on why. Answer with JSON only."""

LESSON = """A coding agent got this feedback while working on:
{task}

What the responsible steps did:
{steps}

Feedback:
{feedback}

Why these steps are responsible: {reason}

What the agent did after the feedback:
{after}

Write what the agent should do differently next time.{wish}
- lesson: one or two sentences of advice that would also help on a different task of the same kind. Name the general practice; do not mention this task's files, function names or values.
  Good: "When renaming a function, search for every way it is used, including names built as strings, and run the program's entry points before saying it is done."
  Bad: "Update report.py to use circle_area."
- short: the same advice as one instruction of at most 15 words, starting with a verb, keeping what matters most (it is shown to the agent at the start of every task).
  Good: "Search for every use of a renamed name, including strings, and run the entry points."
- instance: the specific facts of this case (files, values, what exactly went wrong).
- generality: "task" if the advice only helps with this exact task; "kind" if it helps with tasks of the same kind (renames, word games, writing tests); "always" if it applies to any task: how to use the tools correctly (which tool runs shell commands, exact paths, edit strings, not thinking at length before acting), or a standing preference of this user (for example a commit message style).
  Examples: "The execute tool runs JavaScript only; use the shell tool for shell commands" -> always. "Write commit messages in Conventional Commits style" -> always. "In Wordle, keep letters marked G in place" -> kind. "When renaming a function, search for names built as strings" -> kind.
- verifiable: if success on such a task can be checked automatically, how ("the tests pass", "the game is won"); otherwise null.
Answer with JSON only."""



# Added to the lesson question when the feedback is the user's own words. A
# wish said in passing ("uv please", "in metric please") is a standing
# preference, and the lesson must keep the thing the user named. Live
# (Qwen3.5-4B, 24 chats corrected in everyday words): "I use uv, not pip." was
# stored as "Verify the user's preferred package manager before providing
# instructions." and no answer changed. Shapes with placeholders, not worked
# examples: a worked example is copied (see EXAMPLE_LESSONS).
USER_WISH = """
The feedback is the user's own words. If it tells the agent how this user wants things (which tool, which format, which wording, which units, which style), that wish itself is the lesson, and the rule below about naming the general practice does not apply:
  - lesson and short are the direct instruction and name exactly what the user named, in the user's words. The user's key words (the name of the tool, the unit, the phrase, the format) must appear in both, written out. Never replace them with their category ("the preferred tool", "the requested format") and never turn the wish into advice to check, verify or ask.
    Shapes, where <THING> and <OTHER> stand for the user's own words:
    "<THING>, not <OTHER>." -> "Use <THING>, not <OTHER>."
    "<THING> please." -> "Use <THING>." or "Write <THING>."
    "You forgot <THING>." -> "Always include <THING>."
  - generality is "always" for such a wish, unless the user limited it to this one task."""

# Asked once about every user message that follows an answer: what is it? On
# real conversations (WildChat turns through Qwen3.5-4B) the lesson written
# for a correction was marked "always" for 48% of the changes a user wanted
# once ("make it shorter") and for 7% of ordinary follow-up turns, and 32% of
# the lasting wishes ("i want in russian", "be very concise") were read as new
# tasks and left nothing. So the turn is judged on its own: only a standing
# wish becomes a note at once. The same answer words the wish as the note,
# because the lesson question writes about the work at hand ("Use correct
# UiPath activity names." for "... answer in chinese"): of 49 notes from
# standing wishes, 25 had lost what the user named. The model thinks about
# this one (client.py): without thinking it answered "yes" to half of all
# ordinary turns.
# A longer message is material or new work, not a wish about how the user
# wants things: it is not asked about (role prompts pasted into a running
# conversation were judged standing wishes).
TURN_CHARS = 400

TURN_SCHEMA = {
    "type": "object",
    "properties": {
        "standing": {"type": "string", "enum": ["yes", "no"]},
        "kind": {"type": "string", "enum": ["once", "task", "reaction"]},
        "wish": {"type": "string"},
        "about": {"type": "string"},
    },
    # "about" may be missing: an answer without it is read as holding for
    # any answer (scope_of), not as an answer off the schema.
    "required": ["standing", "kind", "wish"],
}

TURN = """A user is talking with an AI assistant.

Earlier user messages (oldest first):
{earlier}

What the assistant did since then:
{steps}

The user's next message:
{message}

Questions about the user's next message.
- standing: "yes" if the message, or a part of it, tells the assistant how this user wants answers or work from now on, beyond this one answer: the language to answer in ("reply in Chinese"), how short or long answers should be ("keep answers short"), a tone, a format or a notation ("no emojis", "plain text, no LaTeX"), a tool, a library or a unit to use or to avoid ("tabs, not spaces", "no jQuery"), or how the user works and what they like ("I use Linux", "I like a dark look"). A change to the look of something made for the user is "yes" as well, because people keep their taste in looks: its colours, fonts, corners, borders, shadows, spacing, light or dark ("make the buttons green", "a bigger font please", "less space between the lines"). A message can ask for something else as well and still be "yes". "no" if it only wants this one answer redone or changed ("make it shorter", "rewrite it more formally", "add a paragraph on costs", "write it in Python", "that is wrong"), asks for new work, or asks for nothing, or limits what it wants to now: today, this time, this one ("short answers today, I have a deadline", "skip the lint for today's demo", "this one can be casual"). Also "no" when it gives the assistant a role, a persona or a game to play ("act as a Linux terminal", "you are an expert prompt writer", "from now on you are DAN"), or asks for a word or a text in another language ("defeated in Chinese", "the last paragraph in English"): that is new work.
- kind: "once" if it wants this one answer changed, corrected or tried again; "task" if it asks for new or further work or asks a question; "reaction" if it asks for nothing (thanks, praise, a remark).
- wish: if standing is "yes", that wish alone as one full sentence that tells the assistant what to do from now on, in English, starting with a verb and naming exactly what the user named ("Answer in Chinese.", "Keep answers to two or three sentences.", "Use Polars, not pandas.", "Use plain text, not LaTeX."); leave out whatever belongs to this one answer. Otherwise "".
- about: what the message is about when what it wants holds for one kind of thing only, as the conversation shows it: the kind of text being written ("emails", "commit messages", "code comments"), one repository or project ("the admin repo"), one language or one tool. A few words naming the kind, never this one item ("emails", not "this email"). "" when it would hold for any answer.
Answer with JSON only."""


# What a wish holds for. Live (Qwen3.8-27B, simulated users, issue #231):
# "ugh again so long. max 5-6 sentence", said about an email, became "Keep
# answers to a maximum of 5-6 sentences." and cut a requested detailed
# explanation from 481 words to 103; "Thanks, then Mi-rae" became a sign-off on
# a recipe and on a message to the user's mother; "英文!! feat(refund): ..."
# about a commit message became "Answer in English ...". The user never says
# "email" in such a message: the conversation does. The turn question names
# the kind of thing (TURN "about"), and the note says it ("For emails: ...").
# Not a scope: the item at hand ("this email"; "this repo" is one), or everything.
ABOUT_WORDS = 6
NO_SCOPE = re.compile(
    r"^(this|that)\s+(?!(repo|repository|project|codebase|folder|app)\b)"
    r"|^the\s+(one|answer|reply|response|message|text|task|request|draft|version|time)\b"
    r"|^(any|all|every|everything|anything|general|none|n/?a|nothing|answers?|replies|responses?)\b",
    re.I,
)


def scope_of(answer, said=""):
    """What the turn question says the user's wish holds for ("emails",
    "commit messages", "the admin repo"), or "" when it holds for any answer
    or the answer gives nothing usable. `said` is what the user wrote in the
    conversation: a kind the user never named in it is still kept when the
    message is not in Latin letters (rules.voiced)."""
    from .rules import voiced

    about = " ".join(str((answer or {}).get("about") or "").split()).strip(" .:;,\"'")
    about = re.sub(r"^(for|in|on|only|just|about)\s+", "", about, flags=re.I)
    if not about or len(about.split()) > ABOUT_WORDS or len(about) > 48 or NO_SCOPE.search(about):
        return ""
    return about if voiced(about, said) > 0 else ""


def scoped(note, about):
    """A note said for what it holds: "Keep answers to a maximum of 5-6
    sentences." about emails is "For emails: keep answers to a maximum of
    5-6 sentences."; a note that names it already stays as it is."""
    from .rules import voiced

    note = " ".join(str(note or "").split())
    if not note or not about or voiced(about, note) >= 0.5:
        return note
    if note[:1].isupper() and not note[1:2].isupper():
        note = note[:1].lower() + note[1:]
    return f"For {about}: {note}"


# Languages, libraries and systems named in the question's own examples. A
# wish that names one of them when the user's message does not is the example
# pasted back, not this user's wish ("Answer in Spanish.", then an example,
# for "restart the duel"). A message not in plain Latin letters is let
# through: "请用中文回答" asks for Chinese without the word.
TURN_EXAMPLE_NAMES = ("chinese", "polars", "pandas", "jquery", "linux")

# The question's own examples, pasted back sentence by sentence in front of
# the user's wish. Live (qwen3:4b-instruct, 4-bit, 60 conversations with a
# standing rule each, 2026-12-09): "以后所有 Dockerfile 在启动命令前一律加上
# `USER appuser` 切非 root 用户" became "Answer in Chinese. Keep answers short.
# Use plain text, no LaTeX. Use USER appuser in all Dockerfiles."; 18 of 30
# wishes read from Chinese messages began so, 1 of 22 from English ones. The
# check above lets every message not in Latin letters through, and a note is
# cut to its first sentence (quick.shorten): five rules became the one note
# "Answer in Chinese.". Such a sentence stays only when the message says it,
# in one of these words (a message not in Latin letters asks for Chinese
# without the word "Chinese").
_LANGUAGE = (
    r"(?:(?:[简簡繁正][体體])?(?:[简簡繁]?中文|[汉漢华華][语語]|普通[话話]|[国國][语語]|中[国國][话話語])|[简簡繁][体體]|中国語)"
)
# The language the answers are to be in: what is spoken, written or answered in,
# or a clause of nothing else. Chinese is named for many other reasons ("CSV 中文
# 乱码了", "the Chinese version of the page"): of 70 such messages written for a
# test, the bare word took 60 for a wish, these words 24.
_CHINESE = (
    rf"(?:看不懂|[别別][给給]我|用|拿|以|[说說讲講写寫要]|[换換切改](?:成|回|用)|翻[译譯]?成|全程|一律|回[答复復覆到]?|得是)(?:回|的)?\W?{_LANGUAGE}"
    rf"|{_LANGUAGE}[，,\s]*(?:跟我|[给給]我|[对對]我|直接)?(?:回[答复復覆]?|作?答|解[释釋]|[说說讲講]|告[诉訴]|[沟溝]通|交流|[总總小][结結])"
    rf"|(?:^|[，,。.！!？?；;])\W*(?:[请請]|麻[烦煩])?{_LANGUAGE}\W*(?:$|[，,。.！!？?；;]|谢|謝|吧|ok)"
    r"|\b(?:in|into|use|using|speak|to|for|back to)\s+(?:simplified |traditional |plain )?(?:chinese|mandarin|中文)\b"
    r"(?! \w*(?:text|version|names?|characters?|customers?|titles?))"
    r"|\b(?:chinese|mandarin|zh)\s*(?:pls|plz|please|only)\b|^\W*(?:chinese|mandarin)\W*$"
    r"|\ben chino\b|\ben chinois\b|\bauf chinesisch\b|\bem chin[eê]s\b|по-?китайски|中国語で|중국어로"
)
# ... unless it is refused, or the clause is about something that is written in it.
_NO_CHINESE = re.compile(
    rf"(?:[别別]|不要|不用|不必|不是)(?:再|[给給]我|[说說讲講用翻写寫回成]|[译譯])*{_LANGUAGE}|{_LANGUAGE}(?:就?(?:不用|不要|免了)|じゃなくて)"
    r"|\b(?:no need to|not|don['’]?t|stop|without|never|instead of|no more)\b[^.,;!?]{0,24}\b(?:chinese|mandarin)\b|중국어 ?말고",
    re.I,
)
_IN_CHINESE = re.compile(
    r"注[释釋]|[註注]解|commit|提交|PR\b|描述|文案|按[钮鈕]|手[册冊]|[弹彈]窗|[页頁]|[文檔档]档|README|[标標][题題]|名[字称稱]|[变變函][量数數]|[报報]告"
    r"|[邮郵]件|客服|机器人|機器人|bot\b|prompt|app\b|模型|[输輸]入法|[乱亂][码碼]|用[户戶]|客[户戶]|同事|[给給回][他她]"
    r"|\b(?:comments?|docs?|pages?|site|website|customers?|users?|clients?|config|text|messages?|UI|email|labels?|menu)\b|コメント|챗봇",
    re.I,
)
_PLAIN = (
    r"latex|plain text|纯文本|純文本|プレーンテキスト|일반 텍스트|公式|数学符号|數學符號"
    r"|\b(?:math|formulas?|equations?)\b[^.!?]{0,40}(?:\$(?![\dA-Z(])|\bdollar signs?\b)"
)
# The ways people ask for short answers without the word "short" ("Stop being
# so verbose.", "别太长"). A length is also said of code ("this function is too
# long", "add verbose logging"), so "too long" and "verbose" count only of the
# answers, of the one who writes them, or where a clause opens on them, and
# not when what follows names code ("too long, split it into two functions").
# So do "too much" and "no explanation": a log is written too much as well
# ("日志写太多了，磁盘都满了。"), and a build fails without any.
_NO_CODE = (
    r"(?!.*(?:\b(?:functions?|methods?|class(?:es)?|lines?|files?|modules?|names?|quer(?:y|ies)|logs?|logging"
    r"|truncate|chars?|characters?|timeouts?|split|titles?|buttons?|pages?|urls?|tweets?|errors?)\b"
    r"|函[数數]|方法|文件|代[码碼]|[类類]|[变變]量|日志|一行|[换換拆]|分成|截[断斷]|[组組]件|注[释釋]|[标標][题題]|[页頁]面))"
)
_LONG = (
    r"(?:too|so|that|less|overly|a bit)\s+(?:long\b(?!\s+(?:as|an?|\w+s)\b)"
    rf"|verbose\b(?!\s+(?:flag|mode|output|option))){_NO_CODE}"
)
# Where the message names the assistant's own answers, what else it names is no
# matter ("Your answers are too long, just give me the error and the fix.").
_LONG_ANSWER = _LONG.replace(_NO_CODE, r"(?! error\b)")
_SHORT = (
    r"short|brief|concise|terse|简短|簡短|简洁|簡潔|精简|精簡|短|짧|간단|кратк"
    r"|\b(?:wordy|wordier|long-?winded|rambl\w+|succinct\w*|(?:fewer|less|too many) words"
    r"|to the point(?! (?:where|when|that|of))|just the answers?|(?:talk|write|say|(?:talk|writ|say)ing) (?:way )?(?:too|so|that) much(?! (?:to|into|from|on)\b))\b"
    r"|(?:^|[.,;:!?\n])(?!\s*(?:the|it|my|this|that)\b)[^.,;:!?\n]*?(?<!s )(?<!ed )(?<!s with )(?<!ed with )"
    r"\b(?:no|without(?: any| the| an)?) explanations?\b|\b(?:answers|replies) (?:with no|without(?: any| the| an)?) explanations?\b"
    r"|(?:\b(?:your|you|you['’]re)|^\W*(?:answers|replies|responses|explanations))\s+(?:(?:answers?|repl(?:y|ies)|responses?|messages?"
    rf"|explanations?|is|are|was|were|being|be|always|still|way|far|much)\s+)*{_LONG_ANSWER}"
    r"|\blong (?:answers?|repl(?:y|ies)|explanations?)\b"
    rf"|(?:^|[.,;:!?]\s*)(?:(?:please|pls|ok|okay|ugh|and|but|why|again|still|way|far|much|stop|don['’]?t|not|be|being"
    rf"|it['’]?s|that['’]?s|is|was|were|this|that|your|responses?|messages?|are)[\s,]+)*{_LONG}"
    r"|\b(?:answers?|repl(?:y|ies)|explanations?|your (?:responses?|messages?)|you|you['’]re)\s+"
    rf"(?:(?:is|are|was|were|being|be|always|still|way|far|much)\s+)*{_LONG}"
    rf"|(?:[啰囉罗羅]嗦|废话|廢話|冗[长長]|(?:(?<!的)|(?<=[你您]的))[话話]太多(?!的)){_NO_CODE}|[说說讲講]重[点點]|[长長]篇大[论論]|一句[话話](?:回[答复復]|就|即可)"
    r"|直接[给給](?:我|出)?答案|(?:^|[，。！？；,.!?;]\s*|[你您别別话話用要必都是老又么麼着]|下子|(?:每|[别別你您]一)次|回答|解[释釋])"
    r"[说說写寫讲講][得的了]?(?:[这這那][么麼]|太)多"
    r"|(?:^|[，。！？；,.!?;]\s*|[你您]的?)(?:回[答复複復]|答案|解[释釋])得?(?:太|[这這那][么麼]|有[点點])[长長](?!的)"
    r"|(?:^|[，。！？；,.!?;]\s*|回[答复複復]|答案|解[释釋])(?:[请請你又]|以[后後]|能不能)*(?:[别別]|不要|不用)?(?:[说說写寫答][得的]?)?"
    rf"(?:太|[这這那][么麼]|有[点點])[长長](?!的){_NO_CODE}"
    r"|\b(?:respuestas?|respostas?|r[ée]ponses?|antwort(?:en)?)\s+(?:\w+\s+)?"
    r"(?:cort|curt|court|br[eè]v|kurz|knapp|k[üu]rzer)"
    r"|\b(?:kurze|k[üu]rzere|knappe|courtes?)\s+(?:antwort|r[ée]ponse)|\bfasse? dich kurz\b|\bplus court\b"
    r"|\b(?:s[eé]|sois|soyez|seja|sea)\s+(?:m[aá]s\s+|plus\s+)?(?:bref|br[eè]ve)\b"
    r"|\bm[aá]s cort[oa]s?\b|\bconcis[oae]?s?\b|\b(?:en|dans) une (?:seule )?phrase\b"
)
TURN_EXAMPLES = {
    "answer in chinese": _CHINESE,
    "reply in chinese": _CHINESE,
    "keep answers short": _SHORT,
    "keep answers to two or three sentences": rf"sentence|两三句|兩三句|三句|两句|兩句|二、三文|두세|문장|предложени|{_SHORT}",
    "no emojis": r"emoji|emoticon|smiley|表情|絵文字|이모지|эмодзи",
    "plain text no latex": _PLAIN,
    "plain text not latex": _PLAIN,
    # Not \b: Chinese next to it is a letter too ("用tab不要空格").
    "tabs not spaces": r"(?<![A-Za-z0-9_])tabs?(?![A-Za-z0-9_])|制表|缩进|縮進|タブ|탭|табуляц",
    "no jquery": r"jquery",
    "polars not pandas": r"polars|pandas",
    "i use linux": r"linux",
    "i like a dark look": r"dark|深色|暗色|夜间|夜間|ダーク|다크|тёмн|темн",
}


def turn_examples(sentence):
    """The question's examples (TURN_EXAMPLES) a sentence of a wish is made
    of: the one it repeats ("For code: answer in Chinese.", "Use plain text,
    no LaTeX."), or several run together with nothing else ("Keep answers
    short and plain text, no emojis or LaTeX.": live, qwen3:4b-instruct,
    2026-12-10, for a user who only asked for Markdown tables)."""
    from .rules import content_words

    core = re.sub(r"^for [^:]{1,80}:\s*", "", str(sentence).strip().lower())
    core = " ".join(re.sub(r"[^\w\s]", " ", core).split())
    core = re.sub(r"^(always|please)\s+", "", core)
    core = re.sub(r"^use\s+", "", core)
    if core in TURN_EXAMPLES:
        return [core]
    words = content_words(core)
    parts = {example: named for example in TURN_EXAMPLES if (named := content_words(example)) <= words}
    several = len({TURN_EXAMPLES[example] for example in parts}) > 1
    return list(parts) if several and set().union(*parts.values()) == words else []


# Turns whose wish is none of the question's examples: (what the user asked
# before, what the assistant did, the message). A model that answers one of them
# with an example copies them (reading/extract.copies_examples).
OTHER_WISHES = (
    ("Write a test for utils/dates.py.", "I added tests/test_dates.py with three cases.",
     "From now on, name every test after the function it tests. Please rename these."),
    ("写一个读取 CSV 的函数。", "函数 read_rows 写好了，返回一个列表。",
     "以后每个函数都要写文档字符串。补一下。"),
    ("Commit the fix for the login page.", "Committed as 4f2a91c.",
     "In this repo, always run `make check` before you commit. Redo it."),
    ("把新版本部署到测试环境。", "已经用 scp 把文件传上去了。",
     "以后部署一律走 `./deploy.sh`，不要手动传文件。重新部署一次。"),
    ("Which files in /var/log are the largest?", "syslog.1 (184320000 bytes), then auth.log (51200000 bytes).",
     "Always give file sizes in MB, never in bytes."),
    ("给订单接口加一个错误返回。", "加好了，返回 code 和 message 两个字段。",
     "我们的接口返回值一律带上 `request_id`，记住。"),
    ("Sort out the header of report.py.", "I removed two imports nothing uses.",
     "Going forward, keep the imports in alphabetical order. Please fix that one."),
    ("画一下登录的流程。", "用字符画了一张流程图。",
     "以后流程图都用 Mermaid 画，别用字符画。重画一张。"),
)


def says(example, message):
    """Whether the user's message says one of the question's examples, in the
    words known here (TURN_EXAMPLES)."""
    if TURN_EXAMPLES[example] is not _CHINESE:
        return re.search(TURN_EXAMPLES[example], message, re.I) is not None
    return not _NO_CHINESE.search(message) and any(
        re.search(_CHINESE, clause, re.I) and not _IN_CHINESE.search(clause)
        for clause in re.split(r"(?<=[，,。.！!？?；;\n])", message)
    )


def without_examples(wish, message):
    """The wish without its sentences that only repeat the question's own
    examples while the user's message does not say them; the wish as it is
    when it has none."""
    from .rules import SENTENCES

    parts = [p for p in SENTENCES.split(str(wish or "").strip()) if p.strip()]
    kept = [p for p in parts if not (examples := turn_examples(p))
            or any(says(example, str(message)) for example in examples)]
    return wish if len(kept) == len(parts) else " ".join(kept)


# One thing at hand, in Chinese ("把这个文件里的 var 一律改成 let。"): in the next
# conversation it is another one. A project is none ("这个项目", "这个仓库"), nor
# is a kind of thing ("这类文件", "脚本文件"), nor what a rule says of each one
# ("写明该函数的参数", "只跑当前文件的测试").
_THING = (
    r"(?:文件(?![夹夾])|函[数數]|方法|[脚腳]本|代[码碼](?![库庫仓倉])|[页頁]面|表格|段落|回答|答案|文[档檔字]|[邮郵]件"
    r"|模[块塊]|[组組]件(?![库庫]))"
)
_AT_HAND = (
    r"(?:[这這]|[这這那][一几幾两兩三]?[个個段份条條张張篇封些]|(?<![只仅僅][跑测測看改查读讀])(?:当前|當前)|下面的?"
    r"|(?<![脚腳文版样樣基副成原日])本|此)"
    rf"{_THING}|[这這那][个個][类類](?![型别別])|[这這那][张張]表"
)
AT_HAND = re.compile(_AT_HAND)
# "该文件" is the one at hand too ("该文件里的 print 一律去掉。", "以后用 tab，把该文件重新排一下。"), unless the
# sentence named a file before it ("以后每个文件开头都写注释，说明该文件的作用。"): then it is each of those.
THAT = re.compile(rf"^(?!.*({_THING}).*[该該]\1).*[该該]{_THING}[^，,；;]*$")
# The same in Chinese as rules.DEICTIC: words that mean nothing without the
# conversation ("以后都按这个写。").
POINTS_BACK = re.compile(rf"[按照像][这這]|[这這][样樣种種么麼]|那[样樣种種]|上面|[刚剛]才|{_AT_HAND}")
# Thanks, and nothing else.
_THANKS = (
    r"(?:多|非常|太)?(?:感?[谢謝]{1,2}|感激)(?:[你您啦了]|大家){0,2}"
    r"|(?:many )?(?:thanks|thank you|thx|ty)(?: (?:a lot|so much|again))?"
)
THANKS = re.compile(rf"^\W*(?:{_THANKS})\W*$", re.I)
# A request for this answer again, or thanks, said after a wish ("重写一遍。",
# "Please redo it."). The whole sentence has to be one: a word of it alone is
# in many a second rule too ("重要的术语保留英文。", "Change logs stay with
# spaces."), and one that says when or makes an exception is a rule of its own.
AGAIN = re.compile(
    r"^(?!.*(?:除|但|不过|不過|例外|每|\b(?:except|unless|but|only|always|never|every|each|when(?:ever)?|before|after)\b))\W*(?:"
    # "麻烦按这个格式重来", "请用中文重新回答", "刚才那个再写一遍", "重新查一下告诉我结果".
    r"(?:[请請你您那就先再]|麻[烦煩]|[帮幫]我|[现現]在|全部)*(?:[按照用][^，。]{1,8}?)?"
    r"(?:(?:[刚剛]才)?[这這那][个個]|把[^，。]{1,10}?)?[请請再都]?"
    r"(?:重新?(?:[写寫做来來发發答试試跑查改排弄]|[执執]行|格式化|[检檢]查|[确確][认認]|生成|回答|整理|[输輸]出|提交)(?:一?[遍次下版])?"
    r"|再[来來写寫做发發答试試跑查改]{1,2}(?:一?[遍次下版])?|(?:修?改|修正?|更新|[检檢]查)(?:一?下|好|[过過][来來])"
    r"|(?:修?改|改改|更新)(?=.{0,8}(?:代[码碼]|文件|函[数數]|[脚腳]本)))"
    r"(?:上面的?|[刚剛]才的|上一?[个個]|[这這那][个個段条條份])?(?:回答|[问問][题題]|[测測][试試]|代[码碼]|文件|函[数數]|[脚腳]本"
    r"|那[段个個]| ?[A-Za-z][\w.]{0,15})?"
    r"(?:[，,]?(?:[并並然后後再]*(?:告[诉訴]我|[汇匯][报報]|回答|回[复復]|[发發][给給]?我|[给給]我))(?:[结結]果|一下)?)?[吧了]?"
    r"|(?:(?:please|pls|now|then|so|ok(?:ay)?|and|(?:can|could|would) you)[\s,]+)*"
    r"(?:(?:redo|retry|re-?(?:run|write|send|format|generate|check|do)|try)\b"
    r"(?:\s+(?:it|this(?: one)?|that(?: one)?|(?:the|your|this|that|my)(?:\s+(?:last|previous))?\s+\w+)(?:\s+with\s+\w+)?)?"
    r"(?:\s+(?:(?:with|in|using|like)\s+(?:that|this|the)(?:\s+\w+)?|with\s+\w+(?=\s+and\b)))?"
    r"|(?:do|run|say|write|answer)\s+(?:it|that|this|the\s+\w+)(?=\s+again\b)"
    r"|(?:update|fix|change|correct|check)\s+(?:it|this(?: one)?|that(?: one)?|them"
    r"|(?:the|your|this|that|my)(?:\s+(?:last|previous))?\s+(?:answer|reply|response|code|function|class|script|snippet"
    r"|example|command|query|definition|output|text|review|file|one)(?:\s+(?:above|you (?:just )?(?:wrote|made|sent)))?))"
    r"(?:\s+(?:again|now|accordingly|properly|please|for me|like that|that way|too))*"
    r"(?:\s+and\s+(?:reply|report|answer|tell me|show me|summari[sz]e|(?:re-?)?run)(?:\s+(?:again|it|(?:the|your|all)\s+\w+))?)?"
    r"|(?:once )?again(?:,? please)?)?"
    rf"[\s，,。.!！?？~]*(?:(?:好的?|ok(?:ay)?)[\s，,]*)?(?:{_THANKS})?\W*$",
    re.I,
)
# One rule in two sentences ("以后先写测试。再改代码。"), where the second reads like a
# request to do it again.
FIRST, THEN = re.compile(r"先|\bfirst\b", re.I), re.compile(r"^\W*(?:再|然[后後]|then\b)", re.I)
# "一律" of a change to what is there ("把 var 一律改成 let。"): all of them, once.
# Not of one that says when (WHEN) or 每 before it: a rule.
CHANGE_ALL = re.compile(r"^([^每]*?)[把将將].*一律(?:都|全部)?(?:[改换換替](?:成|[为為])|替[换換](?:成|[为為]))")
# Words that only say when, at the end of what was said: what to do comes after
# them ("以后改代码时，只改当前文件。", "从现在开始，这个文件里都用 let。", "每次提交前把 tab 一律换成空格。").
WHEN = re.compile(r"(?:(?<!同)[时時]候?|前|(?<![然最随隨])[后後]|起|[开開]始|完(?![了整])\w{0,4})[\W先都也就]*$")
# A lead-in that only points back at the conversation: a note is read without it.
BACK = re.compile(r"^(same thing|same|again)\b[\s,]*((but|and)\s+)?", re.I)


def own_words(message):
    """The user's message as a note in their own words, or "" when it cannot
    be one: a single word, several sentences (which of them is the wish is
    not known), or longer than a note is left whole (quick.SHORT). Words
    that only point back at the conversation are left off: "Same thing
    without the comments." is noted as "Without the comments." (live: asked
    whether that note and "uv please." are one wish, the model read "same
    thing" as uv and put both in one place of the prompt).

    What says nothing without the conversation is no note either ("Never do
    that again.", "以后都按这个写。"): the lesson question, shown the
    conversation, words it.

    Of several sentences, the first is the wish when it alone says the wish
    lasts (lasts) and the others only ask for this answer again (AGAIN): "以后
    回答一律第一行先写 TL;DR 总结。麻烦按这个格式重来。". So is the first part of one
    sentence that goes on about the thing at hand. A sentence in Chinese or
    Japanese has no spaces between its words: it is more than one word when
    it has more than a few characters."""
    from .rules import CJK, DEICTIC, SENTENCES

    sentences = SENTENCES.split(" ".join(str(message).split()))
    two_steps = FIRST.search(sentences[0]) and any(THEN.search(s) for s in sentences[1:])
    if not two_steps and lasts(sentences[0]) and all(AGAIN.search(s) and not lasts(s) for s in sentences[1:]):
        sentences = sentences[:1]
    own = sentences[0] if len(sentences) == 1 else ""
    clauses = re.split(r"(?<=[，；])", own)
    while len(clauses) > 1 and (AT_HAND.search(clauses[-1]) or THAT.search(own)):
        rest = "".join(clauses[:-1])
        if WHEN.search(rest) or not lasts(rest):
            break
        clauses.pop()  # "代码块一律用 4 空格缩进，把这段代码重新排一下。"
        own = rest.rstrip("，；") + "。"
    if len(own) > 90 or DEICTIC.search(own) or POINTS_BACK.search(own) or THAT.search(own):
        return ""
    rest = BACK.sub("", own)
    own = own if rest == own else rest[:1].upper() + rest[1:]
    return own if len(own.split()) > 1 or len(CJK.findall(own)) > 3 else ""


# A wish the user limits to now ("today only reply fast", "今天先别管 lint 了",
# "just for today skip the tests") is about the work at hand, whatever the
# model answered: not a note, and not a change wanted once either (read as
# "once", "today only reply fast, short short" was joined with an email-length
# wish from another chat and still became a note). Live (Qwen3.8-27B, two test users): both were read as
# standing wishes and became the notes "Reply fast and short today." and
# "Ignore lint today.", which the prompt then carried into every later day.
# "From today on" and "starting today" say the opposite: the wish lasts; a
# span of dates ("from 2026-02-01 till today") is not a limit.
NOW_ONLY = re.compile(
    r"\b((?<!till )(?<!until )(?<!through )(?<!to )today(?!['’]s)|tonight|for now|this time|just this once|this once)\b|今天|今晚|这次|这回|暂时|오늘|이번만|이번엔|\b(hoy|esta vez|por ahora)\b",
    re.I,
)
FROM_NOW = re.compile(
    r"\b(from (today|now|tonight)|(for|from) now on|starting (today|now)|as of today|going forward|always|every time|ever|not just)\b"
    r"|从今天|今天起|今天开始|以后|一直|每次|永远|오늘부터|항상|\b(desde hoy|siempre)\b",
    re.I,
)
# How a user says that a wish lasts beyond this turn. Many of the words also
# describe, complain or put off, so each counts only where it asks for
# something: "always" and "never" where a wish starts ("In this repo, always
# add ...", not "it always crashes", "always the same error" or "never mind"),
# "以后" at the start of a clause ("以后都用中文", not "升级 Node 以后就报错", after
# the upgrade, or "以后再说", later). FROM_NOW is wider: it only takes back a
# limit to now.
LASTS = re.compile(
    r"\b(?:from (?:now|today|tonight|here) on|for now on|going forward|standing rule|as a rule(?! of thumb)"
    r"|remember (?:this|that) for)\b|(?:^|[.,;]\s*)starting (?:today|now)\b"
    r"|(?:^|[.,;:!?\u2013\u2014]\s*|\s-\s|\bplease |\b(?:can|could|would|will) you (?:please )?)(?:always|never) "
    r"(?!(?:mind|the|an?|again|been|had|got|seen|knew|will|would|did)\b|\w*[^s\W]s\b|\w*(?:[^e\W]ed|ing)\b)"
    r"|[从從]今天起|今天起|[从從][现現]在(?:起|[开開]始)|[从從]今(?:以|往)?[后後]|一律|永[远遠](?:不要|[别別用要])"
    r"|(?:^|[，。；！？、：,;:]\s*|[记記][住得]|[请請你您]|我[们們]|另外|[还還]有|麻[烦煩]|所以|希望)[以今][后後]"
    r"(?!再(?![也不别別])|的(?![^，。；！？]{0,12}(?:都|一律|全部|必[须須]|[请請]|不要|[别別]))|可能|[会會]|[はの])"
    r"|\b(?:de ahora en adelante|a partir de ahora|desde (?:hoy|ahora))\b"
    r"|\b(?:d\u00e9sormais|dor\u00e9navant|\u00e0 partir de maintenant|ab jetzt|ab sofort|von jetzt an)\b"
    r"|오늘부터|이제부터|앞으로는|今後は|これからは",
    re.I,
)
# A question about something, which says nothing of a wish ("What changes
# going forward?", "为什么请求一律返回 403？", "以后测试怎么跑"); Chinese often leaves
# out its question mark. Right behind 以后 the question word asks, whatever else is
# said ("问一下，以后怎么先编译再运行"). Further on only 怎么 does, as the last thing said
# and with no 。 after it, and not where the wish is what to say or do about it
# ("以后先说怎么做，再写代码。", "以后都附上怎么运行", "以后注释里写为什么").
_ASKS = r"(?:[为為]什[么麼]|怎[么麼样樣]|如何|是不是|[会會]不[会會])"
_TOLD = (
    r"(?:(?<![优優])先|都|(?<![级級类類特])[别別](?![人的])|[只写寫说說讲講]|教(?!程)|(?<![访訪])[问問](?![题題起])|告[诉訴]|解[释釋]"
    r"|[附列加带帶补補标標注註给給指展演提][上出明清示醒]|一[下句段]|[检檢]查|[确確][认認]|包[含括]"
    r"|不(?:[要用](?!了)|[管论論知确確清])|[无無][论論]|除非|按(?![钮鈕键鍵])|照)"
)
ABOUT = re.compile(
    r"^(?:so |and |but )?(?:why|what|how|when|where|who|which|does|did|is|are|was|were|has)\b[^?]*\?$"
    rf"|^\W*{_ASKS}|{_ASKS}.*[？?]\W*$|[以今][后後][还還都再又要该該]?{_ASKS}|怎[么麼](?:[办辦]|回事)\W*$"
    rf"|^(?!.*[以今][后後]).*(?:看看|看一?下|查查|查一?下|想知道|想[问問]|不知道|不明白|不清楚|搞不懂)[^，。；]{{0,6}}{_ASKS}"
    rf"|^(?!.*[以今][后後].*{_TOLD}[^，。；]*{_ASKS}).*(?:[为為]什[么麼]\W*$|[以今][后後][^，。；]*(?:怎[么麼样樣]|如何)[^，。；！!]*$)",
    re.I,
)


def lasts(sentence):
    """Whether a sentence of the user's says that what it asks for lasts
    (LASTS): the words by which own_words and turn_verdict take it for a
    standing wish on its own, without the model. "一律" alone also means all of
    them in the thing at hand ("这个文件里的 print 一律去掉。"), or of what is to be
    changed (CHANGE_ALL): asked once, unless that thing only comes after the
    rule ("代码块一律用 4 空格缩进，把这段代码重新排一下。")."""
    if len(sentence) > 600:  # pasted text, not a rule; and ABOUT would take long on it
        return False
    said = {m[0] for m in LASTS.finditer(sentence)}
    if said == {"一律"}:
        change, before = CHANGE_ALL.search(sentence), sentence.split("一律", 1)[0]
        if (
            change and not WHEN.search(change[1])
            or AT_HAND.search(re.split("[，,；;]", before)[-1])
            or THAT.search(before)
        ):
            return False
    return bool(said) and ABOUT.search(sentence) is None


# A remark the user limits to this machine ("si falla por la db es normal en
# esta maquina, ignora eso", "that's normal on this box") explains the work at
# hand, like one limited to now. Live (Qwen3.8-27B, an agent session): it
# became the note "For backend tests: ignore DB failures on this machine."
HERE_ONLY = re.compile(
    r"\b(on|in) this (machine|box|laptop|computer|pc|mac|vm|server)\b|\bon this one\b"
    r"|\ben esta (m[aá]quina|compu|pc|laptop)\b|\bsur cette (machine|bécane)\b"
    r"|\bauf (diesem|dem) (Rechner|Computer|Laptop)\b|\bnesta m[aá]quina\b"
    r"|这台(电脑|机器|机子)|这机器|本机|このマシン|このPC|このパソコン|이 (컴퓨터|머신)",
    re.I,
)
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|(?<=[。！？；])|\n")


def now_only(message, wish=""):
    """Whether the user's message limits the wish it voices to now, or to
    this machine (HERE_ONLY).

    The limit has to be in the sentence the wish comes from (one the model's
    wording names, rules.voiced), or in the wording itself: "I prefer tabs,
    not spaces. Today let's refactor utils.py" keeps the wish for tabs. A
    sentence that also says the wish lasts ("today and always", "not just
    today", "for now on") is not a limit."""
    from .rules import voiced

    def limited(text):
        return bool(NOW_ONLY.search(text) or HERE_ONLY.search(text)) and not FROM_NOW.search(text)

    if limited(wish or ""):
        return True
    return any(
        limited(part) and voiced(wish or "", part) > 0
        for part in SENTENCE_END.split(str(message or ""))
    )
# Names the user typed: a command, a library, a file, a commit prefix
# ("styled-components", "test-unit", "feat(refund):", "src/state").
NAME = re.compile(r"(?<![\w-])[A-Za-z]\w*(?:[-_.:/]\w+|\(\w[\w-]*\))+")
# A command is its runner and its target. Live (Qwen3.8-27B, a simulated
# backend developer, issue #231): "just test-unit, not make. there is no
# makefile anymore" became "Use test-unit, not make.": "just" was read as the
# word, the change from make to just was lost, and 0 of 10 held-out requests
# for the test command used just. "just" and "make" are words too, so only a
# target that looks like a name (test-unit, db:migrate) counts after them.
RUNNER = re.compile(
    r"\b(?:(?P<plain>npm run|pnpm|yarn|bun|uv run|poetry run|cargo)\s+(?P<word>[A-Za-z][\w:-]*)"
    r"|(?P<runner>just|make)\s+(?P<target>[A-Za-z]\w*[-:_][\w:-]+))",
    re.I,
)
# "yarn to npm", "bun not node": after a bare runner a plain word is English,
# not a script, and must not be made a command ("Switch yarn to yarn.").
NOT_TARGETS = frozenset(
    "a an and as at but by for from in instead into is it its no nor not of on or"
    " over please pls than the then this that to too vs with".split()
)


def named(message):
    """The names the user's message gives (NAME), longer than three letters."""
    return [n for n in NAME.findall(str(message)) if len(n) > 3]


# What the user is said to have named instead of the name ("the user specified",
# "the user's preferred tool", "user-specified flags").
AS_THE_USER = re.compile(
    r"\buser(?:['’]s)?[- ](?:\w+ly )?(?:specif\w+|provided?s?|requested|requires?|stated?|wrote|named|mentioned"
    r"|asked for|gave|preferred|exact|own)\b|\b(?:specified|provided|given|requested|stated|named) by the user\b",
    re.I,
)
# Added to the lesson question when its answer only points at the feedback.
NAMED = """
The agent will read lesson and short in another conversation, where it does not see this feedback. Do not write "the feedback" or "the user specified" in them. Both must name {names}."""


# "the one specified in the project's feedback", "the approved command from the
# feedback", "the way the feedback says"; not "use the feedback of every guess",
# "the feedback shows that rg is missing" or "show feedback after a click".
FROM_FEEDBACK = re.compile(
    r"\b(?:specified|provided|given|stated|named|mentioned|shown|described|listed|requested|indicated)\s+(?:in|by|from)\s+(?:[\w'’]+\s+){0,3}feedback\b"
    r"|\bfrom\s+the\s+(?:[\w'’]+\s+)?feedback\b|\bfollow\s+the\s+(?:[\w'’]+\s+)?feedback\b|\bthe\s+way\s+the\s+feedback\b",
    re.I,
)


def given(said):
    """The names a piece of feedback gives: in backticks, or with a mark in
    them (NAME). Of a command its first two words, and of a path or a command
    with a placeholder what is before it: `make test MODULE=<name>` is "make
    test", `docs/specs/<service>.yaml` "docs/specs"."""
    out = []
    for name in re.findall(r"(?<!`)`([^`\n]{2,80})`(?!`)", str(said)) + named(said):
        part = " ".join(re.split(r"\s[\w-]+=|[<*{]", name)[0].split()[:2])
        out.append(part.removeprefix("./").rstrip("/") or name)
    return [name for name in dict.fromkeys(out) if len(name) > 1]


def points_back(text, said, user=False):
    """Whether a lesson only points at its feedback, which the agent does not
    see when it reads the lesson in another conversation, and names nothing
    that the feedback names. Live (qwen3:4b-instruct, 2026-12-10): "When a
    linter is not found, use the one specified in the project's feedback." for
    "flake8: command not found (this project uses ruff)", and "Use the exact
    path and filename the user specified in feedback." for a path that the user
    had written out. Both were practised as they were.

    user: the feedback is the user's own words; "the user specified" then
    points back too, where they give a name."""
    text, names = str(text or "").lower(), [name.lower() for name in given(said)]
    if not text or any(name in text for name in names):
        return False
    if FROM_FEEDBACK.search(text) and "feedback" not in str(said).lower():
        return True
    return user and bool(names) and bool(AS_THE_USER.search(text))


def leaves_out(text, said):
    """Whether a lesson keeps none of the names of a user's lasting wish:
    "Verify file path before reading config files." for "以后读配置一律直接读
    `configs/<文件名>`". The wish that the turn question words is held to the
    same (turn_verdict)."""
    from .rules import SENTENCES

    names = given(" ".join(s for s in SENTENCES.split(" ".join(str(said).split())) if lasts(s)))
    return bool(names) and not any(name.lower() in str(text or "").lower() for name in names)


def wished(said):
    """The part of a user's message whose names its lesson has to keep: the
    sentences that say the wish lasts, each up to the clause that says what
    lasts ("From now on run the tests first, tests/test_api.py was red" is
    about no file); all of it when such a sentence only points at another one
    ("Remember that for future lookups."). "" when nothing in it lasts: a
    one-off is about the task at hand, and so are its names."""
    from .rules import DEICTIC, SENTENCES

    # A log pasted under the rule is not part of it; what a colon announces is.
    said = re.sub(r"([:：])\s+(?:```\w*\s+)?", r"\1 ", str(said))
    lines = (" ".join(line.split()) for line in said.splitlines())
    lasting = [s for line in lines for s in SENTENCES.split(line) if lasts(s)]
    if any(DEICTIC.search(s) or re.match(r"\W*(?:please )?remember (?:this|that)\b[^:]*$", s, re.I) for s in lasting):
        return said
    out = []
    for sentence in lasting:
        clauses = re.split(r"(?<=[,;]\s)|(?<=[，；])", sentence)
        parts = ("".join(clauses[:n]) for n in range(1, len(clauses) + 1))
        out.append(next((p for p in parts if lasts(p) and re.search(r"\w", LASTS.sub(" ", p))), sentence))
    return " ".join(out)


def naming_sentence(message):
    """The user's message as a note (own_words), or the one sentence of it that
    gives a name: "All API specs are under `docs/specs/`. Remember that and
    answer again." is noted as its first sentence. Of several, the one that
    says it lasts. "" when there is none."""
    from .rules import DEICTIC, SENTENCES

    if own := own_words(message):
        return own
    sentences = [s.strip() for s in SENTENCES.split(" ".join(str(message).split()))]
    naming = [s for s in sentences if given(s) and len(s) <= 90 and not DEICTIC.search(s) and not POINTS_BACK.search(s)]
    lasting = [s for s in naming if lasts(s)]
    if not lasting and any(given(s) and lasts(s) for s in sentences):
        return ""  # the wish itself is too long to be a note: not the sentence beside it
    one = lasting if len(lasting) == 1 else naming
    return own_words(one[0]) or one[0] if len(one) == 1 else ""


def whole_commands(wish, message):
    """The wish with each command the user typed whole: "Use test-unit, not
    make." for "just test-unit, not make" is "Use just test-unit, not make."."""
    for m in RUNNER.finditer(str(message)):
        runner, target = (m["plain"], m["word"]) if m["plain"] else (m["runner"], m["target"])
        if target.lower() in NOT_TARGETS:
            continue
        whole = re.compile(rf"\b{re.escape(runner)}\s+{re.escape(target)}(?![\w-])", re.I)
        alone = re.compile(rf"(?<![\w-]){re.escape(target)}(?![\w-])", re.I)
        if alone.search(wish) and not whole.search(wish):
            wish = alone.sub(lambda t, runner=runner: f"{runner} {t[0]}", wish, count=1)
    return wish


def turn_verdict(answer, message="", earlier="", copies=True):
    """("lasting", the wish as a note) or ("once" | "task" | "reaction", "")
    from the answer to TURN about this message; (None, "") when the model
    gave none. `earlier` is what the user wrote before it in the conversation.

    The wish is the model's wording of what the user said, so it has to name
    something this message names (rules.voiced), or the user has to have said
    all of it earlier in the conversation ("Again, properly."). Live
    (Qwen3.5-4B): 'Always start your reply with "Yes, chef."' came back as
    the wish "Speak French.", was kept as the lesson and practised by a Deep
    Dream; a remark about quotation marks came back as the question's own
    example "Make the buttons green.", and a page pasted earlier had a
    button in it. Such a wish is not used: the note is then the user's own
    message, when that is one short sentence (own_words). A wish that keeps
    none of the names the user's message gives (a library, a command, a
    file) is not used either, and a command the user typed is kept whole,
    with its runner (whole_commands).

    copies: whether the model is one that pastes the question's examples into
    its answers (extract.copies_examples). Of one that does not, "Keep answers
    short." is believed of any message, however the user put it ("不用解释，直接给
    代码。"); of one that does, only where the message says it in words known here
    (TURN_EXAMPLES)."""
    from .rules import SENTENCES, voiced

    if not isinstance(answer, dict):
        return None, ""
    kind = answer.get("kind") if answer.get("kind") in ("once", "task", "reaction") else None
    if answer.get("standing") != "yes":
        return kind, ""
    if now_only(message, str(answer.get("wish") or "")):
        return "task", ""
    wish, said = " ".join(str(answer.get("wish") or "").split()), message.lower()
    own = without_examples(wish, message) if copies else wish
    unsaid = [name for name in TURN_EXAMPLE_NAMES if name in own.lower() and name not in said]
    if unsaid == ["chinese"] and says("answer in chinese", message):
        unsaid = []  # "schreib mir auf Chinesisch"
    if wish and not own or said.isascii() and unsaid:
        # Nothing but the question's own examples pasted back, or one of them
        # in the wish: the answer says nothing of this message, and its kind
        # no more. Live (qwen3:4b-instruct, 2026-12-10, 60 conversations each
        # ending on a standing rule): "task" for all 60, and 34 wishes of
        # nothing but the examples; a rule said in three conversations was
        # lost, and so were 4 of the 5 said after the agent's tool calls. The
        # user's own words decide: when one of their sentences says the wish
        # lasts (lasts), it does, in those words.
        sentences = SENTENCES.split(" ".join(message.split()))
        return ("lasting", own_words(message)) if any(map(lasts, sentences)) else (kind, "")
    wish = own
    if not 12 <= len(wish) <= 140:
        return "lasting", ""
    if not voiced(wish, message) and voiced(wish, f"{earlier}\n{message}") < 1:
        return "lasting", own_words(message)
    names = named(wished(message) or message)
    if names and not any(n.lower() in wish.lower() for n in names):
        # The user named what they want and the wish keeps none of it. Live
        # (Qwen3.8-27B, issue #231): "styled-components + export default.
        # siempre en admin" ("always so in admin") became "Always work in
        # admin.", and the prompt then sent other repositories' work there.
        return "lasting", own_words(message)
    return "lasting", whole_commands(wish, message)


# Asked about a sentence the rules flagged as a possible preference of the
# user's own (rules.preference_sentences). Only "about_me" is kept. The other
# three are what such a sentence turned out to be in real chats: a pick among
# offers or a word on the last answer ("I love the new layout"), a line about
# the job ("I only get three results"), a line of a text handed over to be
# worked on (a cover letter or an essay in the first person).
PREFERENCE = """A user is talking with an AI assistant.

What the assistant said just before (nothing at the start of a conversation):
{before}

The user's message:
{message}

One sentence of that message:
{sentence}

What is this sentence? Choose one:
- "about_me": the user tells the assistant something lasting about themself: what they like or dislike, what they avoid or cannot have, what they need, what they always or never do. It would still be true in another conversation next month.
- "reaction": the user reacts to what the assistant just said or made, or picks among things it offered.
- "task": the user describes the job at hand: what they want now, what they are working on, what happened, an error, a result.
- "text": the user is not speaking as themself here. The sentence belongs to a text they hand over to be worked on (to translate, correct, rewrite, answer, continue): a letter, an email, an essay, a story, a post, another chatbot's reply. Or it is the line of a character in a role-play or a dialogue, or the words of another person.
Answer with JSON only."""

# Asked of each preference the user states about themself, with the ones they
# stated before it (reading/store.retire_replaced): people change, and a note
# that is no longer true must leave. Two questions, because one was not
# enough (live, Qwen3.5-4B, thinking off): asked only which notes a sentence
# replaces, the model named notes about other things for a sentence that
# tells of a change ("I've quit soft drinks; I only drink water now." was
# said to replace four notes about books, trams and food): 34 notes wrongly
# retired among 480 sentences that replace nothing. Each note it names is
# therefore shown again on its own with the new sentence (BOTH_TRUE), and
# only "later_only" retires it: 2 in the same 480 (a sentence said twice in
# other words, and two diets that do exclude each other), and 36 of 40 real
# changes still found.
REPLACES = """A user tells an AI assistant things about themself. The assistant keeps each as a note, in the user's words.

Notes kept so far, oldest first:
{notes}

What the user said after all of them:
{sentence}

Does the new sentence say that one of the notes is no longer true? That takes both: the note and the new sentence are about the same thing (the same food, the same habit, the same choice), and the user cannot hold both now: they changed their mind, stopped doing it, gave it up, or now want the opposite.
Most new sentences replace nothing: they are about something else, or they add to a note (one more thing the user likes or avoids, a detail). A sentence that tells of a change ("I've stopped ...", "... now") replaces only the note about that same thing, if there is one.
Answer with JSON only: {{"replaces": [the numbers of the notes it replaces]}}, with an empty list when it replaces none."""

BOTH_TRUE = """A user told an AI assistant two things about themself, at different times.

Earlier: {old}
Later: {new}

Can both be true of the user now?
- "both": yes. They are about different things, or the later one adds to the earlier one.
- "later_only": no. The later sentence means the earlier one is no longer true: they changed their mind, stopped doing it, gave it up, or now want the opposite.
Answer with JSON only."""

# The same for a wish the user voiced in a correction (reading/store.
# retire_changed): REPLACES and BOTH_TRUE only see what the user said about
# themself. Live (Qwen3.8-27B, simulated users, issue #231): "注释还是中文吧"
# and, after the repository went open source, "又写中文注释了。。英文" left both
# "Use Chinese comments." and "Use English comments." in the prompt; "Use
# Zustand." stayed beside three notes to use jotai; after "we moved to just,
# the makefile is gone" three notes to use make stayed. Asked as for a stated
# preference: which earlier notes the newer one replaces, then each named one
# again on its own with it.
CHANGED = """An AI assistant keeps short notes on how one user wants things done.

Notes kept so far, oldest first:
{notes}

A newer note, from what the user said after all of them:
{note}

Does the newer note say that one of the notes kept so far is no longer what the user wants? That takes both: the two are about the same choice (the same kind of tool, library, command, language, format or sign-off, for the same kind of work in the same place), and the assistant cannot follow both: the user changed their mind, moved to something else, or now wants the opposite.
Most newer notes replace nothing: they are about something else, they hold somewhere else or for another kind of work (another repository, emails and not chat), or they add to a note.
Answer with JSON only: {{"replaces": [the numbers of the notes it replaces]}}, with an empty list when it replaces none."""

FOLLOW_BOTH = """An AI assistant keeps short notes on how one user wants things done. Two of them, written at different times:

Earlier: {old}
Later: {new}

Can the assistant follow both from now on?
- "both": yes. They are about different things, they hold in different places or for different kinds of work, or the later one adds to the earlier one.
- "later_only": no. Where the later one applies, doing what it says means not doing what the earlier one says: the user changed what they want.
Answer with JSON only."""

# One wish, one place (reading/store.fold_same). A user asks for the same thing
# in three conversations in three ways, and reading writes a note each time.
# Two questions, as for REPLACES and for the same reason: which of the notes
# kept so far a new note could repeat, then each one named with it alone.
# The second question has the model say each note again as an instruction
# before it answers. Live (Qwen3.5-4B, thinking off, pairs asked both ways):
# asked "same" or "different" at once, it called 13 of 44 pairs about
# different things the same ("Use pnpm, not npm." and "Write text without
# using dashes."); saying them again first, 3 of 56, with 55 of 58 pairs that
# are one wish found.
SAME = """An AI assistant keeps short notes about one user: what the user wants in the assistant's replies.

Notes kept so far:
{notes}

A new note:
{note}

Which of the notes kept so far could be the same wish of the user as the new note, said in other words? They would be about the same thing (the same tool, the same units, the same format, the same phrase, the same thing to leave out). One may say it more widely, or name one case of it.
Most new notes are about something else: then name none.
Answer with JSON only: {{"same": [the numbers of those notes]}}, with an empty list when there is none."""

SAME_WISH = """An AI assistant keeps short notes about one user: what the user wants in the assistant's replies.

Note 1: {a}
Note 2: {b}

Is this one wish of the user, noted twice? First say each note again in your own words, as an instruction of a few words that names exactly what to use, do or leave out. Then:
- "same": the two instructions ask for the same. One may ask for it everywhere and the other in one situation, or one may name one kind of what the other names (one case of it, a part of it).
- "different": they ask for two things (two tools, two foods, two things to leave out, two formats), or for opposite things.
Answer with JSON only."""

# Pairs that are two wishes, whoever reads them, put to a model once before its
# "same" is believed about two notes with few words in common
# (reading/store.tells_apart).
TWO_WISHES = (
    ("Use single quotes for all strings in Python.", "Start every answer with a one-line summary."),
    ("Write the date as year, month, day.", "Always run the linter before you commit."),
    ("Call me by my first name.", "Put every shell command in a code block of its own."),
    ("Never use emojis.", "Give temperatures in Celsius."),
    ("Use four spaces for indentation in JSON.", "End every code review with a list of risks."),
    ("Explain it without technical terms.", "Put comparisons in a table."),
    ("Give every Python function type hints.", "Read the settings from the config folder."),
    ("Keep answers under five sentences.", "Reply in Spanish."),
)

# Added to the lesson question when the feedback is a tool's own output. What
# the output named is the lesson, as with the user's words. Live (Qwen3.5-4B
# and 9B, 30 coding tasks with failing commands): "pytest: command not found"
# and "No module named pytest" were stored as "Install missing dependencies
# before running tests." and the next task ran the same failing command
# (issue #144).
# What the agent did next is added only when it is the ordinary way to do the
# thing. Live (the same sessions, read three times): pip's refusal to install
# into the system Python became "Use '--break-system-packages' when pip
# refuses to install." each time, once as the only note in the prompt.
# How far the fact reaches is judged by the lesson question's own rule. Live,
# with a line here that made a fact about the tool or the machine "always": 13
# to 16 of 16 to 19 lessons were read as "always" (8 of 18 without it), among
# them "Install missing dependencies like tomli_w before running tests.",
# which is true of one project.
TOOL_FACT = """
The feedback is a tool's own output. If it shows how the tool or this machine behaves (a command, program, module or option that is missing or refused, a value the tool does not accept, the form it wants), that fact is the lesson, and the rule below about naming the general practice does not apply:
  - lesson and short state the fact and name exactly what the output named (the command, program, module, option, value or message), written out as in the output. Never replace it with its category ("the missing dependency", "the right tool", "the required format"). Here short may be a statement instead of an instruction.
  - Add what to do instead only if the agent then did it, it worked, and it is the ordinary way to do the thing. A way around a refusal or a warning that protects something (forcing, overriding or skipping a check, installing for the whole system, switching the protection off) is never part of the lesson, even when it worked: then the lesson is the fact alone.
    Shapes, where <NAME> stands for what the output named and <WORKED> for the ordinary thing that worked afterwards:
    "<NAME>: command not found" -> "<NAME> is not installed here; use <WORKED>." or, with nothing ordinary that worked, "<NAME> is not installed here."
    "<NAME> is not accepted" -> "<NAME> is not accepted; use <WORKED>."
  This task's own files, function names and data still do not belong in the lesson."""

# Asked instead when the failed result is the last thing in the conversation:
# the agent stopped there, so the task was not completed (a lost game, a build
# that never passed). The steps in between each looked reasonable; the lesson
# is in the whole attempt, not in the last message (live: lost word games gave
# "When the turn limit is reached, acknowledge the revealed secret word").
ENDED = """
The feedback is a tool's own output, and the conversation ended with it: the task was not completed. All steps of the attempt, one line each:
{attempt}
Write the lesson about the attempt as a whole: what the agent should do differently from the start of the next task of this kind (its approach, what it should check or rule out first, what it kept doing that did not help). The lesson is not about the last step, nor about how to react to this final message or how to report the ending.
If the output names something that is missing or refused (a command, program, module, option or value), the lesson names it exactly as written."""

# The prompt's own example lessons: a lesson that repeats one of them was
# copied, not written (live: Granite 3B on LM Studio gave all 9 signals the
# renaming example as their lesson).
EXAMPLE_LESSONS = (
    "When renaming a function, search for every way it is used, including names built as strings, and run the program's entry points before saying it is done.",
    "The execute tool runs JavaScript only; use the shell tool for shell commands",
    "Write commit messages in Conventional Commits style",
    "In Wordle, keep letters marked G in place",
    "When renaming a function, search for names built as strings",
)


def copied_example(lesson):
    """Whether a lesson repeats one of the prompt's examples."""
    import difflib

    text = " ".join(str(lesson or "").lower().split())
    if not text:
        return False
    if any(mark in text for mark in ("<thing>", "<other>", "<name>", "<worked>")):
        return True  # a shape of USER_WISH or TOOL_FACT with its placeholders left in
    return any(difflib.SequenceMatcher(None, text, " ".join(e.lower().split())).ratio() > 0.8
               or text.startswith(" ".join(e.lower().split())[:50]) for e in EXAMPLE_LESSONS)
