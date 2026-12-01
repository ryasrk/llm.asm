"""Project memory and lessons across sessions (sleep-time consolidation).

After a session has new work, the memory model folds it into a per-project memory (what the project
is, how to build / test / run it, conventions and preferences, work in progress) and proposes
lessons. It runs while the user is idle (sleep-time compute, Letta 2025) and at exit, never during a
turn. Both outputs are gated before they are kept (HarnessBank: an ungated loop deploys regressions):

- the memory is rejected when it contains numbers that appear nowhere in the old memory, the session
  memory or the event log;
- a lesson must quote its evidence verbatim from the event log, and its numbers must be grounded;
  a lesson that repeats an existing one confirms it (seen + 1) instead of adding a copy;
- at most MAX_LESSONS are kept, the least confirmed and oldest are dropped first.

The next session's system prompt gets the project memory and the strongest lessons."""
import difflib
import hashlib
import json
import os
import re
import time
from pathlib import Path

DATA = Path(os.environ.get("ASMCODE_PROJECTS", Path.home() / ".local/share/asmcode/projects"))
MAX_LESSONS = 40
PROMPT_LESSONS = 12
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")

SYSTEM = """You maintain the long-term memory of one software project for a coding agent, across sessions.
Input: the current PROJECT MEMORY, the current LESSONS, the SESSION MEMORY of a session that just
happened, and its EVENT LOG (the ground truth of what happened).

Return JSON only, no prose:
{"memory": "<the updated project memory: markdown, under 400 words, exactly these sections: ## Project,
## How to build, test and run, ## Conventions and preferences, ## Work in progress>",
 "lessons": [{"lesson": "<one imperative sentence a future agent should know>",
              "evidence": "<an exact quote of 5-160 characters copied from the EVENT LOG that proves it>"}]}

Memory: keep durable facts (what the project is and its layout, commands that worked, the user's
preferences, unfinished work and its status); merge with the old memory, drop what is superseded and
per-session chatter. If a section has nothing, write "none yet".
Lessons: at most 5 new ones, only what saves a future session steps or mistakes (a command that works
here, a pitfall hit, a preference the user stated); not restatements of the memory sections; each must
be proven by its evidence quote. Return "lessons": [] when there is nothing worth keeping.
Never invent files, commands, results or numbers."""


def _norm(s):
    return " ".join(str(s).lower().split())


def _plain(s):
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(s))       # 96,974 -> 96974


def ungrounded(text, sources):
    text = _plain(text)
    have = set(NUM.findall(_plain(" ".join(sources))))
    bad = []
    for ln in str(text).splitlines():
        body = re.sub(r"^\s*(?:(?:#+|\d+[.)]|[-*])\s*)+", "", ln)
        for n in NUM.findall(body):
            if n not in have and n not in bad:
                bad.append(n)
    return bad


def parse_json(text):
    """The first JSON object in a model reply (tolerates ``` fences and <think> blocks)."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    t = re.sub(r"```(?:json)?", "", t)
    start = t.find("{")
    while start != -1:
        depth, instr, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if instr:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    instr = False
                continue
            if ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except ValueError:
                        break
        start = t.find("{", start + 1)
    raise ValueError("no JSON object in the reply")


class Project:
    def __init__(self, root):
        root = Path(root).resolve()
        self.root = root
        self.dir = DATA / f"{root.name or 'root'}-{hashlib.sha256(str(root).encode()).hexdigest()[:8]}"

    def _p(self, name):
        return self.dir / name

    @property
    def memory(self):
        try:
            return self._p("memory.md").read_text()
        except OSError:
            return ""

    @property
    def lessons(self):
        try:
            return json.loads(self._p("lessons.json").read_text())
        except (OSError, ValueError):
            return []

    def save(self, memory=None, lessons=None):
        self.dir.mkdir(parents=True, exist_ok=True)
        (self._p("root")).write_text(str(self.root))
        if memory is not None:
            self._p("memory.md").write_text(memory.strip() + "\n")
        if lessons is not None:
            self._p("lessons.json").write_text(json.dumps(lessons, indent=1))

    def log(self, rec):
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self._p("log.jsonl"), "a") as f:
            f.write(json.dumps(dict(rec, t=time.time())) + "\n")

    def last_report(self):
        try:
            return json.loads(self._p("log.jsonl").read_text().strip().splitlines()[-1])
        except (OSError, ValueError, IndexError):
            return None

    def forget(self):
        for n in ("memory.md", "lessons.json"):
            try:
                self._p(n).unlink()
            except OSError:
                pass
        self.log({"forgot": True})

    def remove_lesson(self, i):
        ls = self.top()
        if not 1 <= i <= len(ls):
            raise IndexError(i)
        gone = ls[i - 1]
        self.save(lessons=[x for x in self.lessons if x["text"] != gone["text"]])
        return gone

    def top(self, n=None):
        ls = sorted(self.lessons, key=lambda x: (x.get("seen", 1), x.get("last", 0)), reverse=True)
        return ls[:n] if n else ls

    def prompt(self):
        """The part of the system prompt that carries earlier sessions."""
        out = []
        if self.memory.strip():
            out.append("Project memory (from earlier sessions in this project; verify before relying on details):\n"
                       + self.memory.strip())
        ls = self.top(PROMPT_LESSONS)
        if ls:
            out.append("Lessons learned in this project (each was proven in an earlier session):\n"
                       + "\n".join(f"- {x['text']}" for x in ls))
        return "\n\n".join(out)

    # -- consolidation
    def consolidate(self, complete, session_memory, events, all_events=None, max_log=30000):
        """Fold `events` (the new part of a session) into the project memory. complete(system, user) ->
        reply text. Evidence may quote any event of the session (all_events). Gates the result, saves what
        passes, returns a report."""
        old_mem, old = self.memory, self.lessons
        log = "\n".join(all_events if all_events is not None else events)
        new_log = "\n".join(events)
        user = (f"PROJECT MEMORY:\n{old_mem or '(empty: first session)'}\n\nLESSONS:\n"
                + ("\n".join(f"- {x['text']}" for x in old) or "(none)")
                + f"\n\nSESSION MEMORY:\n{session_memory or '(none)'}\n\nEVENT LOG:\n{new_log[-max_log:]}")
        data = parse_json(complete(SYSTEM, user))
        rep = {"memory": "unchanged", "added": [], "confirmed": [], "rejected": []}
        mem = str(data.get("memory") or "").strip()
        if mem:
            bad = ungrounded(mem, [old_mem, session_memory or "", log])
            if bad:
                rep["memory"] = f"rejected: numbers not in the sessions ({', '.join(bad[:6])})"
                mem = None
            else:
                rep["memory"] = "updated"
        else:
            mem = None
        nlog = _norm(log)
        lessons = list(old)
        now = time.time()
        for item in (data.get("lessons") or [])[:5]:
            if not isinstance(item, dict):
                continue
            text, ev = str(item.get("lesson", "")).strip(), str(item.get("evidence", "")).strip()
            if not text:
                continue
            why = None
            if len(_norm(ev)) < 5 or _norm(ev) not in nlog:
                why = "evidence is not a quote from the event log"
            elif ungrounded(text, [ev, log]):
                why = f"numbers not in the log ({', '.join(ungrounded(text, [ev, log])[:4])})"
            if why:
                rep["rejected"].append({"lesson": text, "why": why})
                continue
            dup = max(lessons, key=lambda x: difflib.SequenceMatcher(None, _norm(x["text"]), _norm(text)).ratio(),
                      default=None)
            if dup and difflib.SequenceMatcher(None, _norm(dup["text"]), _norm(text)).ratio() >= 0.75:
                dup["seen"] = dup.get("seen", 1) + 1
                dup["last"] = now
                rep["confirmed"].append(dup["text"])
                continue
            lessons.append({"text": text[:300], "evidence": ev[:300], "seen": 1, "first": now, "last": now})
            rep["added"].append(text)
        if len(lessons) > MAX_LESSONS:
            lessons = sorted(lessons, key=lambda x: (x.get("seen", 1), x.get("last", 0)), reverse=True)[:MAX_LESSONS]
        self.save(memory=mem, lessons=lessons)
        self.log(rep)
        return rep
