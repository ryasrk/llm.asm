"""Terminal UI pieces for asmcode: streaming markdown, token-speed meter, Esc/Ctrl+C turn stop,
the prompt (slash-command menu, history, status bar, keys) and arrow-key pickers.

Only prompt_toolkit is needed (for the prompt and pickers); without it everything falls back to
plain input() and numbered menus. The markdown renderer is line based so streaming stays smooth:
finished lines are printed formatted, the line being written shows as a live tail beneath.
"""
import os
import re
import select
import shutil
import signal
import sys
import termios
import threading
import time
import tty
from contextlib import contextmanager
from pathlib import Path

TTY = sys.stdout.isatty() and sys.stdin.isatty()


def _c(code):
    return f"\033[{code}m" if sys.stdout.isatty() else ""


RST, BOLD, DIM, ITAL, UND = _c(0), _c(1), _c(2), _c(3), _c(4)
CYAN, GREEN, YELLOW, RED, MAGENTA, BLUE, GREY = _c(36), _c(32), _c(33), _c(31), _c(35), _c(34), _c(90)
CODE = _c("38;5;180") if sys.stdout.isatty() else ""


# ---------------------------------------------------------------- markdown

_INLINE = [
    (re.compile(r"`([^`]+)`"), lambda m: f"{CODE}{m.group(1)}{RST}"),
    (re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__"), lambda m: f"{BOLD}{m.group(1) or m.group(2)}{RST}"),
    (re.compile(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])|(?<![\w_])_([^_\n]+)_(?![\w_])"),
     lambda m: f"{ITAL}{m.group(1) or m.group(2)}{RST}"),
    (re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)"), lambda m: f"{UND}{m.group(1)}{RST} {GREY}({m.group(2)}){RST}"),
]


def inline(text):
    # protect code spans first so ** inside them stays literal
    spans = []

    def keep(m):
        spans.append(f"{CODE}{m.group(1)}{RST}")
        return f"\0{len(spans) - 1}\0"
    text = re.sub(r"`([^`]+)`", keep, text)
    for rx, fn in _INLINE[1:]:
        text = rx.sub(fn, text)
    return re.sub(r"\0(\d+)\0", lambda m: spans[int(m.group(1))], text)


class Markdown:
    """Line-based markdown -> ANSI. feed() takes any chunk; finish() flushes the last line."""

    def __init__(self, indent="  ", out=None):
        self.buf, self.code, self.lang, self.indent = "", False, "", indent
        self.out = out or sys.stdout
        self.tail_shown = False
        self.lines = 0

    def width(self):
        return shutil.get_terminal_size((100, 30)).columns

    def _clear_tail(self):
        if self.tail_shown:
            self.out.write("\r\033[K")
            self.tail_shown = False

    def _tail(self):
        if not TTY or not self.buf:
            return
        w = max(10, self.width() - len(self.indent) - 2)
        t = self.buf.replace("\t", "  ")
        t = ("…" + t[-(w - 1):]) if len(t) > w else t
        self.out.write(f"\r\033[K{self.indent}{GREY if self.code else ''}{t}{RST}")
        self.tail_shown = True

    def render_line(self, ln):
        s = ln.rstrip("\n")
        fence = re.match(r"^\s*(```|~~~)\s*([\w+-]*)", s)
        if fence:
            if not self.code:
                self.code, self.lang = True, fence.group(2)
                return f"{GREY}╭─ {self.lang or 'code'}{RST}"
            self.code = False
            return f"{GREY}╰─{RST}"
        if self.code:
            return f"{GREY}│{RST} {CODE}{s}{RST}"
        m = re.match(r"^(#{1,6})\s+(.*)", s)
        if m:
            lvl = len(m.group(1))
            return (f"{BOLD}{CYAN}{inline(m.group(2))}{RST}" if lvl <= 2 else f"{BOLD}{inline(m.group(2))}{RST}")
        if re.match(r"^\s*([-*_])\s*\1\s*\1[\s\1]*$", s):
            return f"{GREY}{'─' * min(40, self.width() - 4)}{RST}"
        m = re.match(r"^(\s*)[-*+]\s+(\[[ xX]\]\s+)?(.*)", s)
        if m:
            box = ""
            if m.group(2):
                box = f"{GREEN}☑{RST} " if "x" in m.group(2).lower() else "☐ "
            return f"{m.group(1)}{CYAN}•{RST} {box}{inline(m.group(3))}"
        m = re.match(r"^(\s*)(\d+)[.)]\s+(.*)", s)
        if m:
            return f"{m.group(1)}{CYAN}{m.group(2)}.{RST} {inline(m.group(3))}"
        m = re.match(r"^\s*>\s?(.*)", s)
        if m:
            return f"{GREY}▌{RST} {ITAL}{inline(m.group(1))}{RST}"
        if s.lstrip().startswith("|") and s.rstrip().endswith("|"):
            if re.match(r"^\s*\|[\s:|-]+\|\s*$", s):
                return f"{GREY}{re.sub(r'[^|]', '─', s.strip()).replace('|', '┼')}{RST}"
            cells = [inline(c.strip()) for c in s.strip().strip("|").split("|")]
            return f"{GREY}│{RST} " + f" {GREY}│{RST} ".join(cells) + f" {GREY}│{RST}"
        return inline(s)

    def _emit(self, ln):
        self._clear_tail()
        self.out.write(self.indent + self.render_line(ln) + "\n")
        self.lines += 1

    def feed(self, chunk):
        self.buf += chunk
        while "\n" in self.buf:
            ln, self.buf = self.buf.split("\n", 1)
            self._emit(ln)
        self._tail()
        self.out.flush()

    def finish(self):
        if self.buf:
            ln, self.buf = self.buf, ""
            self._emit(ln)
        self._clear_tail()
        if self.code:            # an unterminated fence still closes visually
            self.out.write(self.indent + f"{GREY}╰─{RST}\n")
            self.code = False
        self.out.flush()

    def thinking(self, text):
        """A dim one-line live view of reasoning tokens (not kept)."""
        if not TTY:
            return
        w = max(10, self.width() - 16)
        t = " ".join(text.split())
        self.out.write(f"\r\033[K{self.indent}{GREY}{ITAL}thinking… {t[-w:]}{RST}")
        self.out.flush()
        self.tail_shown = True


def render(text, indent="  "):
    md = Markdown(indent)
    md.feed(text)
    md.finish()


# ---------------------------------------------------------------- speed meter

class Meter:
    """Output-token speed of one model reply: tokens / (end - first token)."""

    def __init__(self):
        self.t0 = time.time()
        self.first = None
        self.deltas = 0
        self.chars = 0

    def tick(self, delta=""):
        if self.first is None:
            self.first = time.time()
        self.deltas += 1
        self.chars += len(delta)

    def stats(self, out_tokens=None):
        end = time.time()
        toks = out_tokens or self.deltas or max(1, self.chars // 4)
        gen = (end - self.first) if self.first else (end - self.t0)
        ttft = (self.first - self.t0) if self.first else None
        return {"tokens": toks, "tps": toks / gen if gen > 0.05 else None, "ttft": ttft, "secs": end - self.t0,
                "estimated": not out_tokens}


def fmt_speed(st):
    if not st:
        return ""
    tps = f"{st['tps']:.0f} tok/s" if st.get("tps") else "- tok/s"
    ttft = f" · first token {st['ttft']:.2f}s" if st.get("ttft") is not None else ""
    return f"{YELLOW}⚡ {tps}{RST}{GREY} · {st['tokens']}{'~' if st.get('estimated') else ''} tok{ttft}{RST}"


# ---------------------------------------------------------------- Esc / Ctrl+C during a turn

class StopKeys:
    """While a turn runs: Esc or Ctrl+C interrupts it (KeyboardInterrupt in the main thread).
    The terminal is in cbreak mode with signals on, so Ctrl+C keeps working natively; a watcher
    thread turns a lone Esc (not an arrow-key sequence) into SIGINT. pause() hands the terminal back
    for approval prompts."""

    def __init__(self):
        self.on = TTY
        self.fd = sys.stdin.fileno() if TTY else None
        self.saved = None
        self.paused = threading.Event()
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        if not self.on:
            return self
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        new = termios.tcgetattr(self.fd)
        new[3] &= ~termios.ECHO
        termios.tcsetattr(self.fd, termios.TCSANOW, new)
        self.stop.clear()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def _watch(self):
        while not self.stop.is_set():
            if self.paused.is_set():
                time.sleep(0.05)
                continue
            r, _, _ = select.select([self.fd], [], [], 0.1)
            if not r or self.paused.is_set() or self.stop.is_set():
                continue
            try:
                b = os.read(self.fd, 1)
            except OSError:
                return
            if b == b"\x1b":
                r2, _, _ = select.select([self.fd], [], [], 0.03)
                if r2:                     # an escape sequence (arrow keys...): swallow it
                    try:
                        os.read(self.fd, 16)
                    except OSError:
                        pass
                    continue
                os.kill(os.getpid(), signal.SIGINT)

    def __exit__(self, *a):
        if not self.on:
            return False
        self.stop.set()
        if self.thread:
            self.thread.join(0.5)
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
        termios.tcflush(self.fd, termios.TCIFLUSH)
        return False

    @contextmanager
    def pause(self):
        if not self.on:
            yield
            return
        self.paused.set()
        time.sleep(0.12)
        cur = termios.tcgetattr(self.fd)
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
        try:
            yield
        finally:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, cur)
            self.paused.clear()


# ---------------------------------------------------------------- prompt + pickers

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import ANSI, HTML
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.shortcuts import choice as _pt_choice
    from prompt_toolkit.styles import Style
    HAVE_PT = TTY
except ImportError:  # pragma: no cover
    HAVE_PT = False


COMMANDS = {
    "/model": ("pick the main model", None),
    "/provider": ("sync Claude Code / Codex, add a custom endpoint, set keys", None),
    "/mode": ("permissions: ask | auto-edit | yolo", ["ask", "auto-edit", "yolo"]),
    "/memory": ("second brain: on (pick a local model) / off, session + project memory, learn now",
                ["on", "off", "show", "project", "learn", "forget"]),
    "/lessons": ("what the agent learned in this project (/lessons rm N)", None),
    "/undo": ("revert the last edit made by asmcode's tools", None),
    "/rewind": ("restore files and/or conversation to before an earlier turn (any change, any tool)", None),
    "/todo": ("the agent's task list", None),
    "/sandbox": ("OS sandbox for commands: on | off", ["on", "off"]),
    "/mcp": ("MCP servers and their tools (.mcp.json, ~/.config/asmcode/mcp.json)", None),
    "/skills": ("list skills (.asmcode/skills, ~/.config/asmcode/skills, .claude/skills)", None),
    "/trust": ("vouch for the web / MCP content in the conversation (lifts the side-effect gate)", None),
    "/diff": ("git diff --stat of the project", None),
    "/compact": ("compact the conversation onto the session memory", None),
    "/clear": ("start a fresh conversation (memory stays)", None),
    "/cost": ("session spend", None),
    "/status": ("session, model, context size, speed", None),
    "/help": ("commands and keys", None),
    "/quit": ("save and exit", None),
}


if HAVE_PT:
    class SlashCompleter(Completer):
        def __init__(self, extra=None):
            self.extra = extra or {}          # command -> callable returning argument candidates

        def get_completions(self, document, complete_event):
            t = document.text_before_cursor
            if not t.startswith("/"):
                return
            if " " not in t:
                for c, (desc, _) in COMMANDS.items():
                    if c.startswith(t):
                        yield Completion(c, start_position=-len(t), display_meta=desc)
                return
            cmd, _, arg = t.partition(" ")
            cands = (COMMANDS.get(cmd, (None, None))[1] or []) + list((self.extra.get(cmd) or (lambda: []))())
            for c in cands:
                if c.startswith(arg):
                    yield Completion(c, start_position=-len(arg))


class Prompt:
    """The input line. Enter sends; paste keeps newlines; Esc clears the line; Ctrl+C clears the
    line, and on an empty line returns None (the caller exits on a second one); Ctrl+D exits."""

    def __init__(self, history_file, toolbar, extra_completions=None):
        self.toolbar = toolbar
        self.session = None
        if HAVE_PT:
            Path(history_file).parent.mkdir(parents=True, exist_ok=True)
            kb = KeyBindings()

            @kb.add("escape", eager=True)
            def _(event):
                event.current_buffer.reset()

            @kb.add("c-c")
            def _(event):
                if event.current_buffer.text:
                    event.current_buffer.reset()
                else:
                    event.app.exit(exception=KeyboardInterrupt)

            self.session = PromptSession(
                history=FileHistory(str(history_file)), completer=SlashCompleter(extra_completions),
                complete_while_typing=True, key_bindings=kb, enable_history_search=False,
                bottom_toolbar=lambda: ANSI(self.toolbar()),
                style=Style.from_dict({"bottom-toolbar": "noreverse bg:#1c1c1c #a8a8a8",
                                       "completion-menu.completion.current": "bg:#005f87 #ffffff"}))

    def ask(self):
        """-> text, '' (nothing), None (Ctrl+C on an empty line), raises EOFError on Ctrl+D."""
        if self.session:
            try:
                return self.session.prompt(ANSI(f"{BOLD}{MAGENTA}›{RST} "))
            except KeyboardInterrupt:
                return None
        try:
            return input(f"{BOLD}›{RST} ")
        except KeyboardInterrupt:
            print()
            return None


def choose(title, items, allow_text=False):
    """Arrow-key picker (prompt_toolkit); numbered fallback. -> item | typed text | None."""
    if not items and not allow_text:
        return None
    if HAVE_PT and items:
        opts = [(it, ANSI(str(it))) for it in items]
        if allow_text:
            opts.append(("\0type", ANSI(f"{GREY}type a value…{RST}")))
        try:
            v = _pt_choice(ANSI(f"{BOLD}{title}{RST}  {GREY}↑/↓ Enter · Ctrl+C cancels{RST}"), options=opts)
        except (KeyboardInterrupt, EOFError):
            return None
        if v == "\0type":
            return ask_line("value") or None
        return v
    print(f"  {BOLD}{title}{RST}")
    for i, it in enumerate(items, 1):
        print(f"   {i:3d}. {it}")
    v = ask_line("number" + (" or text" if allow_text else ""), "")
    if not v:
        return None
    if v.isdigit() and 1 <= int(v) <= len(items):
        return items[int(v) - 1]
    return v if allow_text else None


def ask_line(prompt, default=None, secret=False):
    d = f" [{default}]" if default not in (None, "") else ""
    try:
        if HAVE_PT:
            from prompt_toolkit import prompt as pt_prompt
            v = pt_prompt(ANSI(f"  {prompt}{d}: "), is_password=secret)
        elif secret:
            import getpass
            v = getpass.getpass(f"  {prompt}{d}: ")
        else:
            v = input(f"  {prompt}{d}: ")
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    v = v.strip()
    return v if v else (default if default is not None else "")


def help_text():
    rows = [f"  {CYAN}{c:10s}{RST} {GREY}{d}{RST}" for c, (d, _) in COMMANDS.items()]
    keys = (f"\n  {BOLD}keys{RST}  {CYAN}Esc{RST}/{CYAN}Ctrl+C{RST} stop the agent's turn · at the prompt "
            f"{CYAN}Esc{RST} clears, {CYAN}Ctrl+C{RST} clears / twice on an empty line exits, {CYAN}Ctrl+D{RST} exits · "
            f"{CYAN}/{RST} opens the command menu, {CYAN}Tab{RST} completes, {CYAN}↑{RST} history")
    return "\n".join(rows) + keys
