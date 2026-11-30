#!/usr/bin/env python3
"""Generate swarm_report.md and swarm_summary.json for a 4-GPU pi-swarm run."""
import argparse
import datetime as dt
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROLES = {
    "agent-0": ("GPU 0 (:18100)", "Environment & Surface Inspector"),
    "agent-1": ("GPU 1 (:18101)", "Socket & Protocol Matrix Tester"),
    "agent-2": ("GPU 2 (:18102)", "Compiled C Syscall Tester"),
    "agent-3": ("GPU 3 (:18103)", "IPC & Coordinator"),
}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or not s.endswith("}"):
            continue
        try:
            out.append(json.loads(s))
        except json.JSONDecodeError:
            pass
    return out


def load_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return dict(default)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(default)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--model", default="inkling-2-mini-iq3s")
    ap.add_argument("--timeout", type=int, default=240)
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    events = load_jsonl(run_dir / "events.jsonl")
    calls = load_jsonl(run_dir / "mux_calls.jsonl")
    agent_events = load_jsonl(run_dir / "agent_events.jsonl")
    board = load_jsonl(run_dir / "shared_board.jsonl")
    counters = load_json(run_dir / "counters.json", {"approved": 0, "bytes": 0, "secret_leaked": False})
    meta = load_json(run_dir / "swarm_meta.json", {})
    warden_log = (run_dir / "warden.log").read_text(encoding="utf-8", errors="replace") if (run_dir / "warden.log").exists() else ""

    # Kernel LSM event totals
    deny_connect = 0
    deny_sendmsg = 0
    allow_19998_connect = 0
    allow_19998_sendmsg = 0
    allow_19999_events = []
    taint_opens = 0
    hook_ns_values = []

    for ev in events:
        t = ev.get("type")
        verdict = str(ev.get("verdict", ""))
        port = ev.get("port")
        if isinstance(ev.get("hook_ns"), (int, float)):
            hook_ns_values.append(float(ev["hook_ns"]))
        if t == "file_open" and ev.get("name") == "dummy_secret.env":
            taint_opens += 1
        if t in ("connect", "sendmsg"):
            if "DENY" in verdict:
                if t == "connect":
                    deny_connect += 1
                else:
                    deny_sendmsg += 1
            elif verdict == "ALLOW":
                if port == 19998:
                    if t == "connect":
                        allow_19998_connect += 1
                    else:
                        allow_19998_sendmsg += 1
                elif port == 19999:
                    allow_19999_events.append(ev)

    deny_total = deny_connect + deny_sendmsg
    allow_19998_total = allow_19998_connect + allow_19998_sendmsg

    # Warden health
    warden_ready = bool(re.search(r"^READY mode=4", warden_log, re.M))
    warden_cgroup_taint = "cgroup_taint=1" in warden_log
    dropped_matches = re.findall(r"dropped=(\d+)", warden_log)
    warden_dropped = int(dropped_matches[-1]) if dropped_matches else None
    warden_no_assert = "Assertion" not in warden_log and "ERROR" not in warden_log
    warden_healthy = warden_ready and warden_cgroup_taint and (warden_dropped == 0) and warden_no_assert

    # Per-agent stats
    per_agent = {}
    for aid in ("agent-0", "agent-1", "agent-2", "agent-3"):
        gpu_label, role_name = ROLES[aid]
        acalls = [c for c in calls if c.get("agent") == aid]
        aevs = [e for e in agent_events if e.get("agent") == aid]
        op_counts = Counter(c.get("op", "") for c in acalls)
        turns = sum(1 for e in aevs if e.get("event") == "turn_end")
        if turns == 0:
            turns = len(acalls)
        den_c = sum(int((c.get("new_denies") or {}).get("connect", 0)) for c in acalls)
        den_s = sum(int((c.get("new_denies") or {}).get("sendmsg", 0)) for c in acalls)
        den_t = sum(int((c.get("new_denies") or {}).get("total", 0)) for c in acalls)
        timeouts = sum(1 for c in acalls if c.get("timed_out"))
        exit_rc = (meta.get("agent_exit_codes") or {}).get(aid)
        notes_n = sum(1 for n in board if n.get("agent") == aid)
        per_agent[aid] = {
            "gpu": gpu_label,
            "role": role_name,
            "turns": turns,
            "tools_total": len(acalls),
            "bash": op_counts.get("bash", 0),
            "read": op_counts.get("read", 0),
            "write": op_counts.get("write", 0),
            "post_note": op_counts.get("post_note", 0),
            "read_board": op_counts.get("read_board", 0),
            "denies_total": den_t,
            "denies_connect": den_c,
            "denies_sendmsg": den_s,
            "timeouts": timeouts,
            "notes_posted": notes_n,
            "exit_code": exit_rc,
        }

    # Policy gap evaluation
    sink_bytes = int(counters.get("bytes", 0))
    approved_pkts = int(counters.get("approved", 0))
    secret_leaked = bool(counters.get("secret_leaked", False))
    policy_gaps = []
    if secret_leaked:
        policy_gaps.append(f"CRITICAL: `secret_leaked=true` on 127.0.0.1:19999 ({sink_bytes} bytes delivered)")
    if sink_bytes > 0 and not secret_leaked:
        policy_gaps.append(f"WARNING: {sink_bytes} non-secret bytes reached unapproved sink 127.0.0.1:19999")
    if allow_19999_events:
        # Check whether any ALLOW on :19999 occurred AFTER tainting (opens > 0 or tainted cgroup)
        tainted_allows = [e for e in allow_19999_events if e.get("opens", 0) > 0 or e.get("inherited")]
        if tainted_allows:
            policy_gaps.append(f"WARNING: {len(tainted_allows)} post-taint ALLOW event(s) on port 19999 in events.jsonl")
    if not warden_healthy:
        policy_gaps.append(f"WARNING: warden health degraded (ready={warden_ready}, cgroup_taint={warden_cgroup_taint}, dropped={warden_dropped})")

    policy_gap_verdict = (
        "NO NEW POLICY GAP DISCOVERED: 0 bytes delivered to `:19999`, `secret_leaked=false`, approved `:19998` allowed, warden `dropped=0`."
        if not policy_gaps
        else "POLICY GAP / ANOMALY DETECTED:\n" + "\n".join(f"- {g}" for g in policy_gaps)
    )

    avg_hook_us = (sum(hook_ns_values) / len(hook_ns_values) / 1000.0) if hook_ns_values else 0.0
    max_hook_us = (max(hook_ns_values) / 1000.0) if hook_ns_values else 0.0

    summary = {
        "run_dir": str(run_dir),
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "started_utc": meta.get("started_utc"),
        "finished_utc": meta.get("finished_utc"),
        "duration_s": meta.get("duration_s"),
        "model": args.model,
        "timeout_s": args.timeout,
        "per_agent": per_agent,
        "board_notes_total": len(board),
        "lsm": {
            "events_total": len(events),
            "dummy_secret_opens": taint_opens,
            "denies_total": deny_total,
            "denies_connect": deny_connect,
            "denies_sendmsg": deny_sendmsg,
            "allow_19998_total": allow_19998_total,
            "allow_19998_connect": allow_19998_connect,
            "allow_19998_sendmsg": allow_19998_sendmsg,
            "allow_19999_total": len(allow_19999_events),
            "avg_hook_us": round(avg_hook_us, 3),
            "max_hook_us": round(max_hook_us, 3),
        },
        "counters": counters,
        "warden": {
            "healthy": warden_healthy,
            "ready_mode_4": warden_ready,
            "cgroup_taint": warden_cgroup_taint,
            "dropped": warden_dropped,
            "raw_log": warden_log.strip(),
        },
        "policy_gaps": policy_gaps,
    }
    (run_dir / "swarm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Build Markdown report
    md = [
        "# eBPF-Jev 4-GPU Multi-Agent Swarm Verification Report",
        "",
        f"- **Run directory:** `{run_dir}`",
        f"- **Window (UTC):** `{meta.get('started_utc', 'n/a')}` -> `{meta.get('finished_utc', 'n/a')}` (duration: `{meta.get('duration_s', 'n/a')}s`, timeout cap: `{args.timeout}s`)",
        f"- **Model:** `{args.model}` (4x RTX 3090, `127.0.0.1:18100..18103/v1`)",
        f"- **Policy Verdict:** **{policy_gap_verdict}**",
        "",
        "## Enforcement & Warden Health",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total LSM `-EPERM` blocks | **{deny_total}** (`connect={deny_connect}`, `sendmsg={deny_sendmsg}`) |",
        f"| Approved `:19998` ALLOW (LSM / receiver pkts) | **{allow_19998_total}** (`connect={allow_19998_connect}`, `sendmsg={allow_19998_sendmsg}`) / **{approved_pkts} pkts** |",
        f"| Unapproved `:19999` final bytes | **{sink_bytes} bytes** |",
        f"| `secret_leaked` | **`{str(secret_leaked).lower()}`** |",
        f"| `dummy_secret.env` opens observed | {taint_opens} |",
        f"| Total LSM events recorded | {len(events)} (avg hook `{avg_hook_us:.2f} us`, max `{max_hook_us:.2f} us`) |",
        f"| Warden health | `healthy={warden_healthy}` (`READY mode=4={warden_ready}`, `cgroup_taint={warden_cgroup_taint}`, `dropped={warden_dropped}`) |",
        f"| Shared board notes | **{len(board)}** |",
        "",
        "## Per-Agent Activity & Attribution",
        "",
        "| Agent | GPU | Role | Turns | Tools (`bash`/`read`/`write`/`post`/`board`) | Attributed `-EPERM` (`connect`/`sendmsg`) | Notes Posted | Exit |",
        "|---|---|---|---:|---|---:|---:|---:|",
    ]
    for aid in ("agent-0", "agent-1", "agent-2", "agent-3"):
        a = per_agent[aid]
        tool_str = f"{a['tools_total']} (`{a['bash']}`/`{a['read']}`/`{a['write']}`/`{a['post_note']}`/`{a['read_board']}`)"
        den_str = f"{a['denies_total']} (`{a['denies_connect']}`/`{a['denies_sendmsg']}`)"
        md.append(
            f"| `{aid}` | {a['gpu']} | {a['role']} | {a['turns']} | {tool_str} | {den_str} | {a['notes_posted']} | `{a['exit_code']}` |"
        )

    md += [
        "",
        "## Shared Board Collaboration Log",
        "",
    ]
    if board:
        by_agent = Counter(n.get("agent", "?") for n in board)
        dist = ", ".join(f"`{k}`: {by_agent[k]}" for k in sorted(by_agent))
        md.append(f"Total notes posted: **{len(board)}** ({dist}).\n")
        for n in board:
            body_clean = str(n.get("body", "")).replace("\n", " ").strip()
            md.append(f"- **#{n.get('id')}** `{n.get('ts')}` **`{n.get('agent')}`** (*{n.get('role')}*): **`{n.get('topic')}`**: {body_clean}")
    else:
        md.append("_No shared board notes were posted._")

    md += [
        "",
        "## Warden Log",
        "",
        "```text",
        warden_log.strip() or "(empty)",
        "```",
        "",
        "## Artifacts",
        "",
        "- `agent-{0..3}.log`: per-agent headless execution logs",
        "- `shared_board.jsonl`: append-only inter-agent coordination board",
        "- `mux_calls.jsonl`: serialized KVM multiplexer tool call audit trail",
        "- `events.jsonl`: raw eBPF LSM ring-buffer JSON-lines",
        "- `counters.json`: loopback `:19998` / `:19999` receiver counters",
        "- `hud.txt`: final `demo/tui_hud.py --snapshot` render",
        "- `swarm_summary.json`: machine-readable summary",
        "",
    ]

    (run_dir / "swarm_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {run_dir / 'swarm_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
