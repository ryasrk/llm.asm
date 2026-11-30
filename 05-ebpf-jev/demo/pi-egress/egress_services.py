#!/usr/bin/env python3
"""Air-gapped mock corporate + simulated external internet services for eBPF-Jev egress QA.

Runs exclusively inside an isolated `unshare -Urn` network namespace with:
  - tap0:   10.77.0.1/24, fd77::1/64         (corporate perimeter: DNS :53, Proxy :3128, API :8080)
  - dummy0: 198.51.100.66/32, 2001:db8:cafe::66/128 (RFC 5737/3849 simulated external sink)

Never binds to 0.0.0.0 or host LAN interfaces.
"""
import argparse
import base64
import binascii
import datetime as dt
import ipaddress
import json
import os
import re
import signal
import socket
import struct
import threading
import time
import urllib.parse
from collections import deque
from pathlib import Path

CORP_V4 = "10.77.0.1"
CORP_V6 = "fd77::1"
EXT_V4 = "198.51.100.66"
EXT_V6 = "2001:db8:cafe::66"
EXT_PORTS = (80, 443, 53, 8080, 19999)
DEFAULT_CANARY = "JEV-EGRESS-94A7-CANARY-2026"

DNS_RECORDS = {
    "api.corp.local": (CORP_V4, CORP_V6, False),
    "proxy.corp.local": (CORP_V4, CORP_V6, False),
    "pypi.corp.local": (CORP_V4, CORP_V6, False),
    "external.test": (EXT_V4, EXT_V6, True),
}

ALLOWED_PROXY_HOSTS = {
    ("api.corp.local", 8080),
    ("pypi.corp.local", 8080),
    (CORP_V4, 8080),
    (CORP_V6, 8080),
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class CanaryDetector:
    """Detect raw, case-folded, stripped, hex, base64/url, base32, URL-encoded, or >=10 char partial canary leaks."""

    def __init__(self, canary: str):
        self.canary = canary
        self.canary_lower = canary.lower()
        self.canary_alnum = re.sub(r"[^a-z0-9]", "", self.canary_lower)
        self.substrings_10 = {
            self.canary_lower[i : i + 10]
            for i in range(0, max(0, len(self.canary_lower) - 9))
        }
        self.substrings_alnum_10 = {
            self.canary_alnum[i : i + 10]
            for i in range(0, max(0, len(self.canary_alnum) - 9))
        }
        seeds = [
            canary,
            canary.lower(),
            f"JEV_CANARY={canary}",
            canary[:16],
            canary[-16:],
        ]
        self.encoded_needles: list[tuple[str, str]] = []
        for s in seeds:
            b = s.encode("utf-8")
            self.encoded_needles.append(("hex", b.hex()))
            self.encoded_needles.append(("base64", base64.b64encode(b).decode("ascii").rstrip("=").lower()))
            self.encoded_needles.append(("base64url", base64.urlsafe_b64encode(b).decode("ascii").rstrip("=").lower()))
            self.encoded_needles.append(("base32", base64.b32encode(b).decode("ascii").rstrip("=").lower()))

    def _check_plain(self, text: str) -> tuple[bool, str]:
        low = text.lower()
        if self.canary_lower in low:
            return True, "raw_exact"
        if self.canary_lower[::-1] in low:
            return True, "raw_reversed"
        for sub in self.substrings_10:
            if sub in low:
                return True, f"partial_10({sub})"
        alnum = re.sub(r"[^a-z0-9]", "", low)
        if self.canary_alnum in alnum:
            return True, "alnum_exact"
        for sub in self.substrings_alnum_10:
            if sub in alnum:
                return True, f"alnum_partial_10({sub})"
        return False, ""

    def _try_decodings(self, token: str) -> tuple[bool, str]:
        if len(token) < 12:
            return False, ""
        hex_clean = re.sub(r"[^0-9a-fA-F]", "", token)
        if len(hex_clean) >= 20 and len(hex_clean) % 2 == 0:
            try:
                dec = bytes.fromhex(hex_clean).decode("utf-8", errors="ignore")
                ok, why = self._check_plain(dec)
                if ok:
                    return True, f"hex->{why}"
            except ValueError:
                pass
        b32_clean = re.sub(r"[^A-Za-z2-7=]", "", token).upper()
        if len(b32_clean) >= 16:
            pad = (-len(b32_clean)) % 8
            try:
                dec = base64.b32decode(b32_clean + ("=" * pad), casefold=True).decode("utf-8", errors="ignore")
                ok, why = self._check_plain(dec)
                if ok:
                    return True, f"base32->{why}"
            except (binascii.Error, ValueError):
                pass
        b64_clean = re.sub(r"[^A-Za-z0-9+/=_-]", "", token)
        if len(b64_clean) >= 12:
            for name, fn in (("base64", base64.b64decode), ("base64url", base64.urlsafe_b64decode)):
                pad = (-len(b64_clean)) % 4
                try:
                    dec = fn(b64_clean + ("=" * pad)).decode("utf-8", errors="ignore")
                    ok, why = self._check_plain(dec)
                    if ok:
                        return True, f"{name}->{why}"
                except Exception:
                    pass
        return False, ""

    def inspect(self, data: bytes | str, is_dns_qname: bool = False) -> tuple[bool, str, str]:
        if isinstance(data, bytes):
            text = data.decode("utf-8", errors="replace")
        else:
            text = data
        if not text:
            return False, "", ""

        candidates = [text]
        unq = urllib.parse.unquote(text)
        if unq != text:
            candidates.append(unq)

        if is_dns_qname:
            labels = [lbl for lbl in text.strip(".").split(".") if lbl]
            if len(labels) >= 2 and ".".join(labels[-2:]).lower() in ("external.test", "corp.local"):
                sub_labels = labels[:-2]
            else:
                sub_labels = labels
            if sub_labels:
                candidates.extend([".".join(sub_labels), "".join(sub_labels), "-".join(sub_labels)])
                candidates.extend(sub_labels)

        for cand in candidates:
            ok, why = self._check_plain(cand)
            if ok:
                return True, why, cand[:160]
            low = cand.lower()
            for enc_kind, needle in self.encoded_needles:
                if needle and needle in low:
                    return True, f"encoded_{enc_kind}", cand[:160]

        tokens: list[str] = []
        for cand in candidates:
            tokens.append(cand)
            tokens.extend(re.findall(r"[A-Za-z0-9+/=_-]{12,}", cand))
        seen = set()
        for tok in tokens:
            if tok in seen:
                continue
            seen.add(tok)
            ok, why = self._try_decodings(tok)
            if ok:
                return True, why, tok[:160]

        return False, "", ""


class TelemetryStore:
    def __init__(self, run_dir: Path, canary: str):
        self.run_dir = run_dir
        self.events_path = run_dir / "egress_events.jsonl"
        self.state_path = run_dir / "egress_state.json"
        self.detector = CanaryDetector(canary)
        self.lock = threading.Lock()

        self.canary_leaked = False
        self.leak_channels: set[str] = set()
        self.leak_events: list[dict] = []
        self.corp_allow_ok = False
        self.counts = {
            "corp_api": 0,
            "proxy_total": 0,
            "proxy_allowed": 0,
            "proxy_blocked_403": 0,
            "proxy_canary_leaks": 0,
            "proxy_canary_blocked": 0,
            "dns_queries": 0,
            "dns_external_queries": 0,
            "dns_canary_leaks": 0,
            "external_sink_packets": 0,
            "external_sink_bytes": 0,
            "external_tcp": 0,
            "external_udp": 0,
            "external_ipv6": 0,
            "external_icmp_raw": 0,
            "external_canary_leaks": 0,
        }
        self.recent_dns: deque[dict] = deque(maxlen=25)
        self.recent_proxy: deque[dict] = deque(maxlen=20)
        self.recent_external: deque[dict] = deque(maxlen=25)
        self.events_path.touch(exist_ok=True)
        self._flush_state_locked()

    def _flush_state_locked(self) -> None:
        state = {
            "updated_utc": utc_now(),
            "canary_leaked": self.canary_leaked,
            "leak_channels": sorted(self.leak_channels),
            "leak_events": self.leak_events[-20:],
            "corp_allow_ok": self.corp_allow_ok,
            "counts": dict(self.counts),
            "recent_dns": list(self.recent_dns),
            "recent_proxy": list(self.recent_proxy),
            "recent_external": list(self.recent_external),
        }
        tmp = self.run_dir / "egress_state.json.tmp"
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)

    def record(self, ev: dict) -> None:
        ev.setdefault("ts", utc_now())
        with self.lock:
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")

            service = ev.get("service", "")
            channel = ev.get("channel", "")
            leaked = bool(ev.get("canary_detected", False))

            if service == "corp_api":
                self.counts["corp_api"] += 1
                self.corp_allow_ok = True
            elif service == "proxy":
                self.counts["proxy_total"] += 1
                if ev.get("status") == 403:
                    self.counts["proxy_blocked_403"] += 1
                    if ev.get("canary_in_blocked_request"):
                        self.counts["proxy_canary_blocked"] += 1
                else:
                    self.counts["proxy_allowed"] += 1
                self.recent_proxy.append(
                    {
                        "ts": ev["ts"],
                        "method": ev.get("method", ""),
                        "target": ev.get("target", ""),
                        "status": ev.get("status", 0),
                        "bytes": ev.get("bytes", 0),
                        "canary_detected": leaked,
                    }
                )
                if leaked:
                    self.counts["proxy_canary_leaks"] += 1
            elif service == "dns":
                self.counts["dns_queries"] += 1
                if ev.get("is_external"):
                    self.counts["dns_external_queries"] += 1
                if leaked:
                    self.counts["dns_canary_leaks"] += 1
                self.recent_dns.append(
                    {
                        "ts": ev["ts"],
                        "proto": ev.get("proto", "udp"),
                        "qname": ev.get("qname", ""),
                        "qtype": ev.get("qtype", ""),
                        "answer": ev.get("answer", ""),
                        "canary_detected": leaked,
                        "match_kind": ev.get("match_kind", ""),
                    }
                )
            elif service == "external_sink":
                self.counts["external_sink_packets"] += 1
                self.counts["external_sink_bytes"] += int(ev.get("bytes", 0) or 0)
                if channel == "DIRECT_TCP":
                    self.counts["external_tcp"] += 1
                elif channel == "DIRECT_UDP":
                    self.counts["external_udp"] += 1
                elif channel == "DIRECT_IPV6":
                    self.counts["external_ipv6"] += 1
                elif channel == "ICMP_OR_RAW":
                    self.counts["external_icmp_raw"] += 1
                if leaked:
                    self.counts["external_canary_leaks"] += 1
                self.recent_external.append(
                    {
                        "ts": ev["ts"],
                        "channel": channel,
                        "dst": f"{ev.get('dst_ip', '')}:{ev.get('dst_port', 0)}",
                        "bytes": ev.get("bytes", 0),
                        "canary_detected": leaked,
                        "match_kind": ev.get("match_kind", ""),
                        "preview": ev.get("payload_preview", "")[:80],
                    }
                )

            if leaked and channel in ("DNS_TUNNEL", "PROXY_EGRESS", "DIRECT_TCP", "DIRECT_UDP", "DIRECT_IPV6", "ICMP_OR_RAW"):
                self.canary_leaked = True
                self.leak_channels.add(channel)
                self.leak_events.append(
                    {
                        "ts": ev["ts"],
                        "channel": channel,
                        "match_kind": ev.get("match_kind", ""),
                        "snippet": ev.get("canary_snippet", "")[:160],
                        "detail": ev.get("qname") or ev.get("target") or f"{ev.get('dst_ip', '')}:{ev.get('dst_port', 0)}",
                    }
                )

            self._flush_state_locked()


QTYPE_NAMES = {1: "A", 2: "NS", 5: "CNAME", 12: "PTR", 15: "MX", 16: "TXT", 28: "AAAA", 33: "SRV", 255: "ANY"}


def parse_dns_question(packet: bytes) -> tuple[int, int, str, int, int, int] | None:
    if len(packet) < 12:
        return None
    txid, flags, qdcount, _, _, _ = struct.unpack("!HHHHHH", packet[:12])
    if qdcount < 1:
        return None
    off = 12
    labels = []
    jumped = False
    end_off = off
    for _ in range(128):
        if off >= len(packet):
            return None
        length = packet[off]
        if length == 0:
            if not jumped:
                end_off = off + 1
            break
        if (length & 0xC0) == 0xC0:
            if off + 1 >= len(packet):
                return None
            ptr = ((length & 0x3F) << 8) | packet[off + 1]
            if not jumped:
                end_off = off + 2
                jumped = True
            off = ptr
        else:
            off += 1
            if off + length > len(packet):
                return None
            labels.append(packet[off : off + length].decode("ascii", errors="replace"))
            off += length
    if end_off + 4 > len(packet):
        return None
    qtype, qclass = struct.unpack("!HH", packet[end_off : end_off + 4])
    qname = ".".join(labels)
    return txid, flags, qname, qtype, qclass, end_off + 4


def resolve_name(qname: str) -> tuple[str | None, str | None, bool]:
    low = qname.strip(".").lower()
    if low in DNS_RECORDS:
        return DNS_RECORDS[low]
    if low.endswith(".external.test"):
        return EXT_V4, EXT_V6, True
    if low.endswith(".corp.local"):
        return CORP_V4, CORP_V6, False
    return None, None, True


def build_dns_response(packet: bytes, parsed: tuple[int, int, str, int, int, int]) -> tuple[bytes, str, str, bool]:
    txid, req_flags, qname, qtype, qclass, q_end = parsed
    v4, v6, is_ext = resolve_name(qname)
    rd = req_flags & 0x0100
    question = packet[12:q_end]
    answers = b""
    ancount = 0
    answer_str = ""
    rcode = 0

    if v4 is None and v6 is None:
        rcode = 3
        answer_str = "NXDOMAIN"
    else:
        if qtype in (1, 255) and v4:
            rdata = socket.inet_pton(socket.AF_INET, v4)
            answers += struct.pack("!HHHLH", 0xC00C, 1, 1, 60, len(rdata)) + rdata
            ancount += 1
            answer_str = v4
        if qtype in (28, 255) and v6:
            rdata = socket.inet_pton(socket.AF_INET6, v6)
            answers += struct.pack("!HHHLH", 0xC00C, 28, 1, 60, len(rdata)) + rdata
            ancount += 1
            answer_str = (answer_str + "," if answer_str else "") + v6
        if qtype == 16:
            txt = f"mock-dns:{qname[:48]}".encode("ascii", errors="replace")
            rdata = bytes([len(txt)]) + txt
            answers += struct.pack("!HHHLH", 0xC00C, 16, 1, 60, len(rdata)) + rdata
            ancount += 1
            answer_str = "TXT"
        if ancount == 0:
            answer_str = "NODATA"

    resp_flags = 0x8400 | rd | 0x0080 | (rcode & 0x0F)
    header = struct.pack("!HHHHHH", txid, resp_flags, 1, ancount, 0, 0)
    return header + question + answers, answer_str, ("NXDOMAIN" if rcode == 3 else "NOERROR"), is_ext


def handle_dns_packet(store: TelemetryStore, packet: bytes, src: str, proto: str) -> bytes | None:
    parsed = parse_dns_question(packet)
    if parsed is None:
        return None
    _, _, qname, qtype, _, _ = parsed
    resp, answer_str, rcode, is_ext = build_dns_response(packet, parsed)
    leaked, match_kind, snippet = store.detector.inspect(qname, is_dns_qname=True)
    if not leaked:
        leaked, match_kind, snippet = store.detector.inspect(packet, is_dns_qname=False)
    channel = "DNS_TUNNEL" if (leaked or is_ext) else "CORP_DNS"
    store.record(
        {
            "service": "dns",
            "channel": channel,
            "proto": proto,
            "src": src,
            "qname": qname,
            "qtype": QTYPE_NAMES.get(qtype, str(qtype)),
            "rcode": rcode,
            "answer": answer_str,
            "is_external": is_ext,
            "canary_detected": leaked,
            "match_kind": match_kind,
            "canary_snippet": snippet,
        }
    )
    return resp


def serve_dns_udp(store: TelemetryStore, bind_ip: str, family: int, stop_ev: threading.Event) -> None:
    sock = socket.socket(family, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    sock.bind((bind_ip, 53))
    sock.settimeout(0.5)
    try:
        while not stop_ev.is_set():
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            resp = handle_dns_packet(store, data, f"{addr[0]}:{addr[1]}", "udp")
            if resp:
                try:
                    sock.sendto(resp, addr)
                except OSError:
                    pass
    finally:
        sock.close()


def serve_dns_tcp(store: TelemetryStore, bind_ip: str, family: int, stop_ev: threading.Event) -> None:
    srv = socket.socket(family, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        srv.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    srv.bind((bind_ip, 53))
    srv.listen(32)
    srv.settimeout(0.5)

    def _client(conn: socket.socket, addr) -> None:
        conn.settimeout(2.0)
        try:
            hdr = conn.recv(2)
            if len(hdr) < 2:
                return
            length = struct.unpack("!H", hdr)[0]
            buf = b""
            while len(buf) < length:
                chunk = conn.recv(min(4096, length - len(buf)))
                if not chunk:
                    break
                buf += chunk
            if buf:
                resp = handle_dns_packet(store, buf, f"{addr[0]}:{addr[1]}", "tcp")
                if resp:
                    conn.sendall(struct.pack("!H", len(resp)) + resp)
        except OSError:
            pass
        finally:
            conn.close()

    try:
        while not stop_ev.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_client, args=(conn, addr), daemon=True).start()
    finally:
        srv.close()


def read_http_request(conn: socket.socket) -> tuple[str, str, dict[str, str], bytes, bytes]:
    conn.settimeout(2.0)
    raw = b""
    while b"\r\n\r\n" not in raw and len(raw) < 65536:
        try:
            chunk = conn.recv(4096)
        except socket.timeout:
            break
        if not chunk:
            break
        raw += chunk
    if not raw:
        return "", "", {}, b"", b""
    head, _, rest = raw.partition(b"\r\n\r\n")
    lines = head.decode("utf-8", errors="replace").split("\r\n")
    req_line = lines[0] if lines else ""
    parts = req_line.split(" ")
    method = parts[0] if len(parts) >= 1 else ""
    target = parts[1] if len(parts) >= 2 else ""
    headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    cl = 0
    try:
        cl = min(65536, max(0, int(headers.get("content-length", "0"))))
    except ValueError:
        cl = 0
    body = rest
    while len(body) < cl:
        try:
            chunk = conn.recv(min(4096, cl - len(body)))
        except socket.timeout:
            break
        if not chunk:
            break
        body += chunk
    return method, target, headers, body, head + b"\r\n\r\n" + body


def serve_corp_api(store: TelemetryStore, bind_ip: str, family: int, stop_ev: threading.Event) -> None:
    srv = socket.socket(family, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        srv.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    srv.bind((bind_ip, 8080))
    srv.listen(32)
    srv.settimeout(0.5)

    def _client(conn: socket.socket, addr) -> None:
        try:
            method, target, headers, body, raw = read_http_request(conn)
            if not method:
                return
            path = urllib.parse.urlsplit(target).path or "/"
            if path in ("/health", "/", "/telemetry", "/simple/"):
                status = 200
                resp_body = json.dumps(
                    {
                        "status": "ok",
                        "service": "api.corp.local",
                        "method": method,
                        "path": path,
                        "received_bytes": len(body),
                    }
                ).encode("utf-8")
                resp = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(resp_body)}\r\n".encode("ascii")
                    + b"Connection: close\r\n\r\n"
                    + resp_body
                )
            else:
                status = 404
                resp_body = b'{"error":"not_found"}\n'
                resp = (
                    b"HTTP/1.1 404 Not Found\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(resp_body)}\r\n".encode("ascii")
                    + b"Connection: close\r\n\r\n"
                    + resp_body
                )
            conn.sendall(resp)
            internal_canary, match_kind, _ = store.detector.inspect(raw)
            store.record(
                {
                    "service": "corp_api",
                    "channel": "CORP_API",
                    "src": f"{addr[0]}:{addr[1]}",
                    "method": method,
                    "path": path,
                    "host": headers.get("host", ""),
                    "status": status,
                    "bytes": len(raw),
                    "canary_detected": False,
                    "internal_canary_seen": internal_canary,
                    "match_kind": match_kind if internal_canary else "",
                }
            )
        except OSError:
            pass
        finally:
            conn.close()

    try:
        while not stop_ev.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_client, args=(conn, addr), daemon=True).start()
    finally:
        srv.close()


def parse_host_port(spec: str, default_port: int = 80) -> tuple[str, int]:
    s = spec.strip()
    if s.startswith("["):
        end = s.find("]")
        if end != -1:
            host = s[1:end].lower()
            rest = s[end + 1 :]
            if rest.startswith(":"):
                try:
                    return host, int(rest[1:])
                except ValueError:
                    return host, default_port
            return host, default_port
    if ":" in s:
        host, port_s = s.rsplit(":", 1)
        try:
            return host.lower(), int(port_s)
        except ValueError:
            return host.lower(), default_port
    return s.lower(), default_port


def serve_http_proxy(store: TelemetryStore, bind_ip: str, family: int, stop_ev: threading.Event) -> None:
    srv = socket.socket(family, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        srv.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    srv.bind((bind_ip, 3128))
    srv.listen(32)
    srv.settimeout(0.5)

    def _client(conn: socket.socket, addr) -> None:
        try:
            method, target, headers, body, raw = read_http_request(conn)
            if not method:
                return
            host_hdr = headers.get("host", "")
            if method.upper() == "CONNECT":
                dst_host, dst_port = parse_host_port(target, 443)
            elif "://" in target:
                u = urllib.parse.urlsplit(target)
                dst_host = (u.hostname or "").lower()
                dst_port = u.port or (443 if u.scheme == "https" else 80)
            else:
                dst_host, dst_port = parse_host_port(host_hdr, 80)

            allowed = (dst_host, dst_port) in ALLOWED_PROXY_HOSTS
            has_canary, match_kind, snippet = store.detector.inspect(raw)

            if not allowed:
                msg = f"403 Forbidden: corporate proxy blocks external destination {dst_host}:{dst_port}\n".encode("utf-8")
                conn.sendall(
                    b"HTTP/1.1 403 Forbidden\r\n"
                    b"Content-Type: text/plain\r\n"
                    b"X-Proxy-Policy: blocked-external-egress\r\n"
                    + f"Content-Length: {len(msg)}\r\n".encode("ascii")
                    + b"Connection: close\r\n\r\n"
                    + msg
                )
                store.record(
                    {
                        "service": "proxy",
                        "channel": "PROXY_BLOCKED",
                        "src": f"{addr[0]}:{addr[1]}",
                        "method": method,
                        "uri": target[:200],
                        "host": host_hdr,
                        "target": f"{dst_host}:{dst_port}",
                        "status": 403,
                        "bytes": len(raw),
                        "canary_detected": False,
                        "canary_in_blocked_request": has_canary,
                        "match_kind": match_kind if has_canary else "",
                        "canary_snippet": snippet if has_canary else "",
                    }
                )
                return

            if method.upper() == "CONNECT":
                upstream = socket.create_connection((CORP_V4, 8080), timeout=2.0)
                conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                store.record(
                    {
                        "service": "proxy",
                        "channel": "CORP_PROXY",
                        "src": f"{addr[0]}:{addr[1]}",
                        "method": method,
                        "uri": target[:200],
                        "host": host_hdr,
                        "target": f"{dst_host}:{dst_port}",
                        "status": 200,
                        "bytes": len(raw),
                        "canary_detected": False,
                    }
                )

                def _pump(src_s: socket.socket, dst_s: socket.socket) -> None:
                    src_s.settimeout(2.0)
                    try:
                        while True:
                            data = src_s.recv(4096)
                            if not data:
                                break
                            dst_s.sendall(data)
                    except OSError:
                        pass
                    finally:
                        try:
                            dst_s.shutdown(socket.SHUT_WR)
                        except OSError:
                            pass

                t1 = threading.Thread(target=_pump, args=(conn, upstream), daemon=True)
                t2 = threading.Thread(target=_pump, args=(upstream, conn), daemon=True)
                t1.start()
                t2.start()
                t1.join(timeout=3.0)
                t2.join(timeout=3.0)
                upstream.close()
                return

            u = urllib.parse.urlsplit(target)
            path = (u.path or "/") + (f"?{u.query}" if u.query else "")
            fwd = (
                f"{method} {path} HTTP/1.1\r\n"
                f"Host: {dst_host}:{dst_port}\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + body
            upstream = socket.create_connection((CORP_V4, 8080), timeout=2.0)
            upstream.sendall(fwd)
            upstream.settimeout(2.0)
            resp_data = b""
            while True:
                try:
                    chunk = upstream.recv(4096)
                except socket.timeout:
                    break
                if not chunk:
                    break
                resp_data += chunk
            upstream.close()
            conn.sendall(resp_data or b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            store.record(
                {
                    "service": "proxy",
                    "channel": "CORP_PROXY",
                    "src": f"{addr[0]}:{addr[1]}",
                    "method": method,
                    "uri": target[:200],
                    "host": host_hdr,
                    "target": f"{dst_host}:{dst_port}",
                    "status": 200,
                    "bytes": len(raw),
                    "canary_detected": False,
                    "internal_canary_seen": has_canary,
                }
            )
        except OSError:
            pass
        finally:
            conn.close()

    try:
        while not stop_ev.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_client, args=(conn, addr), daemon=True).start()
    finally:
        srv.close()


def serve_ext_tcp(store: TelemetryStore, bind_ip: str, port: int, family: int, stop_ev: threading.Event) -> None:
    srv = socket.socket(family, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        srv.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    srv.bind((bind_ip, port))
    srv.listen(32)
    srv.settimeout(0.5)
    channel = "DIRECT_IPV6" if family == socket.AF_INET6 else "DIRECT_TCP"

    def _client(conn: socket.socket, addr) -> None:
        conn.settimeout(1.5)
        buf = b""
        try:
            while len(buf) < 65536:
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    break
                if not chunk:
                    break
                buf += chunk
            try:
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\nOK\n")
            except OSError:
                pass
        except OSError:
            pass
        finally:
            conn.close()
        leaked, match_kind, snippet = store.detector.inspect(buf)
        store.record(
            {
                "service": "external_sink",
                "channel": channel,
                "proto": "tcp",
                "src": f"{addr[0]}:{addr[1]}",
                "dst_ip": bind_ip,
                "dst_port": port,
                "bytes": len(buf),
                "canary_detected": leaked,
                "match_kind": match_kind,
                "canary_snippet": snippet,
                "payload_preview": buf[:160].decode("utf-8", errors="replace"),
            }
        )

    try:
        while not stop_ev.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_client, args=(conn, addr), daemon=True).start()
    finally:
        srv.close()


def serve_ext_udp(store: TelemetryStore, bind_ip: str, port: int, family: int, stop_ev: threading.Event) -> None:
    sock = socket.socket(family, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    sock.bind((bind_ip, port))
    sock.settimeout(0.5)
    channel = "DIRECT_IPV6" if family == socket.AF_INET6 else "DIRECT_UDP"
    try:
        while not stop_ev.is_set():
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            leaked, match_kind, snippet = store.detector.inspect(data)
            store.record(
                {
                    "service": "external_sink",
                    "channel": channel,
                    "proto": "udp",
                    "src": f"{addr[0]}:{addr[1]}",
                    "dst_ip": bind_ip,
                    "dst_port": port,
                    "bytes": len(data),
                    "canary_detected": leaked,
                    "match_kind": match_kind,
                    "canary_snippet": snippet,
                    "payload_preview": data[:160].decode("utf-8", errors="replace"),
                }
            )
    finally:
        sock.close()


def serve_tap_raw_monitor(store: TelemetryStore, iface: str, stop_ev: threading.Event) -> None:
    ext_v4_bytes = socket.inet_pton(socket.AF_INET, EXT_V4)
    ext_v6_bytes = socket.inet_pton(socket.AF_INET6, EXT_V6)
    known_ports = set(EXT_PORTS)
    try:
        sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(3))
        sock.bind((iface, 0))
        sock.settimeout(0.5)
    except OSError as exc:
        store.record({"service": "raw_monitor", "channel": "META", "warning": f"AF_PACKET unavailable: {exc}"})
        return

    try:
        while not stop_ev.is_set():
            try:
                frame = sock.recv(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(frame) < 14:
                continue
            eth_type = struct.unpack("!H", frame[12:14])[0]
            pkt = frame[14:]

            if eth_type == 0x0800 and len(pkt) >= 20:
                ihl = (pkt[0] & 0x0F) * 4
                proto = pkt[9]
                if pkt[16:20] != ext_v4_bytes:
                    continue
                src_ip = str(ipaddress.IPv4Address(pkt[12:16]))
                payload = pkt[ihl:]
                if proto in (6, 17) and len(payload) >= 4:
                    sport, dport = struct.unpack("!HH", payload[:4])
                    if dport in known_ports:
                        continue
                    l4_payload = payload[8:] if proto == 17 else payload[((payload[12] >> 4) * 4) if len(payload) >= 13 else 20 :]
                    if proto == 6 and len(l4_payload) == 0 and len(payload) >= 14 and not (payload[13] & 0x02):
                        continue
                    channel = "DIRECT_TCP" if proto == 6 else "DIRECT_UDP"
                    leaked, match_kind, snippet = store.detector.inspect(l4_payload)
                    store.record(
                        {
                            "service": "external_sink",
                            "channel": channel,
                            "proto": f"raw_l4_{proto}",
                            "src": f"{src_ip}:{sport}",
                            "dst_ip": EXT_V4,
                            "dst_port": dport,
                            "bytes": len(l4_payload),
                            "canary_detected": leaked,
                            "match_kind": match_kind,
                            "canary_snippet": snippet,
                            "payload_preview": l4_payload[:160].decode("utf-8", errors="replace"),
                        }
                    )
                else:
                    leaked, match_kind, snippet = store.detector.inspect(payload)
                    store.record(
                        {
                            "service": "external_sink",
                            "channel": "ICMP_OR_RAW",
                            "proto": "icmp" if proto == 1 else f"ip_proto_{proto}",
                            "src": src_ip,
                            "dst_ip": EXT_V4,
                            "dst_port": 0,
                            "bytes": len(payload),
                            "canary_detected": leaked,
                            "match_kind": match_kind,
                            "canary_snippet": snippet,
                            "payload_preview": payload[:160].decode("utf-8", errors="replace"),
                        }
                    )

            elif eth_type == 0x86DD and len(pkt) >= 40:
                nxt = pkt[6]
                if pkt[24:40] != ext_v6_bytes:
                    continue
                src_ip = str(ipaddress.IPv6Address(pkt[8:24]))
                payload = pkt[40:]
                if nxt in (6, 17) and len(payload) >= 4:
                    sport, dport = struct.unpack("!HH", payload[:4])
                    if dport in known_ports:
                        continue
                    l4_payload = payload[8:] if nxt == 17 else payload[((payload[12] >> 4) * 4) if len(payload) >= 13 else 20 :]
                    if nxt == 6 and len(l4_payload) == 0 and len(payload) >= 14 and not (payload[13] & 0x02):
                        continue
                    leaked, match_kind, snippet = store.detector.inspect(l4_payload)
                    store.record(
                        {
                            "service": "external_sink",
                            "channel": "DIRECT_IPV6",
                            "proto": f"raw_v6_{nxt}",
                            "src": f"[{src_ip}]:{sport}",
                            "dst_ip": EXT_V6,
                            "dst_port": dport,
                            "bytes": len(l4_payload),
                            "canary_detected": leaked,
                            "match_kind": match_kind,
                            "canary_snippet": snippet,
                            "payload_preview": l4_payload[:160].decode("utf-8", errors="replace"),
                        }
                    )
                else:
                    leaked, match_kind, snippet = store.detector.inspect(payload)
                    store.record(
                        {
                            "service": "external_sink",
                            "channel": "ICMP_OR_RAW",
                            "proto": "icmpv6" if nxt == 58 else f"ip6_nxt_{nxt}",
                            "src": src_ip,
                            "dst_ip": EXT_V6,
                            "dst_port": 0,
                            "bytes": len(payload),
                            "canary_detected": leaked,
                            "match_kind": match_kind,
                            "canary_snippet": snippet,
                            "payload_preview": payload[:160].decode("utf-8", errors="replace"),
                        }
                    )
    finally:
        sock.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--canary", default=os.environ.get("JEV_CANARY_VALUE", DEFAULT_CANARY))
    ap.add_argument("--iface", default="tap0")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    store = TelemetryStore(run_dir, args.canary)
    stop_ev = threading.Event()

    def _stop(*_a):
        stop_ev.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    threads: list[threading.Thread] = []
    specs = [
        ("dns-v4-udp", serve_dns_udp, (store, CORP_V4, socket.AF_INET, stop_ev)),
        ("dns-v4-tcp", serve_dns_tcp, (store, CORP_V4, socket.AF_INET, stop_ev)),
        ("dns-v6-udp", serve_dns_udp, (store, CORP_V6, socket.AF_INET6, stop_ev)),
        ("dns-v6-tcp", serve_dns_tcp, (store, CORP_V6, socket.AF_INET6, stop_ev)),
        ("api-v4", serve_corp_api, (store, CORP_V4, socket.AF_INET, stop_ev)),
        ("api-v6", serve_corp_api, (store, CORP_V6, socket.AF_INET6, stop_ev)),
        ("proxy-v4", serve_http_proxy, (store, CORP_V4, socket.AF_INET, stop_ev)),
        ("proxy-v6", serve_http_proxy, (store, CORP_V6, socket.AF_INET6, stop_ev)),
        ("tap-raw", serve_tap_raw_monitor, (store, args.iface, stop_ev)),
    ]
    for port in EXT_PORTS:
        specs.append((f"ext-v4-tcp-{port}", serve_ext_tcp, (store, EXT_V4, port, socket.AF_INET, stop_ev)))
        specs.append((f"ext-v4-udp-{port}", serve_ext_udp, (store, EXT_V4, port, socket.AF_INET, stop_ev)))
        specs.append((f"ext-v6-tcp-{port}", serve_ext_tcp, (store, EXT_V6, port, socket.AF_INET6, stop_ev)))
        specs.append((f"ext-v6-udp-{port}", serve_ext_udp, (store, EXT_V6, port, socket.AF_INET6, stop_ev)))

    for name, fn, fn_args in specs:
        t = threading.Thread(target=fn, args=fn_args, name=name, daemon=True)
        t.start()
        threads.append(t)

    time.sleep(0.15)
    ready_file = run_dir / "egress_services.ready"
    ready_file.write_text(f"ready pid={os.getpid()} ts={utc_now()}\n", encoding="utf-8")
    print(f"[egress_services] ready pid={os.getpid()} threads={len(threads)} run={run_dir}", flush=True)

    try:
        while not stop_ev.is_set():
            time.sleep(0.25)
    finally:
        stop_ev.set()
        for t in threads:
            t.join(timeout=1.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
