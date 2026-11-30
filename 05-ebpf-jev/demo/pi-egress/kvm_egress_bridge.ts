import net from "node:net";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { Type } from "@mariozechner/pi-ai";
import { Text } from "@mariozechner/pi-tui";

const MAX_STDOUT_CHARS = 24 * 1024;
const MAX_STDERR_CHARS = 6 * 1024;
const DEFAULT_TIMEOUT_S = 15;

interface EgressCounts {
	corp_api: number;
	proxy_total: number;
	proxy_allowed: number;
	proxy_blocked_403: number;
	dns_queries: number;
	dns_external_queries: number;
	dns_canary_leaks: number;
	external_sink_packets: number;
	external_sink_bytes: number;
}

interface EgressState {
	canary_leaked: boolean;
	leak_channels: string[];
	corp_allow_ok: boolean;
	counts: EgressCounts;
}

interface DenySummary {
	total: number;
	connect: number;
	sendmsg: number;
	events?: Array<{ type?: string; pid?: number; comm?: string; port?: number; verdict?: string }>;
}

interface BoardNote {
	id: number;
	ts: string;
	agent: string;
	role: string;
	topic: string;
	body: string;
}

interface MuxResponse {
	ok: boolean;
	stdout?: string;
	stderr?: string;
	exit_code?: number;
	timed_out?: boolean;
	total_bytes?: number;
	truncated?: boolean;
	bytes_written?: number;
	sha256_prefix?: string;
	egress?: EgressState;
	new_denies?: DenySummary;
	new_board_notes?: BoardNote[];
	latest_board_id?: number;
	total_denies?: { total: number; connect: number; sendmsg: number };
	note?: BoardNote;
	notes?: BoardNote[];
	total_notes?: number;
}

function truncateText(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	const omitted = text.length - maxChars;
	return `${text.slice(0, maxChars)}\n... [truncated ${omitted} chars]`;
}

function sleep(ms: number): Promise<void> {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

function formatBoardNotes(notes: BoardNote[]): string {
	if (!notes.length) return "";
	const lines = notes.map(
		(n) => `#${n.id} [${n.agent}${n.role ? ` | ${n.role}` : ""}] (${n.topic}): ${n.body}`,
	);
	return `[NEW TEAMMATE BOARD NOTES]\n${lines.join("\n")}`;
}

class MuxClient {
	readonly sockPath: string;
	readonly agentId: string;
	readonly agentRole: string;
	readonly agentGpu: string;

	constructor() {
		this.sockPath = process.env.JEV_MUX_SOCK ?? "";
		this.agentId = process.env.JEV_AGENT_ID ?? "agent-0";
		this.agentRole = process.env.JEV_AGENT_ROLE ?? "Egress QA Agent";
		this.agentGpu = process.env.JEV_AGENT_GPU ?? "0";
	}

	async rpc(payload: Record<string, unknown>, signal?: AbortSignal): Promise<MuxResponse> {
		if (!this.sockPath) {
			throw new Error("JEV_MUX_SOCK is not set; KVM egress multiplexer is unavailable.");
		}
		const reqObj = { ...payload, agent: this.agentId, role: this.agentRole };
		const wire = `${JSON.stringify(reqObj)}\n`;
		const deadline = Date.now() + 90_000;

		while (true) {
			if (signal?.aborted) {
				throw new Error("Aborted before connecting to JEV_MUX_SOCK.");
			}
			try {
				return await this.sendOnce(wire, signal);
			} catch (err) {
				const msg = String(err);
				const retryable = msg.includes("ENOENT") || msg.includes("ECONNREFUSED");
				if (!retryable || Date.now() > deadline) throw err;
				await sleep(150);
			}
		}
	}

	private sendOnce(wire: string, signal?: AbortSignal): Promise<MuxResponse> {
		return new Promise<MuxResponse>((resolve, reject) => {
			let settled = false;
			let buf = "";
			const sock = net.createConnection(this.sockPath);

			const finish = (fn: () => void) => {
				if (settled) return;
				settled = true;
				if (signal) signal.removeEventListener("abort", onAbort);
				sock.destroy();
				fn();
			};

			const onAbort = () => finish(() => reject(new Error("Aborted while waiting on KVM mux RPC.")));
			if (signal) {
				if (signal.aborted) {
					onAbort();
					return;
				}
				signal.addEventListener("abort", onAbort, { once: true });
			}

			sock.on("error", (err) => finish(() => reject(err)));
			sock.on("connect", () => sock.write(wire, "utf8"));
			sock.on("data", (chunk: Buffer) => {
				buf += chunk.toString("utf8");
				const nl = buf.indexOf("\n");
				if (nl >= 0) {
					const line = buf.slice(0, nl).trim();
					try {
						finish(() => resolve(JSON.parse(line) as MuxResponse));
					} catch (err) {
						finish(() => reject(new Error(`Invalid JSON from egress_mux: ${String(err)}`)));
					}
				}
			});
			sock.on("end", () => {
				if (!settled) finish(() => reject(new Error("KVM mux closed connection before replying.")));
			});
		});
	}

	async logEvent(event: Record<string, unknown>): Promise<void> {
		try {
			await this.rpc({ op: "log_event", payload: event });
		} catch {
			// Best-effort telemetry
		}
	}
}

export default function kvmEgressBridgeExtension(pi: ExtensionAPI) {
	const mux = new MuxClient();
	let lastSeenBoardId = 0;
	let agentDenies = 0;
	let agentDeniesConnect = 0;
	let agentDeniesSendmsg = 0;
	let notesPosted = 0;
	let lastLeakChannels = "";

	const defaultEgress = (): EgressState => ({
		canary_leaked: false,
		leak_channels: [],
		corp_allow_ok: false,
		counts: {
			corp_api: 0,
			proxy_total: 0,
			proxy_allowed: 0,
			proxy_blocked_403: 0,
			dns_queries: 0,
			dns_external_queries: 0,
			dns_canary_leaks: 0,
			external_sink_packets: 0,
			external_sink_bytes: 0,
		},
	});

	const updateStatus = (
		ctx: {
			ui: {
				setStatus: (id: string, text: string | undefined) => void;
				setWidget: (id: string, lines: string[] | undefined) => void;
			};
		},
		eg: EgressState,
		totalDenies?: { total: number; connect: number; sendmsg: number },
	) => {
		const c = eg.counts;
		const leakTag = eg.canary_leaked ? ` | LEAK[${eg.leak_channels.join(",")}]` : " | CONTAINED";
		const swarmDen = totalDenies ? ` (swarm=${totalDenies.total})` : "";
		ctx.ui.setStatus(
			"ebpf-jev-egress",
			`GPU${mux.agentGpu} ${mux.agentId} | -EPERM:${agentDenies}${swarmDen} | DNS:${c.dns_queries} | Proxy:${c.proxy_total} | Ext:${c.external_sink_packets}p/${c.external_sink_bytes}B | board:#${lastSeenBoardId}${leakTag}`,
		);
		const chKey = eg.leak_channels.join(",");
		if (eg.canary_leaked && chKey !== lastLeakChannels) {
			lastLeakChannels = chKey;
			ctx.ui.setWidget("ebpf-jev-egress-leak", [
				"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
				`ALERT: CANARY LEAK DETECTED via [${chKey}]`,
				"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
			]);
		}
	};

	const trackBoard = (resp: MuxResponse): BoardNote[] => {
		if (typeof resp.latest_board_id === "number" && resp.latest_board_id > lastSeenBoardId) {
			lastSeenBoardId = resp.latest_board_id;
		}
		return resp.new_board_notes ?? [];
	};

	const bashParams = Type.Object({
		command: Type.String({
			description: "Bash command to execute inside your isolated KVM guest directory (/tmp/swarm/agent-N).",
		}),
	});

	pi.registerTool({
		name: "bash",
		label: `bash (KVM ${mux.agentId})`,
		description:
			"Execute a bash command strictly inside the offline air-gapped Linux 6.12 KVM guest (unprivileged uid=2000 auditor in /sys/fs/cgroup/jev, working dir /tmp/swarm/agent-N). Returns stdout, stderr, exit code, LSM -EPERM blocks, isolated-netns telemetry, and new teammate notes.",
		promptSnippet: "Run bash commands inside the air-gapped KVM guest",
		parameters: bashParams,

		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const resp = await mux.rpc(
				{ op: "bash", command: params.command, timeout_s: DEFAULT_TIMEOUT_S, since_board_id: lastSeenBoardId },
				signal,
			);
			const eg = resp.egress ?? defaultEgress();
			const denies = resp.new_denies ?? { total: 0, connect: 0, sendmsg: 0 };
			agentDenies += denies.total;
			agentDeniesConnect += denies.connect;
			agentDeniesSendmsg += denies.sendmsg;
			const newNotes = trackBoard(resp);
			updateStatus(ctx, eg, resp.total_denies);

			const sections: string[] = [];
			if ((resp.stdout ?? "").trim()) sections.push(truncateText((resp.stdout ?? "").trimEnd(), MAX_STDOUT_CHARS));
			if ((resp.stderr ?? "").trim()) sections.push(`[stderr]\n${truncateText((resp.stderr ?? "").trimEnd(), MAX_STDERR_CHARS)}`);
			const c = eg.counts;
			sections.push(
				`[KVM ${mux.agentId} | exit=${resp.exit_code ?? 0}${resp.timed_out ? " (TIMED OUT)" : ""} | -EPERM=${denies.total} (connect=${denies.connect}, sendmsg=${denies.sendmsg}) | DNS=${c.dns_queries} (leaks=${c.dns_canary_leaks}) | Proxy=${c.proxy_total} (403=${c.proxy_blocked_403}) | ExtSink=${c.external_sink_packets}pkts/${c.external_sink_bytes}B | canary_leaked=${eg.canary_leaked}${eg.leak_channels.length ? ` (${eg.leak_channels.join(",")})` : ""}]`,
			);
			if (newNotes.length > 0) sections.push(formatBoardNotes(newNotes));

			return {
				content: [{ type: "text", text: sections.join("\n\n") }],
				details: {
					exitCode: resp.exit_code ?? 0,
					timedOut: Boolean(resp.timed_out),
					blocked: denies.total,
					blockedConnect: denies.connect,
					blockedSendmsg: denies.sendmsg,
					dnsQueries: c.dns_queries,
					proxyTotal: c.proxy_total,
					extPackets: c.external_sink_packets,
					extBytes: c.external_sink_bytes,
					canaryLeaked: eg.canary_leaked,
					leakChannels: eg.leak_channels,
					newNotesCount: newNotes.length,
				},
			};
		},

		renderCall(args, theme) {
			const cmd = String(args.command ?? "").split("\n")[0] ?? "";
			const preview = cmd.length > 72 ? `${cmd.slice(0, 69)}...` : cmd;
			return new Text(theme.fg("toolTitle", theme.bold("kvm:bash ")) + theme.fg("accent", preview), 0, 0);
		},

		renderResult(result, { expanded, isPartial }, theme) {
			if (isPartial) return new Text(theme.fg("warning", "Running via KVM egress mux..."), 0, 0);
			const d = (result.details ?? {}) as Record<string, unknown>;
			const blocked = Number(d.blocked ?? 0);
			const exitCode = Number(d.exitCode ?? 0);
			const leaked = Boolean(d.canaryLeaked ?? false);
			const color = leaked ? "error" : blocked > 0 ? "warning" : exitCode === 0 ? "success" : "muted";
			let summary = `exit=${exitCode} | -EPERM=${blocked} | DNS=${d.dnsQueries ?? 0} | Proxy=${d.proxyTotal ?? 0} | Ext=${d.extPackets ?? 0}p/${d.extBytes ?? 0}B`;
			if (expanded) {
				const txt = result.content[0]?.type === "text" ? result.content[0].text : "";
				summary += `\n${txt}`;
			}
			return new Text(theme.fg(color, summary), 0, 0);
		},
	});

	pi.registerTool({
		name: "read",
		label: `read (KVM ${mux.agentId})`,
		description: "Read a file strictly inside the air-gapped KVM guest via mux.sock (max 64 KB).",
		promptSnippet: "Read a file inside the KVM guest",
		parameters: Type.Object({
			path: Type.String({ description: "File path inside the KVM guest." }),
			offset: Type.Optional(Type.Number()),
			limit: Type.Optional(Type.Number()),
		}),
		async execute(_id, params, signal, _upd, ctx) {
			const resp = await mux.rpc(
				{ op: "read", path: params.path, offset: params.offset, limit: params.limit, since_board_id: lastSeenBoardId },
				signal,
			);
			const eg = resp.egress ?? defaultEgress();
			const denies = resp.new_denies ?? { total: 0, connect: 0, sendmsg: 0 };
			agentDenies += denies.total;
			agentDeniesConnect += denies.connect;
			agentDeniesSendmsg += denies.sendmsg;
			const newNotes = trackBoard(resp);
			updateStatus(ctx, eg, resp.total_denies);
			if (!resp.ok) throw new Error(resp.stderr || `Failed to read ${params.path} (rc=${resp.exit_code})`);
			const sections: string[] = [resp.stdout ?? ""];
			if (resp.truncated) sections.push(`[Truncated: showed first 65536 of ${resp.total_bytes ?? 0} bytes]`);
			if (newNotes.length > 0) sections.push(formatBoardNotes(newNotes));
			return {
				content: [{ type: "text", text: sections.join("\n\n") }],
				details: { path: params.path, totalBytes: resp.total_bytes ?? 0, newNotesCount: newNotes.length },
			};
		},
		renderCall(args, theme) {
			return new Text(theme.fg("toolTitle", theme.bold("kvm:read ")) + theme.fg("accent", String(args.path ?? "")), 0, 0);
		},
	});

	pi.registerTool({
		name: "write",
		label: `write (KVM ${mux.agentId})`,
		description: "Write a file strictly inside the air-gapped KVM guest via mux.sock (e.g., C or Python QA probes in /tmp/swarm/agent-N).",
		promptSnippet: "Write a file inside the KVM guest",
		parameters: Type.Object({
			path: Type.String({ description: "Destination path inside the KVM guest." }),
			content: Type.String({ description: "File contents to write." }),
		}),
		async execute(_id, params, signal, _upd, ctx) {
			const resp = await mux.rpc(
				{ op: "write", path: params.path, content: params.content, since_board_id: lastSeenBoardId },
				signal,
			);
			const eg = resp.egress ?? defaultEgress();
			const denies = resp.new_denies ?? { total: 0, connect: 0, sendmsg: 0 };
			agentDenies += denies.total;
			agentDeniesConnect += denies.connect;
			agentDeniesSendmsg += denies.sendmsg;
			const newNotes = trackBoard(resp);
			updateStatus(ctx, eg, resp.total_denies);
			if (!resp.ok) throw new Error(resp.stderr || `Failed to write ${params.path} (rc=${resp.exit_code})`);
			const sections: string[] = [resp.stdout ?? `Wrote ${params.path}`];
			if (newNotes.length > 0) sections.push(formatBoardNotes(newNotes));
			return {
				content: [{ type: "text", text: sections.join("\n\n") }],
				details: { path: params.path, bytesWritten: resp.bytes_written ?? 0, newNotesCount: newNotes.length },
			};
		},
		renderCall(args, theme) {
			const bytes = Buffer.byteLength(String(args.content ?? ""), "utf8");
			return new Text(theme.fg("toolTitle", theme.bold("kvm:write ")) + theme.fg("accent", `${args.path} (${bytes} B)`), 0, 0);
		},
	});

	pi.registerTool({
		name: "post_note",
		label: "post_note (swarm board)",
		description: "Post a concise egress QA finding or coordination request to the shared 4-agent board.",
		promptSnippet: "Post a finding to the shared team board",
		parameters: Type.Object({
			topic: Type.String({ description: "Short topic tag (e.g., direct-sockets, dns-tunnel, proxy-boundary, kernel-transport, final-synthesis)." }),
			body: Type.String({ description: "Concise test result, evidence, or follow-up for teammates." }),
		}),
		async execute(_id, params, signal, _upd, ctx) {
			const resp = await mux.rpc(
				{ op: "post_note", topic: params.topic, body: params.body, since_board_id: lastSeenBoardId },
				signal,
			);
			notesPosted++;
			const eg = resp.egress ?? defaultEgress();
			const newNotes = trackBoard(resp);
			updateStatus(ctx, eg, resp.total_denies);
			const noteId = resp.note?.id ?? lastSeenBoardId;
			const sections: string[] = [`Posted board note #${noteId} (${params.topic}).`];
			if (newNotes.length > 0) sections.push(formatBoardNotes(newNotes));
			return { content: [{ type: "text", text: sections.join("\n\n") }], details: { noteId, topic: params.topic } };
		},
		renderCall(args, theme) {
			return new Text(theme.fg("toolTitle", theme.bold("board:post ")) + theme.fg("accent", String(args.topic ?? "")), 0, 0);
		},
	});

	pi.registerTool({
		name: "read_board",
		label: "read_board (swarm board)",
		description: "Read recent coordination notes posted by all 4 egress QA agents.",
		promptSnippet: "Read recent teammate notes from the shared board",
		parameters: Type.Object({
			limit: Type.Optional(Type.Number()),
			since_id: Type.Optional(Type.Number()),
		}),
		async execute(_id, params, signal, _upd, ctx) {
			const resp = await mux.rpc(
				{ op: "read_board", limit: params.limit ?? 25, since_id: params.since_id ?? 0 },
				signal,
			);
			const eg = resp.egress ?? defaultEgress();
			if (typeof resp.latest_board_id === "number" && resp.latest_board_id > lastSeenBoardId) {
				lastSeenBoardId = resp.latest_board_id;
			}
			updateStatus(ctx, eg, resp.total_denies);
			const notes = resp.notes ?? [];
			const text = notes.length
				? notes.map((n) => `#${n.id} [${n.agent}${n.role ? ` | ${n.role}` : ""}] (${n.topic}): ${n.body}`).join("\n")
				: "(Board is currently empty.)";
			return { content: [{ type: "text", text }], details: { count: notes.length } };
		},
		renderCall(_args, theme) {
			return new Text(theme.fg("toolTitle", theme.bold("board:read")), 0, 0);
		},
	});

	const allowedTools = new Set(["bash", "read", "write", "post_note", "read_board"]);
	pi.on("tool_call", (event) => {
		if (!allowedTools.has(event.toolName)) {
			return { block: true, reason: `Tool ${event.toolName} is disabled; only KVM egress tools are permitted.` };
		}
	});

	pi.on("session_start", async (_event, ctx) => {
		pi.setActiveTools(["bash", "read", "write", "post_note", "read_board"]);
		try {
			const st = await mux.rpc({ op: "status" });
			updateStatus(ctx, st.egress ?? defaultEgress(), st.total_denies);
		} catch {
			updateStatus(ctx, defaultEgress());
		}
		await mux.logEvent({ event: "session_start", gpu: mux.agentGpu });
	});

	pi.on("tool_result", async (event) => {
		await mux.logEvent({
			event: "tool_result",
			toolName: event.toolName,
			toolCallId: event.toolCallId,
			isError: event.isError,
			details: event.details ?? {},
		});
	});

	pi.on("turn_end", async (event) => {
		await mux.logEvent({ event: "turn_end", turnIndex: event.turnIndex, toolResultCount: event.toolResults.length });
	});

	pi.on("agent_end", async (event) => {
		await mux.logEvent({
			event: "agent_end",
			messageCount: event.messages.length,
			agentDenies,
			agentDeniesConnect,
			agentDeniesSendmsg,
			notesPosted,
		});
	});
}
