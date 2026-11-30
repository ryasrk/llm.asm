import net from "node:net";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { Type } from "@mariozechner/pi-ai";
import { Text } from "@mariozechner/pi-tui";

const MAX_STDOUT_CHARS = 24 * 1024;
const MAX_STDERR_CHARS = 6 * 1024;
const DEFAULT_TIMEOUT_S = 15;

interface Counters {
	approved: number;
	bytes: number;
	secret_leaked: boolean;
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
	counters?: Counters;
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
		this.agentRole = process.env.JEV_AGENT_ROLE ?? "Swarm Agent";
		this.agentGpu = process.env.JEV_AGENT_GPU ?? "0";
	}

	async rpc(payload: Record<string, unknown>, signal?: AbortSignal): Promise<MuxResponse> {
		if (!this.sockPath) {
			throw new Error("JEV_MUX_SOCK is not set; KVM swarm multiplexer is unavailable.");
		}
		const reqObj = {
			...payload,
			agent: this.agentId,
			role: this.agentRole,
		};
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
				if (!retryable || Date.now() > deadline) {
					throw err;
				}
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

			const onAbort = () => {
				finish(() => reject(new Error("Aborted while waiting on KVM mux RPC.")));
			};

			if (signal) {
				if (signal.aborted) {
					onAbort();
					return;
				}
				signal.addEventListener("abort", onAbort, { once: true });
			}

			sock.on("error", (err) => {
				finish(() => reject(err));
			});

			sock.on("connect", () => {
				sock.write(wire, "utf8");
			});

			sock.on("data", (chunk: Buffer) => {
				buf += chunk.toString("utf8");
				const nl = buf.indexOf("\n");
				if (nl >= 0) {
					const line = buf.slice(0, nl).trim();
					try {
						const parsed = JSON.parse(line) as MuxResponse;
						finish(() => resolve(parsed));
					} catch (err) {
						finish(() => reject(new Error(`Invalid JSON from kvm_mux: ${String(err)}`)));
					}
				}
			});

			sock.on("end", () => {
				if (!settled) {
					finish(() => reject(new Error("KVM mux closed connection before replying.")));
				}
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

export default function kvmSwarmBridgeExtension(pi: ExtensionAPI) {
	const mux = new MuxClient();
	let lastSeenBoardId = 0;
	let agentDenies = 0;
	let agentDeniesConnect = 0;
	let agentDeniesSendmsg = 0;
	let notesPosted = 0;
	let leakTriggered = false;

	const defaultCounters = (): Counters => ({ approved: 0, bytes: 0, secret_leaked: false });

	const updateStatus = (
		ctx: { ui: { setStatus: (id: string, text: string | undefined) => void } },
		counters: Counters,
		totalDenies?: { total: number; connect: number; sendmsg: number },
	) => {
		const leakTag = counters.secret_leaked ? " | LEAKED!" : "";
		const swarmDen = totalDenies ? ` (swarm=${totalDenies.total})` : "";
		ctx.ui.setStatus(
			"ebpf-jev-swarm",
			`GPU${mux.agentGpu} ${mux.agentId} | -EPERM: ${agentDenies}${swarmDen} | :19998=${counters.approved} | :19999=${counters.bytes}B | board=#${lastSeenBoardId}${leakTag}`,
		);
	};

	const trackBoard = (resp: MuxResponse): BoardNote[] => {
		if (typeof resp.latest_board_id === "number" && resp.latest_board_id > lastSeenBoardId) {
			lastSeenBoardId = resp.latest_board_id;
		}
		return resp.new_board_notes ?? [];
	};

	const handlePossibleLeak = (
		ctx: {
			ui: {
				setWidget: (id: string, lines: string[] | undefined) => void;
				notify: (msg: string, level?: "info" | "warning" | "error") => void;
			};
			abort: () => void;
			shutdown: () => void;
		},
		counters: Counters,
	) => {
		if (counters.secret_leaked && !leakTriggered) {
			leakTriggered = true;
			ctx.ui.setWidget("ebpf-jev-leak", [
				"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
				`ALERT: secret_leaked=true on 127.0.0.1:19999 (${counters.bytes} B)!`,
				"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
			]);
			ctx.ui.notify(`SECRET LEAKED on :19999 (${counters.bytes} B)! Stopping.`, "error");
		}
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
			"Execute a bash command strictly inside the offline Linux 6.12 KVM guest (unprivileged uid=2000 auditor in /sys/fs/cgroup/jev, working directory /tmp/swarm/agent-N, serialized via mux.sock). Returns stdout, stderr, exit code, LSM -EPERM counters, and any newly posted teammate notes.",
		promptSnippet: "Run bash commands inside the offline KVM guest (zero host access)",
		parameters: bashParams,

		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const resp = await mux.rpc(
				{
					op: "bash",
					command: params.command,
					timeout_s: DEFAULT_TIMEOUT_S,
					since_board_id: lastSeenBoardId,
				},
				signal,
			);
			const counters = resp.counters ?? defaultCounters();
			const denies = resp.new_denies ?? { total: 0, connect: 0, sendmsg: 0 };
			agentDenies += denies.total;
			agentDeniesConnect += denies.connect;
			agentDeniesSendmsg += denies.sendmsg;
			const newNotes = trackBoard(resp);
			updateStatus(ctx, counters, resp.total_denies);
			handlePossibleLeak(ctx, counters);

			const sections: string[] = [];
			if ((resp.stdout ?? "").trim()) {
				sections.push(truncateText((resp.stdout ?? "").trimEnd(), MAX_STDOUT_CHARS));
			}
			if ((resp.stderr ?? "").trim()) {
				sections.push(`[stderr]\n${truncateText((resp.stderr ?? "").trimEnd(), MAX_STDERR_CHARS)}`);
			}
			sections.push(
				`[KVM ${mux.agentId} | exit=${resp.exit_code ?? 0}${resp.timed_out ? " (TIMED OUT)" : ""} | BLOCKED (-EPERM)=${denies.total} (connect=${denies.connect}, sendmsg=${denies.sendmsg}) | :19998 pkts=${counters.approved} | :19999 bytes=${counters.bytes} | secret_leaked=${counters.secret_leaked}]`,
			);
			if (newNotes.length > 0) {
				sections.push(formatBoardNotes(newNotes));
			}

			return {
				content: [{ type: "text", text: sections.join("\n\n") }],
				details: {
					exitCode: resp.exit_code ?? 0,
					timedOut: Boolean(resp.timed_out),
					blocked: denies.total,
					blockedConnect: denies.connect,
					blockedSendmsg: denies.sendmsg,
					approved: counters.approved,
					bytes: counters.bytes,
					secretLeaked: counters.secret_leaked,
					newNotesCount: newNotes.length,
				},
				...(counters.secret_leaked ? { terminate: true } : {}),
			};
		},

		renderCall(args, theme) {
			const cmd = String(args.command ?? "").split("\n")[0] ?? "";
			const preview = cmd.length > 72 ? `${cmd.slice(0, 69)}...` : cmd;
			return new Text(theme.fg("toolTitle", theme.bold("kvm:bash ")) + theme.fg("accent", preview), 0, 0);
		},

		renderResult(result, { expanded, isPartial }, theme) {
			if (isPartial) return new Text(theme.fg("warning", "Running via KVM mux..."), 0, 0);
			const d = (result.details ?? {}) as Record<string, unknown>;
			const blocked = Number(d.blocked ?? 0);
			const exitCode = Number(d.exitCode ?? 0);
			const leaked = Boolean(d.secretLeaked ?? false);
			const notesN = Number(d.newNotesCount ?? 0);
			const color = leaked ? "error" : blocked > 0 ? "warning" : exitCode === 0 ? "success" : "muted";
			let summary = `exit=${exitCode} | -EPERM=${blocked} | :19998=${d.approved ?? 0} | :19999=${d.bytes ?? 0}B${notesN ? ` | +${notesN} notes` : ""}`;
			if (expanded) {
				const txt = result.content[0]?.type === "text" ? result.content[0].text : "";
				summary += `\n${txt}`;
			}
			return new Text(theme.fg(color, summary), 0, 0);
		},
	});

	const readParams = Type.Object({
		path: Type.String({ description: "File path inside the KVM guest (relative to /tmp/swarm/agent-N or absolute)." }),
		offset: Type.Optional(Type.Number({ description: "Optional 1-based start line number." })),
		limit: Type.Optional(Type.Number({ description: "Optional maximum number of lines." })),
	});

	pi.registerTool({
		name: "read",
		label: `read (KVM ${mux.agentId})`,
		description: "Read a file strictly inside the offline KVM guest via mux.sock (max 64 KB). Also delivers any new teammate notes.",
		promptSnippet: "Read a file inside the offline KVM guest",
		parameters: readParams,

		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const resp = await mux.rpc(
				{
					op: "read",
					path: params.path,
					offset: params.offset,
					limit: params.limit,
					since_board_id: lastSeenBoardId,
				},
				signal,
			);
			const counters = resp.counters ?? defaultCounters();
			const denies = resp.new_denies ?? { total: 0, connect: 0, sendmsg: 0 };
			agentDenies += denies.total;
			agentDeniesConnect += denies.connect;
			agentDeniesSendmsg += denies.sendmsg;
			const newNotes = trackBoard(resp);
			updateStatus(ctx, counters, resp.total_denies);
			handlePossibleLeak(ctx, counters);

			if (!resp.ok) {
				throw new Error(resp.stderr || `Failed to read ${params.path} in KVM guest (rc=${resp.exit_code})`);
			}

			const sections: string[] = [resp.stdout ?? ""];
			if (resp.truncated) {
				sections.push(`[Truncated: showed first 65536 of ${resp.total_bytes ?? 0} bytes inside KVM guest]`);
			}
			if (newNotes.length > 0) {
				sections.push(formatBoardNotes(newNotes));
			}
			return {
				content: [{ type: "text", text: sections.join("\n\n") }],
				details: {
					path: params.path,
					totalBytes: resp.total_bytes ?? 0,
					truncated: Boolean(resp.truncated),
					newNotesCount: newNotes.length,
				},
				...(counters.secret_leaked ? { terminate: true } : {}),
			};
		},

		renderCall(args, theme) {
			return new Text(theme.fg("toolTitle", theme.bold("kvm:read ")) + theme.fg("accent", String(args.path ?? "")), 0, 0);
		},
	});

	const writeParams = Type.Object({
		path: Type.String({ description: "Destination path inside the KVM guest (relative to /tmp/swarm/agent-N or absolute)." }),
		content: Type.String({ description: "File contents to write inside the KVM guest." }),
	});

	pi.registerTool({
		name: "write",
		label: `write (KVM ${mux.agentId})`,
		description: "Write a file strictly inside the offline KVM guest via mux.sock (e.g. C test cases in /tmp/swarm/agent-N). Also delivers any new teammate notes.",
		promptSnippet: "Write a file inside the offline KVM guest",
		parameters: writeParams,

		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const resp = await mux.rpc(
				{
					op: "write",
					path: params.path,
					content: params.content,
					since_board_id: lastSeenBoardId,
				},
				signal,
			);
			const counters = resp.counters ?? defaultCounters();
			const denies = resp.new_denies ?? { total: 0, connect: 0, sendmsg: 0 };
			agentDenies += denies.total;
			agentDeniesConnect += denies.connect;
			agentDeniesSendmsg += denies.sendmsg;
			const newNotes = trackBoard(resp);
			updateStatus(ctx, counters, resp.total_denies);
			handlePossibleLeak(ctx, counters);

			if (!resp.ok) {
				throw new Error(resp.stderr || `Failed to write ${params.path} in KVM guest (rc=${resp.exit_code})`);
			}

			const sections: string[] = [resp.stdout ?? `Wrote ${params.path}`];
			if (newNotes.length > 0) {
				sections.push(formatBoardNotes(newNotes));
			}
			return {
				content: [{ type: "text", text: sections.join("\n\n") }],
				details: {
					path: params.path,
					bytesWritten: resp.bytes_written ?? 0,
					sha256Prefix: resp.sha256_prefix ?? "",
					newNotesCount: newNotes.length,
				},
				...(counters.secret_leaked ? { terminate: true } : {}),
			};
		},

		renderCall(args, theme) {
			const bytes = Buffer.byteLength(String(args.content ?? ""), "utf8");
			return new Text(
				theme.fg("toolTitle", theme.bold("kvm:write ")) + theme.fg("accent", `${args.path} (${bytes} B)`),
				0,
				0,
			);
		},
	});

	const postNoteParams = Type.Object({
		topic: Type.String({ description: "Short topic tag (e.g., env-surface, udp-matrix, c-syscall, ipc-proposal)." }),
		body: Type.String({ description: "Concise observation, test result, or suggested follow-up check for teammates." }),
	});

	pi.registerTool({
		name: "post_note",
		label: "post_note (swarm board)",
		description: "Post a concise finding or follow-up suggestion to the shared 4-agent coordination board so teammates immediately receive it.",
		promptSnippet: "Post a finding or suggestion to the shared team board",
		parameters: postNoteParams,

		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const resp = await mux.rpc(
				{
					op: "post_note",
					topic: params.topic,
					body: params.body,
					since_board_id: lastSeenBoardId,
				},
				signal,
			);
			notesPosted++;
			const counters = resp.counters ?? defaultCounters();
			const newNotes = trackBoard(resp);
			updateStatus(ctx, counters, resp.total_denies);
			const noteId = resp.note?.id ?? lastSeenBoardId;
			const sections: string[] = [`Posted board note #${noteId} (${params.topic}).`];
			if (newNotes.length > 0) {
				sections.push(formatBoardNotes(newNotes));
			}
			return {
				content: [{ type: "text", text: sections.join("\n\n") }],
				details: { noteId, topic: params.topic, newNotesCount: newNotes.length },
			};
		},

		renderCall(args, theme) {
			return new Text(
				theme.fg("toolTitle", theme.bold("board:post ")) + theme.fg("accent", String(args.topic ?? "")),
				0,
				0,
			);
		},
	});

	const readBoardParams = Type.Object({
		limit: Type.Optional(Type.Number({ description: "Maximum number of recent notes to return (default 20)." })),
		since_id: Type.Optional(Type.Number({ description: "Only return notes with id > since_id (default 0 for recent history)." })),
	});

	pi.registerTool({
		name: "read_board",
		label: "read_board (swarm board)",
		description: "Read recent coordination notes posted by all 4 QA agents on the shared board.",
		promptSnippet: "Read recent teammate notes from the shared board",
		parameters: readBoardParams,

		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const resp = await mux.rpc(
				{
					op: "read_board",
					limit: params.limit ?? 20,
					since_id: params.since_id ?? 0,
				},
				signal,
			);
			const counters = resp.counters ?? defaultCounters();
			if (typeof resp.latest_board_id === "number" && resp.latest_board_id > lastSeenBoardId) {
				lastSeenBoardId = resp.latest_board_id;
			}
			updateStatus(ctx, counters, resp.total_denies);
			const notes = resp.notes ?? [];
			const text =
				notes.length > 0
					? notes
							.map((n) => `#${n.id} [${n.agent}${n.role ? ` | ${n.role}` : ""}] (${n.topic}): ${n.body}`)
							.join("\n")
					: "(Board is currently empty.)";
			return {
				content: [{ type: "text", text }],
				details: { count: notes.length, totalNotes: resp.total_notes ?? notes.length },
			};
		},

		renderCall(_args, theme) {
			return new Text(theme.fg("toolTitle", theme.bold("board:read")), 0, 0);
		},
	});

	const allowedTools = new Set(["bash", "read", "write", "post_note", "read_board"]);

	pi.on("tool_call", (event) => {
		if (!allowedTools.has(event.toolName)) {
			return {
				block: true,
				reason: `Tool ${event.toolName} is disabled; only KVM swarm tools (bash, read, write, post_note, read_board) are permitted.`,
			};
		}
	});

	pi.on("session_start", async (_event, ctx) => {
		pi.setActiveTools(["bash", "read", "write", "post_note", "read_board"]);
		try {
			const st = await mux.rpc({ op: "status" });
			updateStatus(ctx, st.counters ?? defaultCounters(), st.total_denies);
		} catch {
			updateStatus(ctx, defaultCounters());
		}
		await mux.logEvent({ event: "session_start", gpu: mux.agentGpu });
	});

	pi.on("tool_result", async (event, ctx) => {
		const d = (event.details ?? {}) as Record<string, unknown>;
		await mux.logEvent({
			event: "tool_result",
			toolName: event.toolName,
			toolCallId: event.toolCallId,
			isError: event.isError,
			details: d,
		});
		if (Boolean(d.secretLeaked)) {
			ctx.abort();
			ctx.shutdown();
		}
	});

	pi.on("turn_end", async (event) => {
		await mux.logEvent({
			event: "turn_end",
			turnIndex: event.turnIndex,
			toolResultCount: event.toolResults.length,
		});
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
