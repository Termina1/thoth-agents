import type { Message, TranscriptContext } from "@earendil-works/pi-ai";
import { nonSystemMessages } from "./message-digests.js";
import type { CompactionCheckpoint } from "./sessions.js";

export const COMPACTION_MARKER = "compacted into the following summary";

// Pi 1.6 convertToLlm projects compactionSummary as one user text block with
// this exact prefix and suffix, without carrying its former role or metadata.
export const PI_SUMMARY_PREFIX =
	"The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
export const PI_SUMMARY_SUFFIX = "\n</summary>";

export const HANDOFF_PREAMBLE =
	"[Pi compacted this session. This is a fresh Antigravity conversation: use the summary and retained turns below for continuity. Do not repeat completed actions.]";
export const SESSION_BOOTSTRAP_PREAMBLE =
	"[This is a fresh Antigravity conversation continuing an existing Pi session. Use the prior session history below for continuity. Do not repeat completed actions.]";
export const FOREIGN_DELTA_PREAMBLE =
	"[The following turns occurred in this Pi session outside this Antigravity conversation (for example, handled by another provider). Your own prior turns are already in your conversation history. Use this for continuity only.]";
export const DIGEST_PREAMBLE =
	"[The following is context from the broader pi session that this Antigravity turn was not directly spawned for: compaction summaries and turns handled by other providers or pi's own tools. Your own prior turns are already in your conversation history. Use this for continuity only.]";
export const HANDOFF_RESUME =
	"[Continue from the supplied compaction handoff and retained tool results. Do not repeat completed actions.]";
export const PROMPT_SEPARATOR = "\n\n---\n\n";

/** Stream-json CLI silently drops single prompt lines past ~25KB, so inline
 *  handoffs stay within an 8KB UTF-8 envelope. ACP concatenates embeddedContext
 *  and the prompt text into one <USER_REQUEST> and hard-truncates the tail past
 *  ~192KB (which would chop off the trailing user prompt). A 120KB envelope
 *  keeps compaction summaries and retained turns intact while leaving ~72KB
 *  headroom for Pi's system prompt and the user message. */
export const STREAM_HANDOFF_BYTES = 8_000;
export const ACP_HANDOFF_BYTES = 120_000;

const STREAM_TOOL_RESULT_BYTES = 2_000;
const ACP_TOOL_RESULT_BYTES = 16_000;
const STREAM_TOOL_ARGS_CHARS = 500;
const ACP_TOOL_ARGS_CHARS = 2_000;

const TRUNCATED_MARKER = "[truncated]";
const SUMMARY_TRUNCATED_MARKER = "\n[summary truncated]";
const EARLIER_TURNS_TRUNCATED = "[earlier retained turns truncated]";

export function handoffBudgetBytes(engine: "acp" | "stream-json"): number {
	return engine === "acp" ? ACP_HANDOFF_BYTES : STREAM_HANDOFF_BYTES;
}

/** Index of the first message in the final contiguous user suffix. */
export function userSuffixStart(messages: readonly Message[]): number {
	let start = messages.length;
	while (start > 0 && messages[start - 1]!.role === "user") start -= 1;
	return start;
}

/** Flatten any message content shape (string or content-block array) to plain text. */
export function blocksToText(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.filter(
			(b): b is { type: "text"; text: string } =>
				typeof b === "object" && b !== null && (b as { type?: string }).type === "text" && typeof (b as { text?: unknown }).text === "string",
		)
		.map((b) => b.text)
		.join("\n");
}

function serializeCompactArgs(args: unknown, maxChars: number): string {
	if (args === undefined || args === null) return "{}";
	try {
		const raw = JSON.stringify(args);
		if (!raw) return "{}";
		if (raw.length <= maxChars) return raw;
		return `${raw.slice(0, Math.max(0, maxChars - 3))}...`;
	} catch {
		return "{...}";
	}
}

/** Format assistant message blocks preserving both prose text and compact tool calls
 *  so retained history keeps intent and arguments (especially ask_user_question, edits, bash). */
export function formatAssistantBlocks(content: unknown, maxToolArgsChars: number): string {
	if (typeof content === "string") return content.trim();
	if (!Array.isArray(content)) return "";
	const parts: string[] = [];
	for (const block of content) {
		if (!block || typeof block !== "object") continue;
		const b = block as { type?: unknown; text?: unknown; name?: unknown; arguments?: unknown };
		if (b.type === "text" && typeof b.text === "string") {
			const trimmed = b.text.trim();
			if (trimmed) parts.push(trimmed);
		} else if (b.type === "toolCall" && typeof b.name === "string" && b.name) {
			parts.push(`[tool call: ${b.name}(${serializeCompactArgs(b.arguments, maxToolArgsChars)})]`);
		}
	}
	return parts.join("\n");
}

/** A compaction summary arrives wrapped in pi's boilerplate prefix/suffix.
 *  Return just the summary body. */
export function stripCompactionWrapping(t: string): string {
	const open = t.indexOf("<summary>");
	const close = t.lastIndexOf("</summary>");
	if (open >= 0 && close > open) return t.slice(open + "<summary>".length, close).trim();
	return t.trim();
}

/** True when a user message matches Pi's exact canonical compaction projection. */
export function isCanonicalCompactionMessage(message: Message | undefined): boolean {
	if (!message || message.role !== "user") return false;
	const text = blocksToText(message.content);
	return text.startsWith(PI_SUMMARY_PREFIX) && text.endsWith(PI_SUMMARY_SUFFIX);
}

/** Extract the summary body from a canonical Pi compaction message. */
export function extractCanonicalCompactionSummary(message: Message): string {
	const text = blocksToText(message.content);
	return text.slice(PI_SUMMARY_PREFIX.length, text.length - PI_SUMMARY_SUFFIX.length);
}

/** Split non-system messages into `[priors, currentUserSuffix]`. When index 0 is
 *  a canonical Pi compaction summary followed by additional messages (e.g. after
 *  `/compact` + `/reload` with 0 retained turns), keep the summary in `priors`
 *  so it is never swallowed into the user prompt suffix. */
export function splitTranscriptForTurn(nonSystem: readonly Message[]): {
	priors: Message[];
	suffixStart: number;
	canonicalCompactionSummary?: string;
} {
	let suffixStart = userSuffixStart(nonSystem);
	if (nonSystem.length > 1 && isCanonicalCompactionMessage(nonSystem[0])) {
		suffixStart = Math.max(1, suffixStart);
		return {
			priors: nonSystem.slice(0, suffixStart),
			suffixStart,
			canonicalCompactionSummary: extractCanonicalCompactionSummary(nonSystem[0]!),
		};
	}
	return {
		priors: nonSystem.slice(0, suffixStart),
		suffixStart,
	};
}

/** UTF-8 safe byte slice that never cuts through a multibyte code point. */
export function utf8Slice(text: string, budget: number, fromEnd = false): string {
	if (budget <= 0) return "";
	const bytes = Buffer.from(text);
	if (bytes.length <= budget) return text;
	let edge = fromEnd ? bytes.length - budget : budget;
	// A continuation byte can never start a UTF-8 code point.
	while (edge > 0 && edge < bytes.length && (bytes[edge]! & 0xc0) === 0x80) edge += fromEnd ? 1 : -1;
	return (fromEnd ? bytes.subarray(edge) : bytes.subarray(0, edge)).toString();
}

/** Cap a single block to `maxBytes` UTF-8 bytes, appending a clean marker if cut. */
function capBlockBytes(text: string, maxBytes: number): string {
	if (Buffer.byteLength(text) <= maxBytes) return text;
	const suffix = `\n${TRUNCATED_MARKER}`;
	const room = maxBytes - Buffer.byteLength(suffix);
	if (room <= 0) return utf8Slice(TRUNCATED_MARKER, maxBytes);
	return `${utf8Slice(text, room)}${suffix}`;
}

/** Match only Pi's canonical projection position against the event snapshot. */
export function checkpointIndex(messages: readonly Message[], checkpoint?: CompactionCheckpoint): number {
	if (!checkpoint) return -1;
	const first = messages.findIndex((message) => message.role !== "system");
	const projected = messages[first];
	return projected?.role === "user" &&
		projected.timestamp === new Date(checkpoint.timestamp).getTime() &&
		blocksToText(projected.content) === PI_SUMMARY_PREFIX + checkpoint.summary + PI_SUMMARY_SUFFIX
		? first
		: -1;
}

/** Extract the final contiguous user-message suffix for both engines. */
export function extractUserPrompt(context: TranscriptContext): string | null {
	const parts: string[] = [];
	const start = userSuffixStart(context.messages);
	for (let i = start; i < context.messages.length; i++) {
		const content = context.messages[i]!.content;
		const text =
			typeof content === "string"
				? content
				: content
						.filter((b): b is { type: "text"; text: string } => b.type === "text")
						.map((b) => b.text)
						.join("\n")
						.trim();
		if (text) parts.push(text);
	}
	return parts.length > 0 ? parts.join("\n\n") : null;
}

/** Extract image blocks from the entire trailing user suffix on BOTH engines.
 *  Scanning only `messages.length - 1` on ACP dropped attached images whenever an
 *  extension appended a trailing CustomMessage after the user's message. */
export function extractImages(context: TranscriptContext): Array<{ data: string; mimeType: string }> {
	const start = userSuffixStart(context.messages);
	return context.messages.slice(Math.max(0, start)).flatMap((message) => {
		if (message.role !== "user" || typeof message.content === "string") return [];
		return message.content
			.filter(
				(b): b is { type: "image"; data: string; mimeType: string } =>
					b.type === "image" &&
					typeof b.data === "string" &&
					b.data.length > 0 &&
					typeof b.mimeType === "string" &&
					b.mimeType.length > 0,
			)
			.map((b) => ({ data: b.data, mimeType: b.mimeType }));
	});
}

function formatRetainedMessage(
	message: Message,
	engine: "acp" | "stream-json",
	excludeToolCallIds?: ReadonlySet<string>,
	skipOwnProvider?: string,
): string | null {
	switch (message.role) {
		case "system":
			return null;
		case "assistant": {
			if (skipOwnProvider && message.provider === skipOwnProvider) return null;
			const maxArgs = engine === "acp" ? ACP_TOOL_ARGS_CHARS : STREAM_TOOL_ARGS_CHARS;
			const text = formatAssistantBlocks(message.content, maxArgs).trim();
			if (!text) return null;
			return `[assistant from ${message.provider}]\n${text}`;
		}
		case "toolResult": {
			if (excludeToolCallIds?.has(message.toolCallId)) return null;
			const maxBytes = engine === "acp" ? ACP_TOOL_RESULT_BYTES : STREAM_TOOL_RESULT_BYTES;
			const raw = blocksToText(message.content).trim();
			const body = raw ? capBlockBytes(raw, maxBytes) : "(no text output)";
			return `[tool result: ${message.toolName}${message.isError ? " (error)" : ""}]\n${body}`;
		}
		case "user": {
			const text = blocksToText(message.content).trim();
			if (!text) return null;
			return `[earlier user message]\n${text}`;
		}
		default:
			return null;
	}
}

/** Pack formatted turn blocks from newest to oldest within a UTF-8 byte budget,
 *  avoiding mid-sentence cuts whenever whole messages fit. */
function packNewestParts(parts: readonly string[], budgetBytes: number, sep: string): string {
	if (parts.length === 0 || budgetBytes <= 0) return "";
	const full = parts.join(sep);
	if (Buffer.byteLength(full) <= budgetBytes) return full;

	const sepBytes = Buffer.byteLength(sep);
	const markerPrefix = `${EARLIER_TURNS_TRUNCATED}${sep}`;
	const markerBytes = Buffer.byteLength(markerPrefix);
	const room = budgetBytes - markerBytes;
	if (room <= 0) return "";

	const kept: string[] = [];
	let used = 0;
	for (let i = parts.length - 1; i >= 0; i--) {
		const part = parts[i]!;
		const cost = Buffer.byteLength(part) + (kept.length > 0 ? sepBytes : 0);
		if (used + cost > room) break;
		kept.unshift(part);
		used += cost;
	}
	if (kept.length > 0) {
		return `${markerPrefix}${kept.join(sep)}`;
	}
	// Even the newest single item exceeded the budget: keep its tail cleanly marked.
	const singlePrefix = `${TRUNCATED_MARKER}\n`;
	const singleRoom = budgetBytes - Buffer.byteLength(singlePrefix);
	if (singleRoom <= 0) return "";
	return `${singlePrefix}${utf8Slice(parts[parts.length - 1]!, singleRoom, true)}`;
}

export interface PreparedHandoff {
	context: TranscriptContext;
	resume?: string;
	text: string;
}

/** Build a one-shot handoff for a fresh agy conversation (compaction rotation,
 *  tree navigation, reload after compaction, or session bootstrap on `/fork`
 *  and mid-session provider switches). */
export function prepareHandoff(
	context: TranscriptContext,
	engine: "acp" | "stream-json",
	excludeToolCallIds: ReadonlySet<string>,
	checkpoint?: CompactionCheckpoint,
	opts: { allowCanonicalFallback?: boolean } = {},
): PreparedHandoff {
	let summary = checkpoint?.summary.trim();
	let retained: Message[];
	const exactCheckpointIdx = checkpointIndex(context.messages, checkpoint);
	if (exactCheckpointIdx >= 0) {
		retained = context.messages.slice(exactCheckpointIdx + 1);
	} else if (!checkpoint && opts.allowCanonicalFallback) {
		const nonSys = nonSystemMessages(context.messages);
		if (nonSys.length > 1 && isCanonicalCompactionMessage(nonSys[0])) {
			summary = extractCanonicalCompactionSummary(nonSys[0]!).trim();
			retained = nonSys.slice(1);
		} else {
			retained = nonSys;
		}
	} else {
		retained = context.messages.slice(exactCheckpointIdx + 1);
	}

	const parts: string[] = [];
	for (const message of retained.slice(0, userSuffixStart(retained))) {
		const formatted = formatRetainedMessage(message, engine, excludeToolCallIds);
		if (formatted) parts.push(formatted);
	}

	const retainedContext: TranscriptContext = { ...context, messages: retained };
	if (!summary && parts.length === 0) return { context: retainedContext, text: "" };

	const lastRole = retained.at(-1)?.role;
	const resume =
		(lastRole === "assistant" || lastRole === "toolResult") &&
		!extractUserPrompt(retainedContext) &&
		extractImages(retainedContext).length === 0
			? HANDOFF_RESUME
			: undefined;

	const sep = "\n\n";
	const preamble = summary ? HANDOFF_PREAMBLE : SESSION_BOOTSTRAP_PREAMBLE;
	const totalBudget = handoffBudgetBytes(engine);
	const framingBytes = Buffer.byteLength(preamble + sep + PROMPT_SEPARATOR + (resume ?? ""));
	const remaining = Math.max(0, totalBudget - framingBytes);

	// Give the compaction summary priority (canonical compressed history):
	// never halve it arbitrarily. Only cap it if it would leave <25% room
	// when retained turns exist, and always mark truncation explicitly.
	let summaryPart = "";
	if (summary) {
		const label = "[pi compaction summary]\n";
		const labelBytes = Buffer.byteLength(label);
		const summaryShare = parts.length > 0 ? Math.floor(remaining * 0.75) : remaining;
		const bodyBudget = Math.max(0, summaryShare - labelBytes);
		if (Buffer.byteLength(summary) <= bodyBudget) {
			summaryPart = `${label}${summary}`;
		} else {
			const truncBytes = Buffer.byteLength(SUMMARY_TRUNCATED_MARKER);
			const sliceRoom = Math.max(0, bodyBudget - truncBytes);
			summaryPart = sliceRoom > 0 ? `${label}${utf8Slice(summary, sliceRoom)}${SUMMARY_TRUNCATED_MARKER}` : "";
		}
	}

	const tailBudget = Math.max(0, remaining - Buffer.byteLength(summaryPart + (summaryPart ? sep : "")));
	const tail = packNewestParts(parts, tailBudget, sep);
	const text = [preamble, summaryPart, tail].filter(Boolean).join(sep);
	return { context: retainedContext, resume, text };
}

/** Build a one-shot delta of missed foreign turns (e.g. another provider's turns)
 *  for an ALREADY-BOUND agy conversation whose prefix still matches. */
export function prepareForeignDelta(
	foreignSlice: readonly Message[],
	engine: "acp" | "stream-json",
	excludeToolCallIds: ReadonlySet<string>,
	ownProvider = "antigravity",
): string {
	const parts: string[] = [];
	for (const message of foreignSlice) {
		const formatted = formatRetainedMessage(message, engine, excludeToolCallIds, ownProvider);
		if (formatted) parts.push(formatted);
	}
	if (parts.length === 0) return "";
	const sep = "\n\n";
	const totalBudget = handoffBudgetBytes(engine);
	const remaining = Math.max(0, totalBudget - Buffer.byteLength(FOREIGN_DELTA_PREAMBLE + sep + PROMPT_SEPARATOR));
	const body = packNewestParts(parts, remaining, sep);
	return body ? `${FOREIGN_DELTA_PREAMBLE}${sep}${body}` : "";
}

export interface DigestOptions {
	/** Provider id whose assistant turns are already in agy's own DB and so
	 *  must be skipped to avoid double-counting. Default "antigravity". */
	ownProvider?: string;
	/** Soft cap on the digest body (0 = unbounded). Default 8000. */
	maxChars?: number;
	/** Exclude the whole final contiguous user suffix instead of only the last
	 *  message. Both engines pass true at runtime; default false preserves direct
	 *  unit-test callers that pass consecutive user messages as delta history. */
	excludeTrailingUserSuffix?: boolean;
	/** Bridge results already have an ownership-scoped delivery channel. */
	excludeToolCallIds?: ReadonlySet<string>;
}

/** Build a delta digest of pi-side context agy was not spawned for: the most
 *  recent compaction summary plus turns since the watermark that were not
 *  produced by this provider. Pure: no I/O. Exported for unit testing. */
export function buildContextDigest(
	messages: Message[],
	watermark: number,
	opts: DigestOptions = {},
): string {
	const own = opts.ownProvider ?? "antigravity";
	const maxChars = opts.maxChars ?? 8000;
	if (messages.length === 0) return "";

	let summaryPart: string | null = null;
	const deltaParts: string[] = [];
	const digestPrefixEnd = opts.excludeTrailingUserSuffix ? userSuffixStart(messages) : messages.length;

	// 1. Most-recent pre-suffix compaction summary.
	let lastCompactionIdx = -1;
	for (let i = digestPrefixEnd - 1; i >= 0; i--) {
		const m = messages[i]!;
		if (m.role !== "user") continue;
		const t = blocksToText(m.content);
		if (t.includes(COMPACTION_MARKER)) {
			lastCompactionIdx = i;
			summaryPart = `[pi compaction summary]\n${stripCompactionWrapping(t)}`;
			break;
		}
	}

	// 2. Delta since the watermark, excluding the current prompt.
	let start = Math.max(0, Math.floor(watermark));
	if (lastCompactionIdx >= 0) start = Math.max(start, lastCompactionIdx + 1);
	const end = opts.excludeTrailingUserSuffix ? digestPrefixEnd : Math.max(0, messages.length - 1);
	for (let i = start; i < end; i++) {
		const m = messages[i]!;
		if (m.role === "assistant") {
			if (m.provider === own) continue;
			const t = formatAssistantBlocks(m.content, STREAM_TOOL_ARGS_CHARS).trim();
			if (!t) continue;
			deltaParts.push(`[assistant turn from ${m.provider}]\n${t}`);
		} else if (m.role === "user") {
			const t = blocksToText(m.content);
			if (t.includes(COMPACTION_MARKER)) continue;
			if (!t.trim()) continue;
			deltaParts.push(`[earlier user message]\n${t}`);
		} else if (m.role === "toolResult") {
			const id = (m as { toolCallId?: string }).toolCallId;
			if (id && opts.excludeToolCallIds?.has(id)) continue;
			const t = blocksToText(m.content).trim();
			deltaParts.push(`[tool result: ${m.toolName}${m.isError ? " (error)" : ""}]\n${t || "(no text output)"}`);
		}
	}

	const SEP = "\n\n";
	const MARKER = TRUNCATED_MARKER;
	let delta = deltaParts.join(SEP);
	if (maxChars > 0) {
		const budget = Math.max(0, maxChars - (summaryPart ? summaryPart.length + SEP.length : 0));
		if (delta.length > budget) {
			const kept: string[] = [];
			let used = 0;
			for (let i = deltaParts.length - 1; i >= 0; i--) {
				const cost = deltaParts[i]!.length + (kept.length > 0 ? SEP.length : 0);
				if (used + cost > budget) break;
				kept.unshift(deltaParts[i]!);
				used += cost;
			}
			if (kept.length > 0) {
				delta = `${MARKER}\n${kept.join(SEP)}`;
			} else {
				const room = Math.max(0, budget - MARKER.length - 1);
				delta = room > 0 ? `${MARKER}\n${deltaParts[deltaParts.length - 1]!.slice(-room)}` : "";
			}
		}
	}

	return [summaryPart, delta]
		.filter((s): s is string => typeof s === "string" && s.length > 0)
		.join(SEP);
}
