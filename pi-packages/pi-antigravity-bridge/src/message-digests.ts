import { createHash } from "node:crypto";
import type { Message } from "@earendil-works/pi-ai";

function writeString(hash: ReturnType<typeof createHash>, value: string): void {
	hash.update(`s${value.length}:`);
	hash.update(value, "utf16le");
}

function writeJson(hash: ReturnType<typeof createHash>, value: unknown, parents = new Set<object>()): void {
	if (value === null || value === undefined) {
		hash.update("null;");
		return;
	}
	if (typeof value === "string") {
		writeString(hash, value);
		return;
	}
	if (typeof value === "boolean") {
		hash.update(value ? "b1" : "b0");
		return;
	}
	if (typeof value === "number") {
		const normalized = Number.isFinite(value) ? (Object.is(value, -0) ? "0" : String(value)) : "nan";
		hash.update(`d${normalized.length}:${normalized}`);
		return;
	}
	if (typeof value !== "object") {
		writeString(hash, String(value));
		return;
	}
	if (parents.has(value)) {
		hash.update("cycle;");
		return;
	}
	parents.add(value);
	if (Array.isArray(value)) {
		hash.update("a[");
		for (let i = 0; i < value.length; i++) writeJson(hash, value[i], parents);
		hash.update("]a");
	} else {
		hash.update("o{");
		const record = value as Record<string, unknown>;
		for (const key of Object.keys(record).sort()) {
			writeString(hash, key);
			writeJson(hash, record[key], parents);
		}
		hash.update("}o");
	}
	parents.delete(value);
}

type ContentBlock = {
	type?: unknown;
	text?: unknown;
	data?: unknown;
	mimeType?: unknown;
	id?: unknown;
	name?: unknown;
	arguments?: unknown;
};

function asBlocks(content: unknown): ContentBlock[] {
	return Array.isArray(content) ? (content as ContentBlock[]) : [];
}

function writeUser(hash: ReturnType<typeof createHash>, content: unknown): void {
	if (typeof content === "string") {
		hash.update("user:str:");
		writeString(hash, content);
		return;
	}
	hash.update("user:blocks[");
	for (const block of asBlocks(content)) {
		if (block.type === "text" && typeof block.text === "string" && block.text) {
			hash.update("t:");
			writeString(hash, block.text);
		} else if (
			block.type === "image" &&
			typeof block.data === "string" &&
			block.data &&
			typeof block.mimeType === "string" &&
			block.mimeType
		) {
			hash.update("i:");
			writeString(hash, block.mimeType);
			writeString(hash, block.data);
		}
	}
	hash.update("]user");
}

function writeAssistant(hash: ReturnType<typeof createHash>, content: unknown): void {
	hash.update("assistant:blocks[");
	for (const block of asBlocks(content)) {
		if (block.type === "text" && typeof block.text === "string" && block.text) {
			hash.update("t:");
			writeString(hash, block.text);
		} else if (block.type === "toolCall") {
			hash.update("tc:");
			writeString(hash, typeof block.id === "string" ? block.id : "");
			writeString(hash, typeof block.name === "string" ? block.name : "");
			writeJson(hash, block.arguments ?? {});
		}
	}
	hash.update("]assistant");
}

function writeToolResult(
	hash: ReturnType<typeof createHash>,
	message: Extract<Message, { role: "toolResult" }>,
): void {
	hash.update("toolResult:");
	writeString(hash, typeof message.toolCallId === "string" ? message.toolCallId : "");
	writeString(hash, typeof message.toolName === "string" ? message.toolName : "");
	hash.update(message.isError ? "b1" : "b0");
	if (typeof message.content === "string") {
		hash.update("str:");
		writeString(hash, message.content);
		return;
	}
	hash.update("blocks[");
	for (const block of asBlocks(message.content)) {
		if (block.type === "text" && typeof block.text === "string" && block.text) {
			hash.update("t:");
			writeString(hash, block.text);
		} else if (
			block.type === "image" &&
			typeof block.data === "string" &&
			block.data &&
			typeof block.mimeType === "string" &&
			block.mimeType
		) {
			hash.update("i:");
			writeString(hash, block.mimeType);
			writeString(hash, block.data);
		}
	}
	hash.update("]toolResult");
}

/** Return conversation messages without Pi's leading/interleaved system entries. */
export function nonSystemMessages(messages: readonly Message[]): Message[] {
	return messages.filter((m) => m.role !== "system");
}

/** Deterministic content hash of one non-system Pi message (ignores timestamps, usage, thinking). */
export function digestMessage(message: Message): string {
	const hash = createHash("sha256");
	switch (message.role) {
		case "user":
			writeUser(hash, message.content);
			break;
		case "assistant":
			writeAssistant(hash, message.content);
			break;
		case "toolResult":
			writeToolResult(hash, message);
			break;
		default:
			hash.update(`other:${String((message as { role?: unknown }).role ?? "")}`);
			break;
	}
	return hash.digest("hex");
}

/** Deterministic content hashes for every non-system message in `messages`. */
export function digestMessages(messages: readonly Message[]): string[] {
	return nonSystemMessages(messages).map(digestMessage);
}

export type HistorySyncStatus =
	| { kind: "synced" }
	| { kind: "foreign-delta"; fromIndex: number }
	| { kind: "diverged"; commonPrefix: number };

/**
 * Compare current non-system Pi messages against the digests persisted for a
 * bound agy conversation.
 *
 * - `synced`: the bound conversation already contains the full prefix (including
 *   own-provider replies/tool results emitted since the last persisted turn, or
 *   an exact retry of the last sent turn). Zero context injection needed; prompt
 *   cache hits stay intact.
 * - `foreign-delta`: the persisted prefix matches, followed by new messages that
 *   agy never saw (e.g. another provider's turns or a previously failed turn).
 *   Inject only `priors.slice(fromIndex)` once, then advance digests.
 * - `diverged`: history shrank or an earlier message changed (compaction, `/tree`,
 *   rewind, or edit). Rotate to a fresh agy conversation with a clean handoff.
 */
export function compareSessionHistory(
	allNonSystem: readonly Message[],
	suffixStart: number,
	recordedDigests: readonly string[],
	recordedPriorCount?: number,
	ownProvider = "antigravity",
): HistorySyncStatus {
	const priors = allNonSystem.slice(0, suffixStart);
	const priorCount =
		recordedPriorCount !== undefined
			? Math.max(0, Math.min(recordedPriorCount, recordedDigests.length))
			: recordedDigests.length;

	// 1. Verify that the prior prefix that existed at the last persisted turn
	//    still matches verbatim. Any shrink or mutation here means compaction,
	//    /tree rewind, or branch switch -> diverged.
	let commonPrefix = 0;
	const maxPriorCheck = Math.min(priors.length, priorCount);
	while (commonPrefix < maxPriorCheck && digestMessage(priors[commonPrefix]!) === recordedDigests[commonPrefix]) {
		commonPrefix++;
	}
	if (commonPrefix < priorCount) {
		return { kind: "diverged", commonPrefix };
	}

	// 2. Same prior prefix length (and every prior matched): either an edited
	//    retry on the same prefix or a synthetic single-turn follow-up. Keep the
	//    bound conversation without rotating.
	if (priors.length === priorCount) {
		return { kind: "synced" };
	}

	// 3. `priors` grew past `priorCount`: the previous turn's messages are now
	//    part of `priors`. Verify the full `recordedDigests` (including the
	//    previous turn's user prompt) is a prefix of `priors` so a branch switch
	//    replacing the previous turn + reply is detected as diverged.
	const maxFullCheck = Math.min(priors.length, recordedDigests.length);
	while (commonPrefix < maxFullCheck && digestMessage(priors[commonPrefix]!) === recordedDigests[commonPrefix]) {
		commonPrefix++;
	}

	if (commonPrefix < recordedDigests.length) {
		// Exact retry of the last committed/dispatched turn: `recordedDigests`
		// includes the trailing user suffix that Pi is resending verbatim.
		if (
			commonPrefix === priors.length &&
			recordedDigests.length <= allNonSystem.length
		) {
			let retryMatch = commonPrefix;
			while (
				retryMatch < recordedDigests.length &&
				digestMessage(allNonSystem[retryMatch]!) === recordedDigests[retryMatch]
			) {
				retryMatch++;
			}
			if (retryMatch === recordedDigests.length) {
				return { kind: "synced" };
			}
		}
		return { kind: "diverged", commonPrefix };
	}

	// 2. Prefix matches! Check messages appended to `priors` after `recordedDigests`.
	const ownToolCallIds = new Set<string>();
	let lastAssistantProvider: string | undefined;
	for (let i = 0; i < recordedDigests.length; i++) {
		const msg = priors[i]!;
		if (msg.role === "assistant") {
			lastAssistantProvider = msg.provider;
			if (msg.provider === ownProvider && Array.isArray(msg.content)) {
				for (const block of msg.content) {
					if (block.type === "toolCall") ownToolCallIds.add(block.id);
				}
			}
		}
	}

	for (let i = recordedDigests.length; i < priors.length; i++) {
		const msg = priors[i]!;
		switch (msg.role) {
			case "assistant":
				lastAssistantProvider = msg.provider;
				if (msg.provider !== ownProvider) {
					return { kind: "foreign-delta", fromIndex: i };
				}
				if (Array.isArray(msg.content)) {
					for (const block of msg.content) {
						if (block.type === "toolCall") ownToolCallIds.add(block.id);
					}
				}
				break;
			case "toolResult": {
				const isOwn = ownToolCallIds.has(msg.toolCallId) || lastAssistantProvider === ownProvider;
				if (!isOwn) return { kind: "foreign-delta", fromIndex: i };
				break;
			}
			case "user":
				return { kind: "foreign-delta", fromIndex: i };
			default:
				break;
		}
	}

	return { kind: "synced" };
}
