import assert from "node:assert/strict";
import { test } from "vitest";
import type { Message, Usage } from "@earendil-works/pi-ai";
import { compareSessionHistory, digestMessage, digestMessages, nonSystemMessages } from "../src/message-digests.js";
import {
	fanoutSessionRewrite,
	forgetPromptSession,
	forgetSessionCwd,
	forgetSessionMode,
	recordPromptCapture,
	registerRewriteHook,
	rememberSessionCwd,
	rememberSessionMode,
	rememberSummarySession,
	resolvePromptCapture,
	sessionCwdFor,
	sessionModeFor,
	summarySessionFor,
} from "../src/session-cwd.js";

function zeroUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

const user = (text: string, timestamp = 1): Message => ({ role: "user", content: text, timestamp });
const asst = (
	provider: string,
	content: Extract<Message, { role: "assistant" }>["content"],
	timestamp = 2,
): Message => ({
	role: "assistant",
	content,
	api: "agy-bridge",
	provider,
	model: "gemini-flash",
	usage: zeroUsage(),
	stopReason: "stop",
	timestamp,
});
const toolResult = (
	toolCallId: string,
	toolName: string,
	text: string,
	isError = false,
): Message => ({
	role: "toolResult",
	toolCallId,
	toolName,
	content: [{ type: "text", text }],
	isError,
	timestamp: 3,
});

test("digestMessage is deterministic and ignores timestamps, thinking, and key order", () => {
	const u1 = user("hello", 100);
	const u2 = user("hello", 999);
	assert.equal(digestMessage(u1), digestMessage(u2));
	assert.notEqual(digestMessage(u1), digestMessage(user("world", 100)));

	const a1 = asst("antigravity", [
		{ type: "thinking", thinking: "thought A" },
		{ type: "text", text: "reply" },
		{ type: "toolCall", id: "c1", name: "edit", arguments: { b: 2, a: 1 } },
	], 10);
	const a2 = asst("antigravity", [
		{ type: "thinking", thinking: "thought B" },
		{ type: "text", text: "reply" },
		{ type: "toolCall", id: "c1", name: "edit", arguments: { a: 1, b: 2 } },
	], 20);
	const a3 = asst("antigravity", [
		{ type: "text", text: "reply" },
		{ type: "toolCall", id: "c1", name: "edit", arguments: { a: 1, b: 3 } },
	], 20);
	assert.equal(digestMessage(a1), digestMessage(a2));
	assert.notEqual(digestMessage(a1), digestMessage(a3));

	const r1 = toolResult("c1", "bash", "ok", false);
	const r2 = toolResult("c1", "bash", "ok", true);
	assert.notEqual(digestMessage(r1), digestMessage(r2));
});

test("nonSystemMessages strips system entries before digesting", () => {
	const msgs: Message[] = [
		{ role: "system", content: "sys", timestamp: 0 },
		user("one"),
		asst("antigravity", [{ type: "text", text: "two" }]),
	];
	assert.equal(nonSystemMessages(msgs).length, 2);
	assert.equal(digestMessages(msgs).length, 2);
});

test("compareSessionHistory returns synced for consecutive own-provider turns and tool loops", () => {
	const turn1 = [user("first")];
	const digests1 = digestMessages(turn1);

	const turn2 = [
		user("first"),
		asst("antigravity", [{ type: "toolCall", id: "tc-1", name: "read", arguments: { path: "a.ts" } }]),
		toolResult("tc-1", "read", "body"),
		asst("antigravity", [{ type: "text", text: "done" }]),
		user("second"),
	];
	assert.deepEqual(compareSessionHistory(turn2, 4, digests1, 0, "antigravity"), { kind: "synced" });

	const digests2 = digestMessages(turn2);
	const turn3 = [
		...turn2,
		asst("antigravity", [{ type: "text", text: "second done" }]),
		user("third"),
	];
	assert.deepEqual(compareSessionHistory(turn3, 6, digests2, 4, "antigravity"), { kind: "synced" });
});

test("compareSessionHistory returns foreign-delta pointing strictly at missed non-own turns", () => {
	const turn1 = [user("first")];
	const digests1 = digestMessages(turn1);

	const turn2 = [
		user("first"),
		asst("antigravity", [{ type: "text", text: "agy reply" }]),
		user("claude task"),
		asst("anthropic", [{ type: "toolCall", id: "cl-1", name: "bash", arguments: { command: "ls" } }]),
		toolResult("cl-1", "bash", "a.ts"),
		asst("anthropic", [{ type: "text", text: "claude reply" }]),
		user("back to agy"),
	];
	assert.deepEqual(compareSessionHistory(turn2, 6, digests1, 0, "antigravity"), {
		kind: "foreign-delta",
		fromIndex: 2,
	});
});

test("compareSessionHistory detects divergence on rewind, prefix edit, and branch switch", () => {
	const turn2 = [
		user("first"),
		asst("antigravity", [{ type: "text", text: "r1" }]),
		user("second"),
	];
	const digests2 = digestMessages(turn2);

	// Rewind below priorCount (2)
	assert.deepEqual(compareSessionHistory([user("first"), user("new")], 1, digests2, 2, "antigravity"), {
		kind: "diverged",
		commonPrefix: 1,
	});

	// Earlier prefix replaced (e.g. compaction)
	assert.deepEqual(
		compareSessionHistory(
			[user("compacted summary"), asst("antigravity", [{ type: "text", text: "r1" }]), user("next")],
			2,
			digests2,
			2,
			"antigravity",
		),
		{ kind: "diverged", commonPrefix: 0 },
	);

	// Branch switch replacing turn 2 + adding reply
	const switched = [
		user("first"),
		asst("antigravity", [{ type: "text", text: "r1" }]),
		user("different branch turn 2"),
		asst("antigravity", [{ type: "text", text: "branch reply" }]),
		user("turn 3"),
	];
	assert.deepEqual(compareSessionHistory(switched, 4, digests2, 2, "antigravity"), {
		kind: "diverged",
		commonPrefix: 2,
	});

	// Same prior prefix (length === priorCount): edited retry / synthetic follow-up stays synced
	assert.deepEqual(
		compareSessionHistory(
			[user("first"), asst("antigravity", [{ type: "text", text: "r1" }]), user("edited second")],
			2,
			digests2,
			2,
			"antigravity",
		),
		{ kind: "synced" },
	);
});

test("process-wide session-cwd registries isolate concurrent sessions and fan out rewrites", () => {
	const sidA = `test-sid-a-${Date.now()}`;
	const sidB = `test-sid-b-${Date.now()}`;
	try {
		rememberSessionCwd(sidA, "/tmp/project-a");
		rememberSessionCwd(sidB, "/tmp/project-b");
		assert.equal(sessionCwdFor(sidA), "/tmp/project-a");
		assert.equal(sessionCwdFor(sidB), "/tmp/project-b");

		rememberSessionMode(sidA, "tui");
		rememberSessionMode(sidB, "rpc");
		assert.equal(sessionModeFor(sidA), "tui");
		assert.equal(sessionModeFor(sidB), "rpc");

		const ac = new AbortController();
		rememberSummarySession(ac.signal, sidA);
		assert.equal(summarySessionFor(ac.signal), sidA);

		const optsA = { cwd: "/tmp/project-a" } as never;
		const optsB = { cwd: "/tmp/project-b" } as never;
		recordPromptCapture("prompt-alpha", optsA, sidA);
		recordPromptCapture("prompt-beta", optsB, sidB);
		assert.equal(resolvePromptCapture("prompt-alpha", sidB), optsA, "exact assembled prompt wins over fallback sid");
		assert.equal(resolvePromptCapture("unknown-prompt", sidB), optsB, "sessionId fallback resolves per session");

		const received: string[] = [];
		const off1 = registerRewriteHook((e) => received.push(`h1:${e.sessionId}:${e.reason}`));
		const off2 = registerRewriteHook((e) => received.push(`h2:${e.sessionId}:${e.reason}`));
		try {
			fanoutSessionRewrite({ sessionId: sidA, cwd: "/tmp/project-a", reason: "tree" });
			assert.deepEqual(received, [`h1:${sidA}:tree`, `h2:${sidA}:tree`]);
			off1();
			fanoutSessionRewrite({ sessionId: sidB, cwd: "/tmp/project-b", reason: "compaction" });
			assert.deepEqual(received, [`h1:${sidA}:tree`, `h2:${sidA}:tree`, `h2:${sidB}:compaction`]);
		} finally {
			off1();
			off2();
		}
	} finally {
		forgetSessionCwd(sidA);
		forgetSessionCwd(sidB);
		forgetSessionMode(sidA);
		forgetSessionMode(sidB);
		forgetPromptSession(sidA);
		forgetPromptSession(sidB);
	}
});
