import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, test, vi } from "vitest";
import {
	normalizeContext,
	type Api,
	type AssistantMessage,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import extension from "../extensions/index.js";
import type { DriverActivity, DriverTurnRequest, TurnDriver, TurnHandle, TurnOutcome } from "../src/driver-types.js";
import {
	ACP_HANDOFF_BYTES,
	FOREIGN_DELTA_PREAMBLE,
	PI_SUMMARY_PREFIX,
	PI_SUMMARY_SUFFIX,
	SESSION_BOOTSTRAP_PREAMBLE,
	extractImages,
	prepareForeignDelta,
	prepareHandoff,
} from "../src/handoff.js";
import {
	ToolRoundTrips,
	createStreamSimple,
	rotateAgySession,
	sessionKey,
} from "../src/provider.js";
import { SessionStore } from "../src/sessions.js";
import { loadConfig } from "../src/config.js";
import { AcpDriver } from "../src/acp/driver.js";
import { agyConversationDir } from "../src/agy-paths.js";

const model: Model<Api> = {
	id: "gemini-flash",
	name: "Gemini 3.8 Flash",
	api: "agy-bridge" as Api,
	provider: "antigravity",
	baseUrl: "agy-bridge://antigravity",
	reasoning: false,
	input: ["text", "image"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
};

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

const user = (content: Extract<Message, { role: "user" }>["content"], timestamp = 1): Message => ({
	role: "user",
	content,
	timestamp,
});

const compactionMsg = (summary: string, timestamp = 0): Message => ({
	role: "user",
	content: `${PI_SUMMARY_PREFIX}${summary}${PI_SUMMARY_SUFFIX}`,
	timestamp,
});

const asst = (
	provider: string,
	content: Extract<Message, { role: "assistant" }>["content"],
	timestamp = 2,
): Message => ({
	role: "assistant",
	content,
	api: "agy-bridge",
	provider,
	model: provider === "antigravity" ? "gemini-flash" : "claude-sonnet",
	usage: zeroUsage(),
	stopReason: "stop",
	timestamp,
});

const toolRes = (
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

function createFakeDriver(nextConversationId: () => string) {
	const requests: DriverTurnRequest[] = [];
	let activeHandle: TurnHandle | null = null;
	const driver: TurnDriver = {
		state: "idle",
		onTurnEnd: undefined,
		get activeHandle() {
			return activeHandle;
		},
		reentry() {
			return activeHandle;
		},
		kickIdle() {},
		async run(req: DriverTurnRequest): Promise<TurnHandle> {
			requests.push(req);
			const cid = req.conversationId ?? nextConversationId();
			const outcome: TurnOutcome = {
				status: "OK",
				response: "ok",
				finished: true,
				aborted: false,
				conversationId: cid,
				modelOutputSeen: true,
			};
			const handle: TurnHandle = {
				id: `h-${requests.length}`,
				conversationId: cid,
				bindingOrigin: req.bindingOrigin,
				outcome: Promise.resolve(outcome),
				next: async () => null,
				pushExternal() {},
			};
			return handle;
		},
		async close() {},
		snapshot() {
			return {
				engine: "acp",
				state: "idle",
				stats: { spawns: 0, turns: requests.length, reused: 0, recycles: 0, recycleReasons: {} },
				lifecycle: [],
			};
		},
	};
	return {
		driver,
		requests,
		setActive(h: TurnHandle | null) {
			activeHandle = h;
		},
	};
}

async function drain(stream: ReturnType<ReturnType<typeof createStreamSimple>>): Promise<AssistantMessage> {
	let finalMsg!: AssistantMessage;
	for await (const ev of stream) {
		if (ev.type === "done") finalMsg = ev.message;
		if (ev.type === "error") finalMsg = ev.error;
	}
	return finalMsg;
}

const cleanups: Array<() => void> = [];
afterEach(() => {
	for (const fn of cleanups.splice(0)) fn();
	vi.restoreAllMocks();
	vi.unstubAllEnvs();
});

function mkTmp(prefix = "agy-sync-"): string {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
	cleanups.push(() => fs.rmSync(dir, { recursive: true, force: true }));
	return dir;
}

test("ACP handoff keeps 15KB summary and 10KB retained turns intact without halving", () => {
	const bigSummary = `SUMMARY_HEAD_${"A".repeat(15_000)}_SUMMARY_TAIL`;
	const retainedReply = `RETAINED_HEAD_${"B".repeat(10_000)}_RETAINED_TAIL`;
	const ctx = normalizeContext({
		messages: [
			compactionMsg(bigSummary),
			asst("antigravity", [{ type: "text", text: retainedReply }]),
			user("continue work"),
		],
	});
	const prepared = prepareHandoff(ctx, "acp", new Set(), {
		summary: bigSummary,
		timestamp: new Date(0).toISOString(),
	});
	assert.ok(Buffer.byteLength(prepared.text) <= ACP_HANDOFF_BYTES);
	assert.match(prepared.text, /SUMMARY_HEAD_/);
	assert.match(prepared.text, /_SUMMARY_TAIL/);
	assert.match(prepared.text, /RETAINED_HEAD_/);
	assert.match(prepared.text, /_RETAINED_TAIL/);
	assert.doesNotMatch(prepared.text, /\[summary truncated\]/);
	assert.doesNotMatch(prepared.text, /\[earlier retained turns truncated\]/);
});

test("handoff serializes assistant toolCall blocks and caps giant individual toolResults", () => {
	const giantResult = `BIG_START_${"X".repeat(50_000)}_BIG_END`;
	const ctx = normalizeContext({
		messages: [
			compactionMsg("short summary"),
			asst("antigravity", [
				{ type: "text", text: "Asking user before editing." },
				{
					type: "toolCall",
					id: "ask-1",
					name: "ask_user_question",
					arguments: { question: "Proceed with refactor?" },
				},
			]),
			toolRes("ask-1", "ask_user_question", giantResult),
			user("Yes, proceed."),
			asst("antigravity", [
				{
					type: "toolCall",
					id: "bash-1",
					name: "bash",
					arguments: { command: "pnpm test" },
				},
			]),
			toolRes("bash-1", "bash", "ALL_TESTS_PASSED"),
			user("next step"),
		],
	});
	const prepared = prepareHandoff(ctx, "acp", new Set(), {
		summary: "short summary",
		timestamp: new Date(0).toISOString(),
	});
	assert.match(prepared.text, /\[tool call: ask_user_question\({"question":"Proceed with refactor\?"}\)\]/);
	assert.match(prepared.text, /\[tool call: bash\({"command":"pnpm test"}\)\]/);
	assert.match(prepared.text, /BIG_START_/);
	assert.match(prepared.text, /\[truncated\]/);
	assert.doesNotMatch(prepared.text, /_BIG_END/);
	assert.match(prepared.text, /Yes, proceed\./, "giant toolResult must not wipe out following retained turns");
	assert.match(prepared.text, /ALL_TESTS_PASSED/);

	// Foreign delta also preserves toolCall blocks.
	const delta = prepareForeignDelta(
		[
			user("foreign ask"),
			asst("anthropic", [{ type: "toolCall", id: "cl-1", name: "edit", arguments: { path: "foo.ts" } }]),
			toolRes("cl-1", "edit", "edited foo.ts"),
		],
		"acp",
		new Set(),
	);
	assert.match(delta, /\[tool call: edit\({"path":"foo\.ts"}\)\]/);
	assert.match(delta, /edited foo\.ts/);
});

test("delivered escalated toolResult survives compaction handoff while undelivered rotated result stays excluded", async () => {
	vi.stubEnv("AGY_MODE", "accept-edits");
	vi.stubEnv("AGY_SYSTEM_PROMPT", "0");
	vi.useFakeTimers();
	try {
		const dir = mkTmp();
		const store = new SessionStore(path.join(dir, "sessions.json"));
		let seq = 0;
		const fake = createFakeDriver(() => `conv-${++seq}`);
		const roundTrips = new ToolRoundTrips(fake.driver, undefined, { escalateAfterMs: 100 });
		const key = sessionKey({ sessionId: "esc-handoff" } as SimpleStreamOptions, dir, "acp");
		const oldOwner: TurnHandle = {
			id: "old-turn",
			conversationId: "conv-old",
			bindingOrigin: { key, generation: 0 },
			outcome: Promise.resolve({ status: "OK", response: "ok", finished: true, aborted: false, conversationId: "conv-old" }),
			next: async () => null,
			pushExternal() {},
		};
		fake.setActive(oldOwner);
		const pDelivered = roundTrips.onToolCall("call-delivered", "bash", {}, new AbortController().signal);
		const pUndelivered = roundTrips.onToolCall("call-undelivered", "bash", {}, new AbortController().signal);
		await vi.advanceTimersByTimeAsync(200);
		assert.ok("escalated" in await pDelivered);
		assert.ok("escalated" in await pUndelivered);
		fake.setActive(null);

		assert.equal(roundTrips.resolve("call-delivered", "DELIVERED_TOOL_OUTPUT", false), true);
		assert.equal(roundTrips.markDelivered("call-delivered"), true);
		assert.equal(roundTrips.resolve("call-undelivered", "UNDELIVERED_ORPHAN_OUTPUT", false), true);

		rotateAgySession(store, "esc-handoff", dir, "acp", {
			summary: "compaction-summary-1",
			timestamp: new Date(0).toISOString(),
		});

		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.8-flash", id: "gemini-flash" }],
			store,
			driver: fake.driver,
			acpDriver: fake.driver,
			engine: "acp",
			roundTrips,
		});
		const reply = await drain(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compactionMsg("compaction-summary-1"),
						asst("antigravity", [{ type: "toolCall", id: "call-delivered", name: "bash", arguments: {} }]),
						toolRes("call-delivered", "bash", "DELIVERED_TOOL_OUTPUT"),
						asst("antigravity", [{ type: "toolCall", id: "call-undelivered", name: "bash", arguments: {} }]),
						toolRes("call-undelivered", "bash", "UNDELIVERED_ORPHAN_OUTPUT"),
						user("continue"),
					],
				}),
				{ sessionId: "esc-handoff", cwd: dir } as SimpleStreamOptions,
			),
		);
		assert.equal(reply.stopReason, "stop");
		const ctxText = fake.requests[0]!.contextBlock?.text ?? "";
		assert.match(ctxText, /DELIVERED_TOOL_OUTPUT/);
		assert.doesNotMatch(ctxText, /UNDELIVERED_ORPHAN_OUTPUT/);
	} finally {
		vi.useRealTimers();
	}
});

for (const engine of ["acp", "stream-json"] as const) {
	test(`${engine} survives /compact followed by /reload with 0 or N retained turns`, async () => {
		vi.stubEnv("AGY_MODE", "accept-edits");
		vi.stubEnv("AGY_SYSTEM_PROMPT", "0");
		vi.stubEnv("AGY_DIGEST", "0");
		vi.stubEnv("AGY_HISTORY_SYNC", "1");

		const dir = mkTmp();
		const storePath = path.join(dir, "sessions.json");
		const store1 = new SessionStore(storePath);
		const sid = `compact-reload-${engine}`;
		store1.set(sessionKey({ sessionId: sid } as SimpleStreamOptions, dir, engine), {
			conversationId: "old-conv",
			lastStepIdx: -1,
			lastMessageCount: 10,
			cwd: dir,
		});
		rotateAgySession(store1, sid, dir, engine, {
			summary: "RELOAD_SURVIVING_SUMMARY",
			timestamp: new Date(1000).toISOString(),
		});
		await store1.flush();

		// Simulate /reload: fresh SessionStore loaded from disk (in-memory rotations wiped!)
		const store2 = new SessionStore(storePath);
		let seq = 0;
		const fake = createFakeDriver(() => `reloaded-${++seq}`);
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.8-flash", id: "gemini-flash" }],
			store: store2,
			driver: fake.driver,
			acpDriver: engine === "acp" ? fake.driver : undefined,
			engine,
			roundTrips: new ToolRoundTrips(fake.driver),
		});

		// Case A: 0 retained turns ([compactionSummary, user])
		const res = await drain(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compactionMsg("RELOAD_SURVIVING_SUMMARY", 1000),
						user("pick up after reload"),
					],
				}),
				{ sessionId: sid, cwd: dir } as SimpleStreamOptions,
			),
		);
		assert.equal(res.stopReason, "stop");
		const wire = engine === "acp" ? fake.requests[0]!.contextBlock?.text ?? "" : fake.requests[0]!.prompt;
		assert.match(wire, /RELOAD_SURVIVING_SUMMARY/);
		assert.match(wire, /\[pi compaction summary\]/);
		if (engine === "acp") {
			assert.equal(fake.requests[0]!.prompt, "pick up after reload");
		} else {
			assert.ok(fake.requests[0]!.prompt.endsWith("pick up after reload"));
		}

		// Turn 2 after reload must be 100% cache-clean (no contextBlock / no repeated summary)
		await drain(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compactionMsg("RELOAD_SURVIVING_SUMMARY", 1000),
						user("pick up after reload"),
						asst("antigravity", [{ type: "text", text: "ok" }]),
						user("follow-up turn"),
					],
				}),
				{ sessionId: sid, cwd: dir } as SimpleStreamOptions,
			),
		);
		assert.equal(fake.requests[1]!.conversationId, "reloaded-1");
		assert.equal(fake.requests[1]!.contextBlock, undefined);
		assert.equal(fake.requests[1]!.prompt, "follow-up turn");
	});
}

test("fresh-session bootstrap, mixed-provider foreign-delta, and cache-clean consecutive turns", async () => {
	vi.stubEnv("AGY_MODE", "accept-edits");
	vi.stubEnv("AGY_SYSTEM_PROMPT", "0");
	vi.stubEnv("AGY_DIGEST", "0");
	vi.stubEnv("AGY_HISTORY_SYNC", "1");

	const dir = mkTmp();
	const store = new SessionStore(path.join(dir, "sessions.json"));
	let seq = 0;
	const fake = createFakeDriver(() => `conv-${++seq}`);
	const streamSimple = createStreamSimple({
		entries: [{ full: "gemini-3.8-flash", id: "gemini-flash" }],
		store,
		driver: fake.driver,
		acpDriver: fake.driver,
		engine: "acp",
		roundTrips: new ToolRoundTrips(fake.driver),
	});
	const opts = { sessionId: "mixed-providers", cwd: dir } as SimpleStreamOptions;

	// Turn 1: fresh agy session inheriting prior Claude history (/fork or provider switch)
	const t1Msgs: Message[] = [
		user("initial claude task"),
		asst("anthropic", [{ type: "text", text: "claude initial answer" }]),
		user("agy turn 1"),
	];
	await drain(streamSimple(model, normalizeContext({ messages: t1Msgs }), opts));
	assert.equal(fake.requests[0]!.conversationId, null);
	assert.equal(fake.requests[0]!.prompt, "agy turn 1");
	assert.match(fake.requests[0]!.contextBlock?.text ?? "", new RegExp(SESSION_BOOTSTRAP_PREAMBLE.slice(0, 30).replace(/[[\]]/g, "\\$&")));
	assert.match(fake.requests[0]!.contextBlock?.text ?? "", /initial claude task/);
	assert.match(fake.requests[0]!.contextBlock?.text ?? "", /claude initial answer/);

	// Turn 2: consecutive agy turn -> ZERO contextBlock (100% cache hit)
	const t2Msgs: Message[] = [
		...t1Msgs,
		asst("antigravity", [{ type: "text", text: "agy reply 1" }]),
		user("agy turn 2"),
	];
	await drain(streamSimple(model, normalizeContext({ messages: t2Msgs }), opts));
	assert.equal(fake.requests[1]!.conversationId, "conv-1");
	assert.equal(fake.requests[1]!.contextBlock, undefined);
	assert.equal(fake.requests[1]!.prompt, "agy turn 2");

	// Turn 3: Claude runs in between, then back to agy -> injects ONLY missed Claude turn
	const t3Msgs: Message[] = [
		...t2Msgs,
		asst("antigravity", [{ type: "text", text: "agy reply 2" }]),
		user("mid-session claude prompt"),
		asst("anthropic", [{ type: "text", text: "mid-session claude reply" }]),
		user("agy turn 3"),
	];
	await drain(streamSimple(model, normalizeContext({ messages: t3Msgs }), opts));
	assert.equal(fake.requests[2]!.conversationId, "conv-1");
	const delta = fake.requests[2]!.contextBlock?.text ?? "";
	assert.match(delta, new RegExp(FOREIGN_DELTA_PREAMBLE.slice(0, 30).replace(/[[\]]/g, "\\$&")));
	assert.match(delta, /mid-session claude prompt/);
	assert.match(delta, /mid-session claude reply/);
	assert.doesNotMatch(delta, /initial claude task/);
	assert.doesNotMatch(delta, /agy reply 2/);

	// Turn 4: consecutive agy turn -> ZERO contextBlock again
	const t4Msgs: Message[] = [
		...t3Msgs,
		asst("antigravity", [{ type: "text", text: "agy reply 3" }]),
		user("agy turn 4"),
	];
	await drain(streamSimple(model, normalizeContext({ messages: t4Msgs }), opts));
	assert.equal(fake.requests[3]!.conversationId, "conv-1");
	assert.equal(fake.requests[3]!.contextBlock, undefined);
	assert.equal(fake.requests[3]!.prompt, "agy turn 4");
});

test("declarative history divergence and cwd changes rotate cleanly to a fresh conversation", async () => {
	vi.stubEnv("AGY_MODE", "accept-edits");
	vi.stubEnv("AGY_SYSTEM_PROMPT", "0");
	vi.stubEnv("AGY_DIGEST", "0");
	vi.stubEnv("AGY_HISTORY_SYNC", "1");

	const dirA = mkTmp("agy-cwd-a-");
	const dirB = mkTmp("agy-cwd-b-");
	const store = new SessionStore(path.join(dirA, "sessions.json"));
	let seq = 0;
	const fake = createFakeDriver(() => `conv-${++seq}`);
	const streamSimple = createStreamSimple({
		entries: [{ full: "gemini-3.8-flash", id: "gemini-flash" }],
		store,
		driver: fake.driver,
		acpDriver: fake.driver,
		engine: "acp",
		roundTrips: new ToolRoundTrips(fake.driver),
	});

	const t1: Message[] = [user("u1")];
	await drain(streamSimple(model, normalizeContext({ messages: t1 }), { sessionId: "div-1", cwd: dirA } as SimpleStreamOptions));
	const t2: Message[] = [user("u1"), asst("antigravity", [{ type: "text", text: "a1" }]), user("u2")];
	await drain(streamSimple(model, normalizeContext({ messages: t2 }), { sessionId: "div-1", cwd: dirA } as SimpleStreamOptions));
	assert.equal(fake.requests[1]!.conversationId, "conv-1");

	// External /tree rewind without an event: history replaced on branch B
	const rewound: Message[] = [
		user("u1"),
		asst("antigravity", [{ type: "text", text: "a1" }]),
		user("branch-b-turn"),
		asst("antigravity", [{ type: "text", text: "branch-b-reply" }]),
		user("branch-b-next"),
	];
	await drain(streamSimple(model, normalizeContext({ messages: rewound }), { sessionId: "div-1", cwd: dirA } as SimpleStreamOptions));
	assert.equal(fake.requests[2]!.conversationId, null, "diverged history must rotate to a fresh agy conversation");
	assert.equal(fake.requests[2]!.forceFresh, true);
	assert.match(fake.requests[2]!.contextBlock?.text ?? "", /branch-b-turn/);

	// cwd change on an existing bound session also rotates
	await drain(
		streamSimple(
			model,
			normalizeContext({
				messages: [...rewound, asst("antigravity", [{ type: "text", text: "ok" }]), user("after cwd switch")],
			}),
			{ sessionId: "div-1", cwd: dirB } as SimpleStreamOptions,
		),
	);
	assert.equal(fake.requests[3]!.conversationId, null, "cwd change must rotate to a fresh agy conversation");
	assert.equal(fake.requests[3]!.cwd, dirB);
});

test("discardRotatedSession rejects stale non-escalated parks for only the rotated session", async () => {
	const fake = createFakeDriver(() => "conv-1");
	const roundTrips = new ToolRoundTrips(fake.driver, undefined, { escalateAfterMs: 60_000 });

	const handleA: TurnHandle = {
		id: "turn-a",
		bindingOrigin: { key: "sid:sess-a@acp", generation: 0 },
		outcome: Promise.resolve({ status: "OK", response: "ok", finished: true, aborted: false }),
		next: async () => null,
		pushExternal() {},
	};
	const handleB: TurnHandle = {
		id: "turn-b",
		bindingOrigin: { key: "sid:sess-b@acp", generation: 0 },
		outcome: Promise.resolve({ status: "OK", response: "ok", finished: true, aborted: false }),
		next: async () => null,
		pushExternal() {},
	};

	fake.setActive(handleA);
	const parkA = roundTrips.onToolCall("call-a", "read", {}, new AbortController().signal);
	fake.setActive(handleB);
	const parkB = roundTrips.onToolCall("call-b", "read", {}, new AbortController().signal);

	const discardedActive = roundTrips.discardRotatedSession("sid:sess-a@acp", 1, "Session branch changed");
	assert.equal(discardedActive, false, "active handle belongs to sess-b, not sess-a");
	await assert.rejects(parkA, /Session branch changed/);
	assert.deepEqual(roundTrips.pendingIds, ["call-b"], "sibling session park must stay untouched");
	assert.deepEqual(roundTrips.deadIds, [], "discarded rotated parks must not leave late-delivery tombstones");

	assert.equal(roundTrips.resolve("call-b", "sibling-ok", false), true);
	const resB = await parkB;
	assert.equal("escalated" in resB, false);
});

test("extractImages scans the full trailing user suffix even with a trailing CustomMessage", () => {
	const ctx = normalizeContext({
		messages: [
			user([
				{ type: "text", text: "inspect this screenshot" },
				{ type: "image", data: "ZmFrZS1wbmc=", mimeType: "image/png" },
			]),
			user("trailing custom language reminder"),
		],
	});
	assert.deepEqual(extractImages(ctx), [{ data: "ZmFrZS1wbmc=", mimeType: "image/png" }]);
});

test("orphaned toolResult with aborted signal settles cleanly without dispatching", async () => {
	vi.stubEnv("AGY_MODE", "accept-edits");
	const dir = mkTmp();
	const fake = createFakeDriver(() => "conv-1");
	const streamSimple = createStreamSimple({
		entries: [{ full: "gemini-3.8-flash", id: "gemini-flash" }],
		store: new SessionStore(path.join(dir, "sessions.json")),
		driver: fake.driver,
		acpDriver: fake.driver,
		engine: "acp",
		roundTrips: new ToolRoundTrips(fake.driver),
	});
	const ac = new AbortController();
	ac.abort();
	const msg = await drain(
		streamSimple(
			model,
			normalizeContext({
				messages: [
					user("run"),
					asst("antigravity", [{ type: "toolCall", id: "orphan-1", name: "bash", arguments: {} }]),
					toolRes("orphan-1", "bash", "aborted"),
				],
			}),
			{ sessionId: "orphan-abort", cwd: dir, signal: ac.signal } as SimpleStreamOptions,
		),
	);
	assert.equal(msg.stopReason, "stop");
	assert.equal(fake.requests.length, 0);
});

test("mid-turn user steering rides the last live bridge tool result", async () => {
	vi.stubEnv("AGY_MODE", "accept-edits");
	const dir = mkTmp();
	const fake = createFakeDriver(() => "conv-steer");
	const roundTrips = new ToolRoundTrips(fake.driver, undefined, { escalateAfterMs: 60_000 });
	let finish!: (o: TurnOutcome) => void;
	const outcome = new Promise<TurnOutcome>((r) => { finish = r; });
	const handle: TurnHandle = {
		id: "live-steer",
		conversationId: "conv-steer",
		bindingOrigin: { key: sessionKey({ sessionId: "steer-1" } as SimpleStreamOptions, dir, "acp"), generation: 0 },
		outcome,
		next: async (): Promise<DriverActivity | null> => {
			await outcome;
			return null;
		},
		pushExternal() {},
	};
	fake.setActive(handle);
	const parked = roundTrips.onToolCall("call-steer", "bash", { command: "sleep 1" }, new AbortController().signal);

	const streamSimple = createStreamSimple({
		entries: [{ full: "gemini-3.8-flash", id: "gemini-flash" }],
		store: new SessionStore(path.join(dir, "sessions.json")),
		driver: fake.driver,
		acpDriver: fake.driver,
		engine: "acp",
		roundTrips,
	});
	const runPromise = drain(
		streamSimple(
			model,
			normalizeContext({
				messages: [
					user("initial"),
					asst("antigravity", [{ type: "toolCall", id: "call-steer", name: "bash", arguments: {} }]),
					toolRes("call-steer", "bash", "command stdout"),
					user([
						{ type: "text", text: "actually stop and check foo.ts" },
						{ type: "image", data: "aW1n", mimeType: "image/png" },
					]),
				],
			}),
			{ sessionId: "steer-1", cwd: dir } as SimpleStreamOptions,
		),
	);
	const resolved = await parked;
	assert.equal("escalated" in resolved, false);
	if (!("escalated" in resolved)) {
		const textBlock = resolved.content.find((b) => b.type === "text")?.text ?? "";
		assert.match(textBlock, /command stdout/);
		assert.match(textBlock, /\[User steering message received while tool was executing\]/);
		assert.match(textBlock, /actually stop and check foo\.ts/);
		assert.ok(resolved.content.some((b) => b.type === "image" && b.data === "aW1n"));
	}
	finish({ status: "OK", response: "steered reply", finished: true, aborted: false, conversationId: "conv-steer" });
	const finalMsg = await runPromise;
	assert.equal(finalMsg.stopReason, "stop");
});

test("ToolRoundTrips.waitForPoll long-polls event-driven: wakes immediately on settle, abort, and timeout", async () => {
	const fake = createFakeDriver(() => "conv-poll");
	const roundTrips = new ToolRoundTrips(fake.driver, undefined, { escalateAfterMs: 10 });
	const owner: TurnHandle = {
		id: "poll-turn",
		conversationId: "conv-poll",
		outcome: Promise.resolve({ status: "OK", response: "ok", finished: true, aborted: false, conversationId: "conv-poll" }),
		next: async () => null,
		pushExternal() {},
	};
	fake.setActive(owner);

	// 1. Wakes immediately when resolved (well before 5s wait budget)
	const p1 = roundTrips.onToolCall("lp-1", "bash", {}, new AbortController().signal);
	assert.ok("escalated" in await p1);
	const t0 = Date.now();
	setTimeout(() => { roundTrips.resolve("lp-1", "DONE_FAST", false); }, 25);
	const v1 = await roundTrips.waitForPoll("lp-1", 5_000);
	assert.equal(v1?.state, "done");
	assert.equal(v1?.text, "DONE_FAST");
	assert.ok(Date.now() - t0 < 1_000, "waitForPoll must wake immediately on settle");

	// 2. Returns running after maxWaitMs elapses
	const p2 = roundTrips.onToolCall("lp-2", "bash", {}, new AbortController().signal);
	assert.ok("escalated" in await p2);
	const t1 = Date.now();
	const v2 = await roundTrips.waitForPoll("lp-2", 40);
	assert.equal(v2?.state, "running");
	assert.ok(Date.now() - t1 >= 30);

	// 3. Wakes immediately on AbortSignal abort
	const ac = new AbortController();
	const t2 = Date.now();
	setTimeout(() => ac.abort(), 20);
	const v3 = await roundTrips.waitForPoll("lp-2", 5_000, ac.signal);
	assert.equal(v3?.state, "running");
	assert.ok(Date.now() - t2 < 1_000, "waitForPoll must wake immediately on abort");

	// 4. Unknown id returns immediately
	const t3 = Date.now();
	assert.equal(await roundTrips.waitForPoll("nonexistent", 5_000), undefined);
	assert.ok(Date.now() - t3 < 200);

	roundTrips.clearEscalations("test cleanup");
});

test("extension wires session_tree rotation, /agy history-sync, and /agy tasks tail <id>", async () => {
	const home = mkTmp("agy-ext-home-");
	vi.stubEnv("HOME", home);
	vi.stubEnv("USERPROFILE", home);
	vi.stubEnv("AGY_ENGINE", "acp");
	vi.stubEnv("AGY_ASK_TOOL", "0");
	vi.stubEnv("AGY_WEB_TOOLS", "0");
	vi.stubEnv("AGY_HISTORY_SYNC", undefined);

	const handlers = new Map<string, Array<(e: any, ctx: any) => any>>();
	let agyHandler: ((args: string, ctx: any) => Promise<void>) | undefined;
	await extension({
		on: (name: string, fn: (e: any, ctx: any) => any) => {
			handlers.set(name, [...(handlers.get(name) ?? []), fn]);
		},
		registerProvider() {},
		registerTool() {},
		registerEntryRenderer() {},
		registerCommand: (name: string, def: { handler: (args: string, ctx: any) => Promise<void> }) => {
			if (name === "agy") agyHandler = def.handler;
		},
		appendEntry() {},
		getAllTools: () => [],
		getActiveTools: () => [],
	} as unknown as ExtensionAPI);

	assert.ok(handlers.has("session_tree"), "extension must subscribe to session_tree");
	assert.ok(handlers.has("session_before_compact"), "extension must subscribe to session_before_compact");
	assert.ok(handlers.has("session_before_tree"), "extension must subscribe to session_before_tree");
	assert.ok(agyHandler);

	const notices: string[] = [];
	const cmdCtx = {
		mode: "rpc",
		ui: { notify: (msg: string) => notices.push(msg), setStatus() {} },
	};

	await agyHandler!("history-sync off", cmdCtx);
	assert.equal(loadConfig().historySync, false);
	assert.match(notices.at(-1) ?? "", /history-sync off/);

	await agyHandler!("history-sync on", cmdCtx);
	assert.equal(loadConfig().historySync, true);
	assert.match(notices.at(-1) ?? "", /history-sync on/);

	// Verify /agy tasks tail <id> parses <id> cleanly (slice(1) fix)
	const convId = "conv-tasks-tail-test";
	const convDir = agyConversationDir("acp", convId);
	const taskDir = path.join(convDir, ".system_generated", "tasks");
	fs.mkdirSync(taskDir, { recursive: true });
	fs.writeFileSync(path.join(taskDir, "task-0.log"), "TASK_TAIL_LINE_OK\n", "utf8");
	const snapSpy = vi.spyOn(AcpDriver.prototype, "snapshot").mockReturnValue({
		engine: "acp",
		state: "idle",
		conversationId: convId,
		stats: { spawns: 0, turns: 1, reused: 0, recycles: 0, recycleReasons: {} },
		lifecycle: [],
	});
	try {
		await agyHandler!("tasks tail 0", cmdCtx);
		assert.match(notices.at(-1) ?? "", /task #0 tail:[\s\S]*TASK_TAIL_LINE_OK/);
	} finally {
		snapSpy.mockRestore();
		fs.rmSync(convDir, { recursive: true, force: true });
	}

	// Trigger session_shutdown so the extension cleans up cleanly
	for (const fn of handlers.get("session_shutdown") ?? []) {
		await fn({}, { sessionManager: { getSessionId: () => "ext-test" } });
	}
});

test("multi-tool continuation advances persisted digests so the next turn stays synced without foreign-delta", async () => {
	vi.stubEnv("AGY_MODE", "accept-edits");
	vi.stubEnv("AGY_SYSTEM_PROMPT", "0");
	const dir = mkTmp();
	const store = new SessionStore(path.join(dir, "sessions.json"));
	const requests: DriverTurnRequest[] = [];
	let activeHandle: TurnHandle | null = null;
	let runCount = 0;
	let finishToolTurn!: (o: TurnOutcome) => void;
	const driver: TurnDriver = {
		state: "idle",
		onTurnEnd: undefined,
		get activeHandle() { return activeHandle; },
		reentry() { return activeHandle; },
		kickIdle() {},
		async run(req: DriverTurnRequest): Promise<TurnHandle> {
			requests.push(req);
			runCount += 1;
			const cid = req.conversationId ?? "conv-multi-tool";
			if (runCount === 2) {
				// Turn 2 parks on a bridge tool call and finishes on continuation.
				const outcome = new Promise<TurnOutcome>((resolve) => { finishToolTurn = resolve; });
				let emitted = false;
				const handle: TurnHandle = {
					id: "h-tool",
					conversationId: cid,
					bindingOrigin: req.bindingOrigin,
					outcome,
					async next() {
						if (!emitted) {
							emitted = true;
							return { type: "bridge_call", callId: "c-bash-1", name: "bash", args: { command: "echo hi" } };
						}
						await outcome;
						return null;
					},
					pushExternal() {},
				};
				activeHandle = handle;
				return handle;
			}
			const outcome: TurnOutcome = {
				status: "OK",
				response: `reply-${runCount}`,
				finished: true,
				aborted: false,
				conversationId: cid,
				modelOutputSeen: true,
			};
			return {
				id: `h-${runCount}`,
				conversationId: cid,
				bindingOrigin: req.bindingOrigin,
				outcome: Promise.resolve(outcome),
				next: async () => null,
				pushExternal() {},
			};
		},
		async close() {},
		snapshot() {
			return {
				engine: "acp",
				state: "idle",
				stats: { spawns: 0, turns: runCount, reused: 0, recycles: 0, recycleReasons: {} },
				lifecycle: [],
			};
		},
	};
	const roundTrips = new ToolRoundTrips(driver, undefined, { escalateAfterMs: 60_000 });
	const streamSimple = createStreamSimple({
		entries: [{ full: "gemini-3.8-flash", id: "gemini-flash" }],
		store,
		driver,
		acpDriver: driver,
		engine: "acp",
		roundTrips,
	});
	const opts = { sessionId: "multi-tool-sync", cwd: dir } as SimpleStreamOptions;

	// Turn 1: binds conv-multi-tool with no tool calls.
	const u1 = user("turn 1");
	const a1 = await drain(streamSimple(model, normalizeContext({ messages: [u1] }), opts));
	assert.equal(a1.stopReason, "stop");
	assert.equal(requests.length, 1);
	assert.equal(requests[0]!.contextBlock, undefined);

	// Turn 2: calls bash (parks), then re-enters via continuation and finishes with stop.
	const u2 = user("turn 2 with tool");
	const a2Park = await drain(streamSimple(model, normalizeContext({ messages: [u1, a1, u2] }), opts));
	assert.equal(a2Park.stopReason, "toolUse");
	const tr1 = toolRes("c-bash-1", "bash", "hi");
	const toolPromise = roundTrips.onToolCall("c-bash-1", "bash", { command: "echo hi" }, new AbortController().signal);
	const contPromise = drain(streamSimple(model, normalizeContext({ messages: [u1, a1, u2, a2Park, tr1] }), opts));
	await toolPromise;
	finishToolTurn({ status: "OK", response: "done tool", finished: true, aborted: false, conversationId: "conv-multi-tool", modelOutputSeen: true });
	activeHandle = null;
	const a2Done = await contPromise;
	assert.equal(a2Done.stopReason, "stop");

	// Turn 3: must stay synced on conv-multi-tool with ZERO foreign-delta contextBlock.
	const u3 = user("turn 3");
	const a3 = await drain(streamSimple(model, normalizeContext({ messages: [u1, a1, u2, a2Park, tr1, a2Done, u3] }), opts));
	assert.equal(a3.stopReason, "stop");
	assert.equal(requests.length, 3);
	assert.equal(requests[2]!.conversationId, "conv-multi-tool");
	assert.equal(requests[2]!.contextBlock, undefined, "completed multi-tool turn must not trigger foreign-delta on next turn");
	assert.equal(requests[2]!.prompt, "turn 3");
});

test("ACP_HANDOFF_BYTES leaves headroom below antigravity acp ~192KB prompt truncation limit", () => {
	assert.ok(ACP_HANDOFF_BYTES <= 128_000, `ACP_HANDOFF_BYTES (${ACP_HANDOFF_BYTES}) risks truncating trailing user prompt`);
});
