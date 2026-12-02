import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { calculateCost, normalizeContext, type Usage } from "@earendil-works/pi-ai";
import { getModels, isContextOverflow } from "@earendil-works/pi-ai/compat";
import { calculateContextTokens, shouldCompact } from "@earendil-works/pi-coding-agent";
import { beforeAll, expect, test, vi } from "vitest";
import { warmJobLauncher } from "./helpers/warm-job-launcher.js";
import { AcpDriver } from "../src/acp/driver.js";
import type { DriverActivity, TurnDriver } from "../src/driver-types.js";
import { type AgyModelEntry, toPiModel } from "../src/models.js";
import { createStreamSimple, ToolRoundTrips } from "../src/provider.js";
import { SessionStore } from "../src/sessions.js";
import { toPiUsage } from "../src/stream-events.js";

// Each isolated file owns a fresh Windows job helper.
beforeAll(warmJobLauncher, 60_000);

function emptyUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

test("normalized Gemini Flash usage reports catalog API-equivalent cost", () => {
	const usage = emptyUsage();
	toPiUsage(
		{ input_tokens: 1_000_000, output_tokens: 1_000_000, cache_read_tokens: 1_000_000 },
		usage,
		"gemini-3-6-flash",
	);
	expect(usage.cost).toEqual({
		input: 0.75,
		output: 3.75,
		cacheRead: 0.075,
		cacheWrite: 0,
		total: 4.575,
		totalFromProvider: false,
	});
	expect(usage.totalTokens).toBe(3_000_000);
});

// Check each normalized id against SDK pricing for its catalog equivalent,
// including input-token tiers, rather than a frozen price snapshot.
// Single-tier discovery preserves the qualified id, so price those variants too.
test.each([
	["gemini-4-argon", "google", "gemini-4-argon"],
	["gemini-4-argon-low", "google", "gemini-4-argon"],
	["gemini-4-argon-medium", "google", "gemini-4-argon"],
	["gemini-4-argon-high", "google", "gemini-4-argon"],
	["gemini-4-carbon", "google", "gemini-4-carbon"],
	["gemini-4-carbon-low", "google", "gemini-4-carbon"],
	["gemini-4-carbon-medium", "google", "gemini-4-carbon"],
	["gemini-4-carbon-high", "google", "gemini-4-carbon"],
	["gemini-4-hydrogen", "google", "gemini-4-hydrogen"],
	["gemini-4-hydrogen-low", "google", "gemini-4-hydrogen"],
	["gemini-4-hydrogen-medium", "google", "gemini-4-hydrogen"],
	["gemini-4-hydrogen-high", "google", "gemini-4-hydrogen"],
	["gemini-4-hydrogen-xhigh", "google", "gemini-4-hydrogen"],
	["gemini-4-neon", "google", "gemini-4-neon"],
	["gemini-4-neon-low", "google", "gemini-4-neon"],
	["gemini-4-neon-medium", "google", "gemini-4-neon"],
	["gemini-4-neon-high", "google", "gemini-4-neon"],
	["gemini-4-neon-xhigh", "google", "gemini-4-neon"],
	["gemini-3-8-flash", "google", "gemini-3.8-flash"],
	["gemini-3-8-flash-low", "google", "gemini-3.8-flash"],
	["gemini-3-8-flash-medium", "google", "gemini-3.8-flash"],
	["gemini-3-8-flash-high", "google", "gemini-3.8-flash"],
	["claude-sonnet-5-5", "anthropic", "claude-sonnet-5-5"],
	["claude-sonnet-5-5-low", "anthropic", "claude-sonnet-5-5"],
	["claude-sonnet-5-5-medium", "anthropic", "claude-sonnet-5-5"],
	["claude-sonnet-5-5-high", "anthropic", "claude-sonnet-5-5"],
	["claude-opus-5-5", "anthropic", "claude-opus-5-5"],
	["claude-opus-5-5-low", "anthropic", "claude-opus-5-5"],
	["claude-opus-5-5-medium", "anthropic", "claude-opus-5-5"],
	["claude-opus-5-5-high", "anthropic", "claude-opus-5-5"],
	["gemini-3-7-flash", "google", "gemini-3.7-flash"],
	["gemini-3-1-pro", "google", "gemini-3.1-pro-preview"],
	["claude-sonnet-4-6", "anthropic", "claude-sonnet-4-6"],
	["gpt-oss-120b", "groq", "openai/gpt-oss-120b"],
	["gpt-oss-120b-low", "groq", "openai/gpt-oss-120b"],
	["gpt-oss-120b-medium", "groq", "openai/gpt-oss-120b"],
	["gpt-oss-120b-high", "groq", "openai/gpt-oss-120b"],
] as const)("%s has explicit catalog prices, including cache-write usage", (id, provider, catalogId) => {
	const catalogModel = getModels(provider).find((model) => model.id === catalogId);
	expect(catalogModel).toBeDefined();
	const expectedUsage = {
		...emptyUsage(),
		input: 1_000_000,
		output: 1_000_000,
		cacheRead: 1_000_000,
		cacheWrite: 1_000_000,
		totalTokens: 4_000_000,
	};
	calculateCost(catalogModel!, expectedUsage);
	const usage = emptyUsage();
	toPiUsage(
		{
			input_tokens: 1_000_000,
			output_tokens: 1_000_000,
			cache_read_tokens: 1_000_000,
			cache_write_tokens: 1_000_000,
		},
		usage,
		id,
	);
	expect(usage).toEqual(expectedUsage);
	expect(usage.cost.total).toBeGreaterThan(0);
});

test("normalized Gemini Argon usage reports catalog API-equivalent cost", () => {
	const usage = emptyUsage();
	toPiUsage(
		{ input_tokens: 1_000_000, output_tokens: 1_000_000, cache_read_tokens: 1_000_000 },
		usage,
		"gemini-4-argon",
	);
	expect(usage.cost).toEqual({
		input: 2,
		output: 10,
		cacheRead: 0.1,
		cacheWrite: 0,
		total: 12.1,
		totalFromProvider: false,
	});
	expect(usage.totalTokens).toBe(3_000_000);
});

test("unmapped ids stay unpriced and log once, without guessing from CLI names", () => {
	const events: unknown[][] = [];
	const log = (...args: unknown[]) => events.push(args);
	const usage = emptyUsage();
	toPiUsage({ input_tokens: 1_000_000 }, usage, "gemini-3-6-flash");
	toPiUsage({ output_tokens: 1_000_000 }, usage, "unmapped-cost-test", log);
	toPiUsage({ output_tokens: 2_000_000 }, usage, "unmapped-cost-test", log);
	expect(usage.cost).toEqual(emptyUsage().cost);
	expect(events).toEqual([["usage-unpriced", { modelId: "unmapped-cost-test" }, "warn"]]);
	toPiUsage({ input_tokens: 1_000_000 }, usage, "gemini-3.6-flash", log);
	expect(usage.cost.total).toBe(0);
	expect(events).toHaveLength(2);
});

async function finalUsage(driver: TurnDriver, entry: AgyModelEntry, engine: "stream-json" | "acp", contextWindow?: number) {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-message-cost-"));
	const streamSimple = createStreamSimple({
		entries: [entry],
		driver,
		acpDriver: engine === "acp" ? driver : undefined,
		engine,
		store: new SessionStore(path.join(dir, "sessions.json")),
		roundTrips: new ToolRoundTrips(driver),
	});
	const seenCosts: number[] = [];
	try {
		const stream = streamSimple(
			{ ...toPiModel(entry), ...(contextWindow === undefined ? {} : { contextWindow }) },
			normalizeContext({ messages: [{ role: "user", content: "one two three", timestamp: 0 }] }),
		);
		for await (const event of stream) {
			if (event.type === "text_delta") seenCosts.push(event.partial.usage.cost.total);
			if (event.type === "done") return { usage: event.message.usage, seenCosts };
			if (event.type === "error") throw new Error(event.error.errorMessage);
		}
		throw new Error("missing terminal message");
	} finally {
		await driver.close("shutdown");
		fs.rmSync(dir, { recursive: true, force: true });
	}
}

test("stream-json terminal message has cost from normalized Pi id, not CLI slug", async () => {
	const activities: DriverActivity[] = [
		{
			type: "usage",
			usage: { total_tokens: 3_000, input_tokens: 1_000_000, output_tokens: 1_000_000, cache_read_tokens: 1_000_000 },
		},
		{ type: "text", delta: "priced answer" },
	];
	const driver = {
		run: async () => ({
			id: "cost-turn",
			next: async () => activities.shift() ?? null,
			pushExternal: () => {},
			outcome: Promise.resolve({
				status: "OK",
				response: "priced answer",
				finished: true,
				aborted: false,
			}),
		}),
		close: async () => {},
	} as unknown as TurnDriver;
	const result = await finalUsage(
		driver,
		{ full: "gemini-3.6-flash", id: "gemini-3-6-flash", efforts: ["low", "high"] },
		"stream-json",
		3_500,
	);
	expect(result.usage.input + result.usage.cacheRead).toBe(2_000_000);
	expect(result.usage.cost.total).toBe(4.575);
	expect(result.seenCosts).toEqual([4.575]);
});

test("ACP terminal exact usage replaces live estimates and recomputes every cost component", async () => {
	const driver = new AcpDriver({
		bin: process.execPath,
		binArgs: [fileURLToPath(new URL("./helpers/fake-acp-server.mjs", import.meta.url))],
		extraEnv: { ACP_FAKE_SCENARIO: "exact-usage" },
		usageEstimate: "estimate",
		log: () => {},
	});
	const result = await finalUsage(
		driver,
		{ full: "claude-sonnet-4-6", id: "claude-sonnet-4-6" },
		"acp",
		3500,
	);
	// Three prompt + two response word estimates were priced before text emission.
	expect(result.seenCosts[0]).toBeCloseTo(0.000039, 12);
	expect(result.usage).toMatchObject({
		input: 1000,
		output: 2000,
		cacheRead: 3000,
		cacheWrite: 4000,
		totalTokens: 10000,
	});
	expect(result.usage.cost.input).toBeCloseTo(0.003, 12);
	expect(result.usage.cost.output).toBeCloseTo(0.03, 12);
	expect(result.usage.cost.cacheRead).toBeCloseTo(0.0009, 12);
	expect(result.usage.cost.cacheWrite).toBeCloseTo(0.015, 12);
	expect(result.usage.cost.total).toBeCloseTo(0.0489, 12);
});


test.each([
	[3500, 375, 1125, 3500], // occupancy exactly at context-window boundary
	[3001, 250, 751, 3001], // rounding remainder assigned to cache reads
	[2000, 500, 1500, 2000], // output already accounts for occupancy
	[3501, 1000, 3000, 3501], // genuine overflow
	[0, 1000, 3000, 10000], // invalid occupancy
	[-1, 1000, 3000, 10000],
	[NaN, 1000, 3000, 10000],
])("ACP occupancy %s sets context totalTokens and adjusts overflow components only when proven to fit", async (used, input, cacheRead, totalTokens) => {
	const driver = new AcpDriver({
		bin: process.execPath,
		binArgs: [fileURLToPath(new URL("./helpers/fake-acp-server.mjs", import.meta.url))],
		extraEnv: { ACP_FAKE_SCENARIO: "exact-usage-with-occupancy", ACP_FAKE_USED: String(used) },
		log: () => {},
	});
	const { usage } = await finalUsage(driver, { full: "claude-sonnet-4-6", id: "claude-sonnet-4-6" }, "acp", 3500);
	expect(usage).toMatchObject({ input, cacheRead, output: 2000, cacheWrite: 4000, totalTokens });
	expect(usage.cost.total).toBeCloseTo(0.0489, 12);
});

test("ACP multi-step aggregate usage reports real context occupancy so Pi does not compact every turn", () => {
	// Reproduces real session failure: ~100 internal tool calls accumulate 45.6M
	// aggregate billing tokens while actual context occupancy is 69,257 (~6.9% of 1M).
	const usage = emptyUsage();
	toPiUsage(
		{
			input_tokens: 1_062_704,
			output_tokens: 212_674,
			cache_read_tokens: 44_392_802,
			cache_write_tokens: 0,
			total_tokens: 69_257,
		},
		usage,
		"gemini-4-neon-xhigh",
		undefined,
		1_000_000,
		69_257,
		true,
	);
	expect(usage.totalTokens).toBe(69_257);
	expect(usage.input + usage.cacheRead).toBe(69_257);
	expect(usage.cost.total).toBeCloseTo(13.0371423, 6);
	expect(calculateContextTokens(usage)).toBe(69_257);
	expect(shouldCompact(calculateContextTokens(usage), 1_000_000, { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 })).toBe(false);
	expect(isContextOverflow({
		role: "assistant",
		content: [],
		api: "agy-bridge" as any,
		provider: "antigravity",
		model: "gemini-4-neon-xhigh",
		usage,
		stopReason: "stop",
		timestamp: 0,
	}, 1_000_000)).toBe(false);
});

test("ACP medium multi-step turn below contextWindow still uses observed occupancy for totalTokens", () => {
	// Raw history (990K) <= 1M contextWindow so overflow clamp does not run,
	// yet raw sum (995K) would exceed 1M - 16,384 reserveTokens and falsely compact!
	const usage = emptyUsage();
	toPiUsage(
		{
			input_tokens: 100_000,
			output_tokens: 5_000,
			cache_read_tokens: 890_000,
			total_tokens: 110_000,
		},
		usage,
		"gemini-4-neon-xhigh",
		undefined,
		1_000_000,
		110_000,
		true,
	);
	expect(usage.totalTokens).toBe(110_000);
	expect(usage.input).toBe(100_000);
	expect(usage.cacheRead).toBe(890_000);
	expect(shouldCompact(calculateContextTokens(usage), 1_000_000, { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 })).toBe(false);
});

test("ACP derived context total (no usage_update) prevents phantom compaction and overflow", () => {
	const usage = emptyUsage();
	toPiUsage(
		{
			input_tokens: 20_000,
			output_tokens: 2_000,
			cache_read_tokens: 1_100_000,
			total_tokens: 122_000,
		},
		usage,
		"gemini-4-neon-xhigh",
		undefined,
		1_000_000,
		undefined,
		true,
	);
	expect(usage.totalTokens).toBe(122_000);
	expect(usage.input + usage.cacheRead).toBe(120_000);
	expect(shouldCompact(calculateContextTokens(usage), 1_000_000, { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 })).toBe(false);
});

test("ACP live usage_update without billing counters still populates totalTokens", () => {
	const usage = emptyUsage();
	toPiUsage({ total_tokens: 42_000 }, usage, "gemini-4-neon-xhigh", undefined, 1_000_000, 42_000, true);
	expect(usage.totalTokens).toBe(42_000);
	expect(usage.input).toBe(0);
	expect(usage.output).toBe(0);
	expect(usage.cost.total).toBe(0);
});

test.each(["occupancy-park", "occupancy-park-text"])("ACP %s retains occupancy and raw billing at a park before final usage", async scenario => {
	const entry = { full: "claude-sonnet-4-6", id: "claude-sonnet-4-6" };
	let occupancy = false;
	const driver = new AcpDriver({ bin: process.execPath,
		binArgs: [fileURLToPath(new URL("./helpers/fake-acp-server.mjs", import.meta.url))],
		extraEnv: { ACP_FAKE_SCENARIO: scenario }, log: () => {} });
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-occupancy-park-"));
	const rt = new ToolRoundTrips(driver);
	// Observe the driver activity before submitting the synthetic park, not an arbitrary delay.
	const run = driver.run.bind(driver);
	vi.spyOn(driver, "run").mockImplementation(async request => {
		const handle = await run(request);
		return { ...handle, next: async () => {
			const event = await handle.next();
			if (scenario.endsWith("text") ? event?.type === "text" : event?.type === "usage" && event.usage.total_tokens === 40) occupancy = true;
			return event;
		} };
	});
	const simple = createStreamSimple({ entries: [entry], acpDriver: driver, engine: "acp", store: new SessionStore(path.join(dir, "sessions.json")), roundTrips: rt });
	try {
		const stream = simple({ ...toPiModel(entry), contextWindow: 100 }, normalizeContext({ messages: [{ role: "user", content: "word ".repeat(300).trim(), timestamp: 0 }] }));
		await vi.waitFor(() => expect(occupancy).toBe(true));
		void rt.onToolCall("park", "read", {}, new AbortController().signal).catch(() => {});
		const answer = await stream.result();
		expect(answer.stopReason).toBe("toolUse");
		expect(answer.usage.input + answer.usage.cacheRead).toBe(scenario.endsWith("text") ? 39 : 40);
		expect(answer.usage.totalTokens).toBe(40);
		expect(answer.usage.cost.input).toBeCloseTo(0.0009, 12);
	} finally { rt.failAll("fixture cleanup"); await driver.close("shutdown"); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("ACP re-entered parked turn does not re-bill estimatedInputTokens or prior output", async () => {
	const entry = { full: "claude-sonnet-4-6", id: "claude-sonnet-4-6" };
	let sawP1 = false;
	const driver = new AcpDriver({
		bin: process.execPath,
		binArgs: [fileURLToPath(new URL("./helpers/fake-acp-server.mjs", import.meta.url))],
		extraEnv: { ACP_FAKE_SCENARIO: "park" },
		usageEstimate: "estimate",
		log: () => {},
	});
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-park-reentry-usage-"));
	const rt = new ToolRoundTrips(driver);
	const run = driver.run.bind(driver);
	vi.spyOn(driver, "run").mockImplementation(async (request) => {
		const handle = await run(request);
		return {
			...handle,
			next: async () => {
				const event = await handle.next();
				if (event?.type === "text" && event.delta === "P1") sawP1 = true;
				return event;
			},
		};
	});
	const simple = createStreamSimple({
		entries: [entry],
		acpDriver: driver,
		engine: "acp",
		store: new SessionStore(path.join(dir, "sessions.json")),
		roundTrips: rt,
	});
	const piModel = toPiModel(entry);
	try {
		const firstStream = simple(
			piModel,
			normalizeContext({ messages: [{ role: "user", content: "word ".repeat(50).trim(), timestamp: 0 }] }),
			{ cwd: dir } as any,
		);
		await vi.waitFor(() => expect(sawP1).toBe(true));
		const toolPromise = rt.onToolCall("park-1", "read", {}, new AbortController().signal);
		const first = await firstStream.result();
		expect(first.stopReason).toBe("toolUse");
		expect(first.usage.input).toBe(50);
		expect(first.usage.output).toBe(1);

		const secondStream = simple(
			piModel,
			normalizeContext({
				messages: [
					{ role: "user", content: "word ".repeat(50).trim(), timestamp: 0 },
					first,
					{ role: "toolResult", toolCallId: "park-1", toolName: "read", content: [{ type: "text", text: "ok" }], isError: false, timestamp: 1 },
				],
			}),
			{ cwd: dir } as any,
		);
		const [second] = await Promise.all([secondStream.result(), toolPromise]);
		expect(second.stopReason).toBe("stop");
		expect(second.usage.input).toBe(0);
		expect(second.usage.output).toBe(1);
	} finally {
		rt.failAll("fixture cleanup");
		await driver.close("shutdown");
		fs.rmSync(dir, { recursive: true, force: true });
	}
}, 15_000);
