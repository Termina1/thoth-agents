import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { gateGroupKey, stageGateHooks } from "../src/approval-hook.js";
import { bridgedPiTools, partitionBridgeTools, type BridgeToolInfo } from "../src/bridge-catalog.js";
import { loadConfig, saveConfig } from "../src/config.js";
import {
	buildPiToolsRedirects,
	piToolsGuardGroupKey,
	piToolsGuardHookScriptSource,
	piToolsGuardMatcher,
	removePiToolsGuardHooks,
	stagePiToolsGuardHooks,
} from "../src/pi-tools-guard.js";
import { runCommandGuardGroupKey, stageRunCommandGuardHooks } from "../src/run-command-guard.js";
import { consumeActivity, readAcpSearchWebOutput, ToolRoundTrips, WrapperReplay } from "../src/provider.js";
import { TurnDiffContext } from "../src/diff-render.js";
import { mapUpdate } from "../src/acp/events.js";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";

function runHookScript(source: string, stdinJson: unknown): Promise<{ code: number; stdout: string }> {
	return new Promise((resolve, reject) => {
		const child = execFile(process.execPath, ["--input-type=module", "-e", source], (err, stdout) => {
			if (err && typeof (err as NodeJS.ErrnoException).code !== "number") {
				reject(err);
				return;
			}
			resolve({ code: err ? Number((err as { code?: number }).code ?? 1) : 0, stdout });
		});
		child.stdin?.end(JSON.stringify(stdinJson));
	});
}

describe("pi-tools-guard", () => {
	const allTools = [
		{ name: "read" },
		{ name: "edit" },
		{ name: "write" },
		{ name: "bash" },
		{ name: "grep" },
		{ name: "find" },
		{ name: "ls" },
		{ name: "web_search_brave" },
	];

	it("returns empty redirects when disabled or bridgeTools is none", () => {
		expect(
			buildPiToolsRedirects({
				enabled: false,
				bridgeTools: "all",
				allTools,
				activeTools: allTools.map((t) => t.name),
				hiddenTools: new Set(),
				serverName: "pi-agy-12345678",
			}),
		).toEqual({});
		expect(
			buildPiToolsRedirects({
				enabled: true,
				bridgeTools: "none",
				allTools,
				activeTools: allTools.map((t) => t.name),
				hiddenTools: new Set(),
				serverName: "pi-agy-12345678",
			}),
		).toEqual({});
	});

	it("maps active non-hidden Pi tools to native Antigravity tools and respects excludeRunCommand", () => {
		const redirects = buildPiToolsRedirects({
			enabled: true,
			bridgeTools: "all",
			allTools,
			activeTools: ["read", "edit", "write", "bash", "web_search_brave"],
			hiddenTools: new Set(["write"]),
			serverName: "pi-agy-12345678",
			excludeRunCommand: true,
		});
		expect(redirects.read_file).toContain("pi-agy-12345678/read");
		expect(redirects.view_file).toContain("mcp_pi-agy-12345678_read");
		expect(redirects.edit_file).toContain("pi-agy-12345678/edit");
		// native search_web stays allowed
		expect(redirects.search_web).toBeUndefined();
		// write is hidden -> write_file not guarded
		expect(redirects.write_file).toBeUndefined();
		// run_command excluded because runCommandGuard owns it
		expect(redirects.run_command).toBeUndefined();
		// grep/find/ls inactive -> not guarded
		expect(redirects.grep_search).toBeUndefined();
	});

	it("guards run_command when excludeRunCommand is false (e.g. TUI mode)", () => {
		const redirects = buildPiToolsRedirects({
			enabled: true,
			bridgeTools: "all",
			allTools,
			activeTools: ["bash"],
			hiddenTools: new Set(),
			serverName: "pi-agy-12345678",
			excludeRunCommand: false,
		});
		expect(redirects.run_command).toContain("pi-agy-12345678/bash");
	});

	it("hook script denies exact guarded native tools and allows MCP / unguarded tools", async () => {
		const redirects = buildPiToolsRedirects({
			enabled: true,
			bridgeTools: "all",
			allTools,
			activeTools: ["read", "edit"],
			hiddenTools: new Set(),
			serverName: "pi-agy-deadbeef",
		});
		const script = piToolsGuardHookScriptSource(redirects);

		const denied = await runHookScript(script, { toolCall: { name: "read_file", args: { Path: "/etc/hosts" } } });
		expect(denied.code).toBe(0);
		expect(JSON.parse(denied.stdout)).toEqual({
			decision: "deny",
			reason: redirects.read_file,
		});

		// Substring-similar or MCP tool must NEVER be denied
		const allowed = await runHookScript(script, { toolCall: { name: "mcp_pi-agy-deadbeef_read", args: {} } });
		expect(allowed.code).toBe(0);
		expect(JSON.parse(allowed.stdout)).toEqual({ decision: "allow" });
	});

	it("coexists cleanly in hooks.json with approval gate and run_command guard", () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-tools-guard-"));
		try {
			const redirects = { read_file: "use read", edit_file: "use edit" };
			stageGateHooks(dir, { port: 1234, token: "t", scriptPath: "/tmp/gate.mjs", parkBudgetMs: 60_000 });
			stageRunCommandGuardHooks(dir, "/tmp/rc.mjs");
			stagePiToolsGuardHooks(dir, "/tmp/ptg.mjs", redirects);

			const hooksFile = path.join(dir, ".agents", "hooks.json");
			const parsed = JSON.parse(fs.readFileSync(hooksFile, "utf8")) as Record<string, unknown>;
			expect(Object.keys(parsed).sort()).toEqual(
				[gateGroupKey(), runCommandGuardGroupKey(), piToolsGuardGroupKey()].sort(),
			);
			const group = parsed[piToolsGuardGroupKey()] as { PreToolUse: Array<{ matcher: string }> };
			expect(group.PreToolUse[0].matcher).toBe(piToolsGuardMatcher(redirects));

			removePiToolsGuardHooks(dir);
			const after = JSON.parse(fs.readFileSync(hooksFile, "utf8")) as Record<string, unknown>;
			expect(Object.keys(after).sort()).toEqual([gateGroupKey(), runCommandGuardGroupKey()].sort());
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	it("exposes all active non-hidden Pi builtins in direct when includeBuiltins is true", () => {
		const catalog: BridgeToolInfo[] = [
			{ name: "read", sourceInfo: { source: "builtin" } },
			{ name: "edit", sourceInfo: { source: "builtin" } },
			{ name: "write", sourceInfo: { source: "builtin" } },
			{ name: "bash", sourceInfo: { source: "builtin" } },
			{ name: "grep", sourceInfo: { source: "builtin" } },
			{ name: "custom_ext", sourceInfo: { source: "extension" } },
		];
		const bridged = bridgedPiTools(catalog, ["read", "edit", "write", "bash", "custom_ext"], "all", new Set(["write"]), false, true);
		const { direct, proxied } = partitionBridgeTools(bridged);
		expect(direct.map((t) => t.name)).toEqual(["read", "edit", "bash"]);
		expect(proxied.map((t) => t.name)).toEqual(["custom_ext"]);
	});

	it("exposes codemode directly in direct tools and hides other tools when codemodeOnly is true", () => {
		const catalog: BridgeToolInfo[] = [
			{ name: "read", sourceInfo: { source: "builtin" } },
			{ name: "bash", sourceInfo: { source: "builtin" } },
			{ name: "codemode", sourceInfo: { source: "extension" } },
			{ name: "custom_ext", sourceInfo: { source: "extension" } },
		];
		const active = ["read", "bash", "codemode", "custom_ext"];
		// mode "on": codemode exposed directly alongside builtins + proxied extensions
		const normal = partitionBridgeTools(bridgedPiTools(catalog, active, "all", new Set(), false, true, false));
		expect(normal.direct.map((t) => t.name)).toEqual(["read", "bash", "codemode"]);
		expect(normal.proxied.map((t) => t.name)).toEqual(["custom_ext"]);

		// mode "only": ONLY codemode exposed
		const only = partitionBridgeTools(bridgedPiTools(catalog, active, "all", new Set(), false, true, true));
		expect(only.direct.map((t) => t.name)).toEqual(["codemode"]);
		expect(only.proxied).toEqual([]);
	});

	it("redirects native tools to codemode when codemodeOnly is true", () => {
		const redirects = buildPiToolsRedirects({
			enabled: true,
			bridgeTools: "all",
			allTools: [...allTools, { name: "codemode" }],
			activeTools: ["read", "edit", "codemode"],
			hiddenTools: new Set(),
			serverName: "pi-agy-12345678",
			codemodeOnly: true,
		});
		expect(redirects.read_file).toContain("pi-agy-12345678/codemode");
		expect(redirects.read_file).toContain("tools.read");
		expect(redirects.edit_file).toContain("tools.edit");
	});

	it("replays ACP native search_web through the display-only antigravity tool with query/domain and output", () => {
		const stream = createAssistantMessageEventStream();
		const partial = {
			role: "assistant" as const,
			content: [] as any[],
			api: "agy-bridge" as const,
			provider: "antigravity" as const,
			model: "gemini-4-neon",
			usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			stopReason: "stop" as const,
			timestamp: Date.now(),
		};
		const blocks = { partial, textIdx: null, thinkingIdx: null, started: true };
		const replay = new WrapperReplay();
		const roundTrips = new ToolRoundTrips({} as any);
		const nativeEvents: unknown[] = [];
		const feats = {
			engine: "acp" as const,
			replay,
			roundTrips,
			nativeActive: (n: string) => n === "antigravity",
			onNativeEvent: (ev: unknown) => nativeEvents.push(ev),
		};

		const startOutcome = consumeActivity(
			stream,
			blocks,
			{ type: "tool_start", name: "search_web", args: { query: "pi codemode", domain: "github.com" } },
			new TurnDiffContext({} as any),
			"/tmp",
			feats,
		);
		expect(startOutcome).toBe("continue");
		expect(nativeEvents).toHaveLength(0);

		const doneOutcome = consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", name: "search_web", args: { query: "pi codemode", domain: "github.com" }, output: "Result summary [1]" },
			new TurnDiffContext({} as any),
			"/tmp",
			feats,
		);
		expect(doneOutcome).toBe("parked");
		expect(nativeEvents).toHaveLength(0);
		expect(partial.content).toHaveLength(1);
		const call = partial.content[0] as { type: string; name: string; arguments: Record<string, unknown> };
		expect(call.type).toBe("toolCall");
		expect(call.name).toBe("antigravity");
		expect(call.arguments.tool).toBe("search_web");
		expect(call.arguments.query).toBe("pi codemode");
		expect(call.arguments.domain).toBe("github.com");
		expect(replay.take(String(call.arguments.key))).toBe("Result summary [1]");
	});

	it("extracts text from structured ACP rawOutput (e.g. search_web { output })", () => {
		const mapped = mapUpdate({
			sessionUpdate: "tool_call_update",
			toolCallId: "tc-1",
			status: "completed",
			rawOutput: { output: "The search for Node.js returned Node 26 LTS." },
		});
		expect(mapped).toEqual({
			kind: "tool_done",
			toolCallId: "tc-1",
			output: "The search for Node.js returned Node 26 LTS.",
		});
	});

	it("reads search_web summary and sources from transcript_full.jsonl tail", () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-transcript-"));
		const file = path.join(dir, "transcript_full.jsonl");
		try {
			const lines = [
				JSON.stringify({ step_index: 1, type: "PLANNER_RESPONSE", tool_calls: [{ name: "search_web", args: { query: "Rust 2026" } }] }),
				JSON.stringify({
					step_index: 2,
					type: "GENERIC",
					content:
						'Created At: 2026-12-16T14:15:37+01:00\nCompleted At: 2026-12-16T14:15:39+01:00\nThe search for "Rust 2026" returned the following summary:\nRust 1.100.1 is latest.\n\nSources:\n[1] [rust-lang.org](https://rust-lang.org)',
				}),
			];
			fs.writeFileSync(file, lines.join("\n") + "\n");
			const out = readAcpSearchWebOutput("conv-1", "Rust 2026", file);
			expect(out).toContain("Rust 1.100.1 is latest.");
			expect(out).toContain("https://rust-lang.org");
			expect(out).not.toContain("Created At:");
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	it("round-trips piToolsOnly in config.json", () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-tools-cfg-"));
		const cfgPath = path.join(dir, "config.json");
		try {
			expect(loadConfig(cfgPath).piToolsOnly).toBe(false);
			saveConfig({ piToolsOnly: true }, cfgPath);
			expect(loadConfig(cfgPath).piToolsOnly).toBe(true);
			saveConfig({ piToolsOnly: false }, cfgPath);
			expect(loadConfig(cfgPath).piToolsOnly).toBe(false);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
});
