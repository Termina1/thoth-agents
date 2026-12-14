import {
	gateGroupKey,
	piToolsGuardGroupKey,
	removeManagedHooksGroup,
	runCommandGuardGroupKey,
	stageManagedHooksGroup,
	writeFileAtomicIfChanged,
	type StageResult,
} from "./approval-hook.js";
import type { BridgeTools } from "./config.js";

export { piToolsGuardGroupKey };

export interface PiToolsGuardInput {
	/** Config setting (piToolsOnly). */
	enabled: boolean;
	/** Bridge tools mode ("none" disables the MCP bridge entirely). */
	bridgeTools: BridgeTools;
	/** All registered Pi tools, active tool names, and session-hidden names. */
	allTools: readonly { name: string }[];
	activeTools: readonly string[];
	hiddenTools: ReadonlySet<string>;
	/** Discovery server name used to format redirect instructions. */
	serverName: string;
	/** When true, run_command is already handled by runCommandGuard. */
	excludeRunCommand?: boolean;
	/** When true and codemode is available, redirect native tools to codemode. */
	codemodeOnly?: boolean;
}

interface NativeToPiRule {
	nativeTools: readonly string[];
	/** First matching active non-hidden Pi tool wins. */
	piTools: readonly string[];
}

const NATIVE_TO_PI_RULES: readonly NativeToPiRule[] = [
	{ nativeTools: ["read_file", "view_file"], piTools: ["read"] },
	{
		nativeTools: ["edit_file", "replace_file_content", "multi_replace_file_content", "sed_file"],
		piTools: ["edit"],
	},
	{ nativeTools: ["write_file", "write_to_file", "create_file"], piTools: ["write"] },
	{ nativeTools: ["list_dir"], piTools: ["ls"] },
	{ nativeTools: ["grep_search"], piTools: ["grep"] },
	{ nativeTools: ["find_by_name"], piTools: ["find"] },
	{ nativeTools: ["run_command"], piTools: ["bash"] },
];

/** Build map of guarded native Antigravity tool name -> model-visible deny reason. */
export function buildPiToolsRedirects(input: PiToolsGuardInput): Record<string, string> {
	if (!input.enabled || input.bridgeTools === "none") return {};
	const registered = new Set(input.allTools.map((t) => t.name));
	const available = new Set(
		input.activeTools.filter((name) => registered.has(name) && !input.hiddenTools.has(name)),
	);
	const redirects: Record<string, string> = {};
	const forceCodemode = Boolean(input.codemodeOnly && available.has("codemode"));
	for (const rule of NATIVE_TO_PI_RULES) {
		const piTool = rule.piTools.find((name) => available.has(name));
		if (!piTool) continue;
		for (const nativeTool of rule.nativeTools) {
			if (input.excludeRunCommand && nativeTool === "run_command") continue;
			redirects[nativeTool] = forceCodemode
				? `Native ${nativeTool} is disabled in codemode-only mode. Use the Pi bridge codemode tool (${input.serverName}/codemode; mcp_${input.serverName}_codemode) calling tools.${piTool}(...) instead.`
				: `Native ${nativeTool} is disabled in piToolsOnly mode. Use the Pi bridge ${piTool} tool (${input.serverName}/${piTool}; mcp_${input.serverName}_${piTool}) instead.`;
		}
	}
	return redirects;
}

/** Regex alternation matching every guarded native tool name. */
export function piToolsGuardMatcher(redirects: Record<string, string>): string {
	return Object.keys(redirects).join("|");
}

/** Source of the PreToolUse guard hook script (Windows & POSIX safe).
 *  Only exact native tool names in `redirects` are denied; anything else
 *  (e.g., an MCP tool whose name happens to contain a guarded substring) is allowed. */
export function piToolsGuardHookScriptSource(redirects: Record<string, string>): string {
	return `// Bridge pi-tools-only guard hook (generated; do not edit).
const REDIRECTS = ${JSON.stringify(redirects)};
let body = "";
process.stdin.setEncoding("utf8");
for await (const chunk of process.stdin) body += chunk;
let name = "";
try {
	name = JSON.parse(body)?.toolCall?.name ?? "";
} catch {
	// Fall through to allow if payload cannot be parsed.
}
if (Object.prototype.hasOwnProperty.call(REDIRECTS, name)) {
	process.stdout.write(JSON.stringify({ decision: "deny", reason: REDIRECTS[name] }) + "\\n");
} else {
	process.stdout.write(JSON.stringify({ decision: "allow" }) + "\\n");
}
`;
}

/** Write or update the pi-tools-only guard hook script atomically with owner-only perms. */
export function writePiToolsGuardHookScript(scriptPath: string, redirects: Record<string, string>): boolean {
	return writeFileAtomicIfChanged(scriptPath, piToolsGuardHookScriptSource(redirects));
}

/** Build the dedicated pi-tools-only PreToolUse hook group. */
export function buildPiToolsGuardGroup(scriptPath: string, redirects: Record<string, string>): Record<string, unknown> {
	return {
		enabled: true,
		PreToolUse: [
			{
				matcher: piToolsGuardMatcher(redirects),
				hooks: [
					{
						type: "command",
						command: `node ${JSON.stringify(scriptPath)}`,
						timeout: 30,
					},
				],
			},
		],
	};
}

/** Stage the pi-tools-only guard group while preserving gate and run_command guard groups. */
export function stagePiToolsGuardHooks(
	dir: string,
	scriptPath: string,
	redirects: Record<string, string>,
): StageResult {
	return stageManagedHooksGroup(
		dir,
		piToolsGuardGroupKey(),
		buildPiToolsGuardGroup(scriptPath, redirects),
		(k) => k === gateGroupKey() || k === runCommandGuardGroupKey(),
	);
}

/** Remove the pi-tools-only guard group while preserving gate and run_command guard groups. */
export function removePiToolsGuardHooks(dir: string): StageResult {
	return removeManagedHooksGroup(dir, piToolsGuardGroupKey(), "no pi-tools guard group");
}
