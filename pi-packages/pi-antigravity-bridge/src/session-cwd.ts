import type { BuildSystemPromptOptions } from "@earendil-works/pi-coding-agent";
import type { CompactionCheckpoint } from "./sessions.js";

// Process-wide registries shared via Symbol.for across module reloads and
// worktree-loaded extension copies (lesson from pi-claude-bridge). Each entry
// is keyed by Pi session ID or assembled system prompt so concurrent parent
// and subagent sessions never clobber each other's metadata.

const SESSION_CWDS_KEY = Symbol.for("pi-antigravity-bridge:sessionCwds");
const SUMMARY_SESSIONS_KEY = Symbol.for("pi-antigravity-bridge:summarySessions");
const SESSION_MODES_KEY = Symbol.for("pi-antigravity-bridge:sessionModes");
const PROMPT_CAPTURES_KEY = Symbol.for("pi-antigravity-bridge:promptCaptures");
const REWRITE_HOOKS_KEY = Symbol.for("pi-antigravity-bridge:rewriteHooks");

const MAX_PROMPT_CAPTURES = 256;

interface PromptCaptureStore {
	byPrompt: Map<string, BuildSystemPromptOptions>;
	bySession: Map<string, BuildSystemPromptOptions>;
}

export interface SessionRewriteEvent {
	readonly sessionId: string;
	readonly cwd: string;
	readonly reason: "compaction" | "tree";
	readonly checkpoint?: CompactionCheckpoint;
}

export type SessionRewriteHook = (event: SessionRewriteEvent) => void;

function globalSlot<T>(key: symbol, init: () => T): T {
	const g = globalThis as Record<symbol, unknown>;
	if (g[key] === undefined) g[key] = init();
	return g[key] as T;
}

function sessionCwds(): Map<string, string> {
	return globalSlot(SESSION_CWDS_KEY, () => new Map<string, string>());
}

function summarySessions(): WeakMap<AbortSignal, string> {
	return globalSlot(SUMMARY_SESSIONS_KEY, () => new WeakMap<AbortSignal, string>());
}

function sessionModes(): Map<string, string> {
	return globalSlot(SESSION_MODES_KEY, () => new Map<string, string>());
}

function promptCaptures(): PromptCaptureStore {
	return globalSlot(PROMPT_CAPTURES_KEY, () => ({
		byPrompt: new Map<string, BuildSystemPromptOptions>(),
		bySession: new Map<string, BuildSystemPromptOptions>(),
	}));
}

function rewriteHooks(): Set<SessionRewriteHook> {
	return globalSlot(REWRITE_HOOKS_KEY, () => new Set<SessionRewriteHook>());
}

export function rememberSessionCwd(sessionId: string | null | undefined, cwd: string | undefined): void {
	if (sessionId && cwd) sessionCwds().set(sessionId, cwd);
}

export function forgetSessionCwd(sessionId: string | null | undefined): void {
	if (sessionId) sessionCwds().delete(sessionId);
}

export function sessionCwdFor(sessionId: string | null | undefined): string {
	return (sessionId ? sessionCwds().get(sessionId) : undefined) ?? process.cwd();
}

export function rememberSummarySession(signal: AbortSignal | undefined, sessionId: string | null | undefined): void {
	if (signal && sessionId) summarySessions().set(signal, sessionId);
}

export function summarySessionFor(signal: AbortSignal | undefined): string | undefined {
	return signal ? summarySessions().get(signal) : undefined;
}

export function rememberSessionMode(sessionId: string | null | undefined, mode: string | undefined): void {
	if (sessionId && mode) sessionModes().set(sessionId, mode);
}

export function forgetSessionMode(sessionId: string | null | undefined): void {
	if (sessionId) sessionModes().delete(sessionId);
}

export function sessionModeFor(sessionId: string | null | undefined, fallback?: string): string | undefined {
	return (sessionId ? sessionModes().get(sessionId) : undefined) ?? fallback;
}

/** Record Pi's structured prompt options keyed by exact assembled prompt (LRU)
 *  and by session ID as a fallback for mid-run prompt updates. */
export function recordPromptCapture(
	assembledPrompt: string | undefined,
	options: BuildSystemPromptOptions | undefined,
	sessionId?: string | null,
): void {
	if (!options) return;
	const store = promptCaptures();
	if (sessionId) store.bySession.set(sessionId, options);
	if (assembledPrompt) {
		store.byPrompt.delete(assembledPrompt);
		store.byPrompt.set(assembledPrompt, options);
		for (const oldest of store.byPrompt.keys()) {
			if (store.byPrompt.size <= MAX_PROMPT_CAPTURES) break;
			store.byPrompt.delete(oldest);
		}
	}
}

export function resolvePromptCapture(
	assembledPrompt: string | undefined,
	sessionId?: string | null,
): BuildSystemPromptOptions | undefined {
	const store = promptCaptures();
	if (assembledPrompt) {
		const exact = store.byPrompt.get(assembledPrompt);
		if (exact) {
			store.byPrompt.delete(assembledPrompt);
			store.byPrompt.set(assembledPrompt, exact);
			return exact;
		}
	}
	return sessionId ? store.bySession.get(sessionId) : undefined;
}

export function forgetPromptSession(sessionId: string | null | undefined): void {
	if (sessionId) promptCaptures().bySession.delete(sessionId);
}

/** Enlist an extension instance to receive cross-instance session rewrites
 *  (compaction / tree navigation). Returns an unsubscribe function for shutdown. */
export function registerRewriteHook(hook: SessionRewriteHook): () => void {
	const hooks = rewriteHooks();
	hooks.add(hook);
	return () => {
		hooks.delete(hook);
	};
}

/** Fan out a session rewrite event to every live extension instance in the process. */
export function fanoutSessionRewrite(event: SessionRewriteEvent): void {
	for (const hook of [...rewriteHooks()]) {
		try {
			hook(event);
		} catch {
			/* best-effort isolation across sibling instances */
		}
	}
}
