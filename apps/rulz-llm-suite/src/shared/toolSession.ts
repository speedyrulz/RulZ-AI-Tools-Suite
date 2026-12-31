// Which tools a chat or an unattended session offers, and what the built-in loader tools do. Pure
// functions over the connected servers and a few settings, so the chat store (window) and the
// practice sessions (main process) behave the same.
import { CLONE_FILE_TOOLS, PRACTICE_HIDDEN_TOOLS, SKILL_TOOL, TRIAGE_TOOL } from './re'
import { WEB_TOOLS } from './web'
import { RUN_PYTHON_TOOL } from './python'
import { describedToolsText, META_LOAD, META_SEARCH, resolveTool, searchTools, toolDefinition, toolTokens } from './tools'
import type { FileToolScope, McpServerStatus, McpToolInfo, ToolCall, ToolMode, ToolRequest, ToolResult } from './types'

/** The settings the tool choice reads. */
export interface ToolSettings {
  /** The web tools' switch (absent = off). */
  web?: { enabled: boolean }
  /** The Python tool's switch (absent = off). */
  python?: { enabled: boolean }
  toolsEnabled: boolean
  toolMode: ToolMode
  toolBudgetTokens: number
  disabledTools: string[]
  re: { toolBudgetTokens: number }
}

/** Tool options of a session: RE sessions have tools on even when chats have them off, with the RE budget. */
export interface ToolOptions {
  re?: boolean
  /** Clone sessions: where the write/read file tools may work. */
  files?: FileToolScope
  /** Practice sessions (attended or batch): no read_pdf. */
  practice?: boolean
  /** RE sessions with skills on: the skill tool. */
  skills?: boolean
  /** RE sessions with function triage on: the ranking tool. */
  triage?: boolean
}

/**
 * Connected, switched-on tools. The write/read file tools are included only for clone sessions, read_pdf never in practice
 * sessions, load_skill only when skills are on, rank_functions only when function triage is on.
 */
export function availableToolsOf(
  servers: McpServerStatus[],
  settings: (Pick<ToolSettings, 'disabledTools'> & { web?: { enabled: boolean }; python?: { enabled: boolean } }) | null | undefined,
  opts: { clone?: boolean; practice?: boolean; skills?: boolean; triage?: boolean } = {}
): McpToolInfo[] {
  const disabled = new Set(settings?.disabledTools ?? [])
  // The web tools exist only once switched on in Settings.
  if (!settings?.web?.enabled) for (const n of WEB_TOOLS) disabled.add(n)
  // So does the Python tool.
  if (!settings?.python?.enabled) disabled.add(RUN_PYTHON_TOOL)
  if (!opts.clone) for (const n of CLONE_FILE_TOOLS) disabled.add(n)
  if (opts.practice) for (const n of PRACTICE_HIDDEN_TOOLS) disabled.add(n)
  if (!opts.skills) disabled.add(SKILL_TOOL)
  if (!opts.triage) disabled.add(TRIAGE_TOOL)
  return servers
    .filter((s) => s.state === 'connected')
    .flatMap((s) => s.tools)
    .filter((t) => !disabled.has(t.qualifiedName))
}

/** Tokens the named tools take (looked up in every server's tools, connected or not). */
export function tokensOfNames(servers: McpServerStatus[], names: string[]): number {
  return names.reduce((sum, n) => {
    for (const s of servers) {
      const t = s.tools.find((x) => x.qualifiedName === n)
      if (t) return sum + toolTokens(t)
    }
    return sum
  }, 0)
}

/** Token budget for loaded tool descriptions. */
export function toolBudgetOf(settings: Pick<ToolSettings, 'toolBudgetTokens' | 're'> | null | undefined, opts: ToolOptions = {}): number {
  return (opts.re ? settings?.re.toolBudgetTokens : settings?.toolBudgetTokens) ?? 6000
}

/** 'all' or 'dynamic' after resolving 'auto' against the budget; null when tools are off or none exist. */
export function effectiveToolModeOf(servers: McpServerStatus[], settings: ToolSettings | null | undefined, opts: ToolOptions = {}): 'all' | 'dynamic' | null {
  const s = settings
  if (!s || (!s.toolsEnabled && !opts.re)) return null
  const tools = availableToolsOf(servers, s, { clone: !!opts.files, practice: opts.practice, skills: opts.skills, triage: opts.triage })
  if (!tools.length) return null
  if (s.toolMode !== 'auto') return s.toolMode
  return tools.reduce((sum, t) => sum + toolTokens(t), 0) > toolBudgetOf(s, opts) ? 'dynamic' : 'all'
}

/**
 * Tokens of the model's context left for the chat itself, after the tool descriptions and the reply: what decides when old
 * tool results are shortened. With on-demand loading the whole budget counts, whatever is loaded, so the size stays the
 * same through a turn. Undefined when the context is not known.
 */
export function chatRoomOf(
  servers: McpServerStatus[],
  settings: ToolSettings | null | undefined,
  contextLength: number | null | undefined,
  maxTokens: number | null | undefined,
  opts: ToolOptions = {}
): number | undefined {
  if (!contextLength) return undefined
  const mode = effectiveToolModeOf(servers, settings, opts)
  const tools = !mode
    ? 0
    : mode === 'dynamic'
      ? toolBudgetOf(settings, opts)
      : availableToolsOf(servers, settings, { clone: !!opts.files, practice: opts.practice, skills: opts.skills, triage: opts.triage }).reduce((sum, t) => sum + toolTokens(t), 0)
  // The chat service keeps the same room for the reply.
  const reply = Math.min(maxTokens ?? Math.min(2048, contextLength / 4), contextLength / 3)
  return Math.floor(Math.max(contextLength - tools - reply, contextLength / 5))
}

/** The tool selection to send with a chat request. */
export function toolRequestOf(
  servers: McpServerStatus[],
  settings: ToolSettings | null | undefined,
  activeTools: string[] | undefined,
  opts: ToolOptions = {}
): ToolRequest | undefined {
  const mode = effectiveToolModeOf(servers, settings, opts)
  if (!mode) return undefined
  const available = new Set(availableToolsOf(servers, settings, { clone: !!opts.files, practice: opts.practice, skills: opts.skills, triage: opts.triage }).map((t) => t.qualifiedName))
  return {
    mode,
    active: mode === 'dynamic' ? (activeTools ?? []).filter((n) => available.has(n)) : [],
    ...(mode === 'dynamic' ? { budget: toolBudgetOf(settings, opts) } : {}),
    ...(opts.files ? { files: opts.files } : {}),
    ...(opts.practice ? { practice: true } : {}),
    ...(opts.skills ? { skills: true } : {}),
    ...(opts.triage ? { triage: true } : {})
  }
}

/**
 * Marks tools as loaded and most recently used (last in the list), then evicts the least recently used
 * while the list is over `budget`. Never evicts the tools just loaded.
 */
export function loadToolNames(active: string[], names: string[], budget: number, tokensOf: (names: string[]) => number): { active: string[]; evicted: string[] } {
  const next = [...active.filter((n) => !names.includes(n)), ...names]
  const evicted: string[] = []
  while (next.length > names.length && tokensOf(next) > budget) evicted.push(next.shift()!)
  return { active: next, evicted }
}

/**
 * A tool the model called, marked as used (last in the list). With `described` (models run by llama-server) a tool that is
 * already loaded, or described in the chat, only moves to the end: calling it never unloads a listed one. A tool that was
 * never loaded joins the list at the start, and the least recently used listed tools go while the list is over `budget`.
 * Without it (OpenRouter) this is loadToolNames.
 */
export function useToolName(active: string[], name: string, described: ReadonlySet<string> | null, budget: number, tokensOf: (names: string[]) => number): string[] {
  if (!described) return loadToolNames(active, [name], budget, tokensOf).active
  const next = [...active.filter((n) => n !== name), name]
  if (active.includes(name) || described.has(name)) return next
  // Only the tools in the list at the start count against the budget.
  const listed = (): string[] => next.filter((n) => !described.has(n))
  while (listed().length > 1 && tokensOf(listed()) > budget) next.splice(next.findIndex((n) => !described.has(n)), 1)
  return next
}

/** Tool names from a list, or from text such as "a, b" or "['a', 'b']" that some models send. */
export function toolNameList(value: unknown): string[] {
  const raw = Array.isArray(value) ? value.map(String) : typeof value === 'string' ? value.split(/[\s,;]+/) : []
  return raw.map((n) => n.replace(/^[\s[\]'"`]+|[\s[\]'"`]+$/g, '')).filter(Boolean)
}

/**
 * Runs one of the built-in loader tools (search, load, unload). They change the loaded-tools list only, so they
 * need no approval. Returns the result and the loaded-tools list as it is afterwards.
 *
 * With `describe` (every model that is not an OpenRouter one), a load puts the definitions of the tools that are new to
 * the chat into its result, so the list at the start of the prompt does not change and llama-server keeps its cache.
 * `described` are the tools already described in the chat. Loading then never unloads anything: the tool budget covers
 * only the tools in the list at the start.
 */
export function runLoaderTool(
  call: Pick<ToolCall, 'name' | 'arguments'>,
  tools: McpToolInfo[],
  active: string[],
  budget: number,
  tokensOf: (names: string[]) => number,
  describe?: { described: ReadonlySet<string> }
): { result: ToolResult; active: string[] } {
  let args: { query?: string; limit?: number; names?: unknown } = {}
  try {
    const parsed: unknown = call.arguments.trim() ? JSON.parse(call.arguments) : {}
    // `null` (or a bare number) parses too; treat it as no arguments rather than throw on it.
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) args = parsed
  } catch {
    return { result: { text: `The arguments were not valid JSON: ${call.arguments}`, isError: true }, active }
  }
  const loaded = new Set(active)
  if (call.name === META_SEARCH) {
    const hits = searchTools(tools, String(args.query ?? ''), Number(args.limit) || 10)
    if (!hits.length) return { result: { text: `No tools match "${args.query ?? ''}".`, isError: false }, active }
    return {
      result: {
        text: hits
          .map((h) => `- ${h.name} (${h.server})${loaded.has(resolveTool(tools, `${h.server}__${h.name}`)?.qualifiedName ?? '') ? ' [loaded]' : ''}: ${h.summary}`)
          .join('\n'),
        isError: false
      },
      active
    }
  }
  const names = toolNameList(args.names)
  if (!names.length) {
    return {
      result: {
        text: 'No tool names arrived: "names" was empty. Pass a JSON list with double quotes, for example ["analyze_javascript_application"].',
        isError: true
      },
      active
    }
  }
  const resolved = names.map((n) => ({ n, t: resolveTool(tools, n) }))
  const unknown = resolved
    .filter((r) => !r.t)
    .map((r) => {
      const guess = searchTools(tools, r.n, 3).map((h) => h.name)
      return guess.length ? `${r.n} (did you mean ${guess.join(', ')}?)` : r.n
    })
  const found = [...new Set(resolved.flatMap((r) => (r.t ? [r.t.qualifiedName] : [])))]
  const lines: string[] = []
  let next = active
  if (call.name === META_LOAD) {
    if (found.length && describe) {
      next = [...active.filter((n) => !found.includes(n)), ...found]
      const already = found.filter((n) => loaded.has(n) || describe.described.has(n))
      const fresh = found.filter((n) => !already.includes(n))
      if (!fresh.length) {
        const many = found.length > 1
        lines.push(`${found.join(', ')} ${many ? 'are' : 'is'} already loaded. Call ${many ? 'them' : 'it'} directly by name.`)
      } else {
        const defs = fresh.flatMap((n) => {
          const t = resolveTool(tools, n)
          return t ? [toolDefinition(t)] : []
        })
        lines.push(`Loaded: ${fresh.join(', ')}. Call them directly by name from now on, like the tools listed at the start; do not load them again.`)
        lines.push(describedToolsText(defs))
        if (already.length) lines.push(`Already loaded: ${already.join(', ')}.`)
      }
    } else if (found.length) {
      const r = loadToolNames(active, found, budget, tokensOf)
      next = r.active
      lines.push(`Loaded: ${found.join(', ')}. You can call them in your next step.`)
      if (r.evicted.length) lines.push(`Unloaded to stay within the tool budget (least recently used): ${r.evicted.join(', ')}.`)
    }
  } else if (found.length) {
    next = active.filter((n) => !found.includes(n))
    lines.push(`Unloaded: ${found.join(', ')}.`)
  }
  if (unknown.length) lines.push(`Unknown tools: ${unknown.join('; ')}.`)
  return { result: { text: lines.join('\n'), isError: found.length === 0 }, active: next }
}
