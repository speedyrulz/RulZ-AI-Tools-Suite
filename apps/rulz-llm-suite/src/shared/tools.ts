// On-demand tool loading: built-in tools that let the model find and load MCP tools itself,
// so only the descriptions it needs take up context.
import type { ChatMessage, McpToolInfo, ToolSearchHit, WireMessage } from './types'

export const META_SEARCH = 'rulz_search_tools'
export const META_LOAD = 'rulz_load_tools'
export const META_UNLOAD = 'rulz_unload_tools'
export const META_TOOLS = new Set([META_SEARCH, META_LOAD, META_UNLOAD])

const namesParam = {
  type: 'object',
  properties: {
    names: { type: 'array', items: { type: 'string' }, description: 'Tool names, e.g. "open_binary" or "rea__open_binary".' }
  },
  required: ['names']
}

export const META_TOOL_DEFS = [
  {
    type: 'function' as const,
    function: {
      name: META_SEARCH,
      description: 'Search the available tools by keyword. Returns matching tool names with one-line descriptions. Load a tool with rulz_load_tools before calling it.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Keywords describing what you need, e.g. "decompile function".' },
          limit: { type: 'integer', description: 'Maximum results (default 10).' }
        },
        required: ['query']
      }
    }
  },
  {
    type: 'function' as const,
    function: {
      name: META_LOAD,
      description: 'Load tools so you can call them in your next step. Load only what the current step needs.',
      parameters: namesParam
    }
  },
  {
    type: 'function' as const,
    function: {
      name: META_UNLOAD,
      description: 'Unload tools you no longer need, to free context.',
      parameters: namesParam
    }
  }
]

/** The OpenAI-style definition of a tool, as it is sent in a request's tools and written in a load result. */
export function toolDefinition(t: Pick<McpToolInfo, 'name' | 'server' | 'qualifiedName' | 'description' | 'inputSchema'>): {
  type: 'function'
  function: { name: string; description: string; parameters: unknown }
} {
  return {
    type: 'function' as const,
    function: {
      name: t.qualifiedName,
      description: t.description ?? `${t.name} (from ${t.server})`,
      parameters: t.inputSchema ?? { type: 'object', properties: {} }
    }
  }
}

const DEFS_OPEN = '<tools>'
const DEFS_CLOSE = '</tools>'

/** The text of a load result that describes tools: the definitions, one JSON line each, between <tools> and </tools>. */
export function describedToolsText(defs: ReturnType<typeof toolDefinition>[]): string {
  return [DEFS_OPEN, ...defs.map((d) => JSON.stringify(d)), DEFS_CLOSE].join('\n')
}

/** Names of the tools a load result describes. Only whole lines between the first <tools> and </tools> count; a line that is not a definition is skipped. */
export function toolsDescribedIn(text: string): string[] {
  const lines = text.split(/\r?\n/)
  const open = lines.findIndex((l) => l.trim() === DEFS_OPEN)
  if (open < 0) return []
  const names: string[] = []
  for (const line of lines.slice(open + 1)) {
    if (line.trim() === DEFS_CLOSE) break
    try {
      const def = JSON.parse(line) as { type?: unknown; function?: { name?: unknown } }
      const name = def && typeof def === 'object' ? def.function?.name : undefined
      if (typeof name === 'string' && name) names.push(name)
    } catch {
      // not a definition
    }
  }
  return names
}

/**
 * Names of the tools described in the results of rulz_load_tools calls, for the model's messages (a tool message whose
 * call is a rulz_load_tools call) and for the chat's (a rulz_load_tools call with a result). Other tools' output never
 * counts, so a page or a file that contains <tools> text cannot make a tool look loaded.
 */
export function describedTools(messages: readonly (WireMessage | ChatMessage)[]): Set<string> {
  const out = new Set<string>()
  const loadCalls = new Set<string>()
  for (const m of messages) {
    const wire = (m as WireMessage).tool_calls
    for (const c of wire ?? []) if (c.function?.name === META_LOAD) loadCalls.add(c.id)
    for (const c of (m as ChatMessage).toolCalls ?? []) {
      if (c.name === META_LOAD && typeof c.result === 'string') for (const n of toolsDescribedIn(c.result)) out.add(n)
    }
    if (m.role === 'tool') {
      const id = (m as WireMessage).tool_call_id
      if (!id || !loadCalls.has(id)) continue
      const content = (m as WireMessage).content
      const text = typeof content === 'string' ? content : content.map((p) => (p.type === 'text' ? p.text : '')).join('\n')
      for (const n of toolsDescribedIn(text)) out.add(n)
    }
  }
  return out
}

/** First sentence of a tool description, kept short. */
export function toolSummary(description: string | undefined, max = 160): string {
  const first = (description ?? '').split(/\n/)[0].split(/(?<=\.)\s/)[0].trim()
  return first.length > max ? `${first.slice(0, max - 1)}…` : first
}

/** Rough token cost of one tool definition as sent to the model (~3.5 characters per token). */
/** Per tool object: the auto tool mode sums this over every tool (hundreds with REA) on each check. */
const tokenCache = new WeakMap<object, number>()

export function toolTokens(t: Pick<McpToolInfo, 'qualifiedName' | 'description' | 'inputSchema'>): number {
  const cached = tokenCache.get(t)
  if (cached !== undefined) return cached
  const n = Math.ceil(JSON.stringify({ name: t.qualifiedName, description: t.description, parameters: t.inputSchema }).length / 3.5)
  tokenCache.set(t, n)
  return n
}

/** Keyword search over tool names and descriptions; name hits weigh more. */
export function searchTools(tools: McpToolInfo[], query: string, limit = 10): ToolSearchHit[] {
  const words = query
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => w.length > 1)
  if (!words.length) return []
  return tools
    .map((t) => {
      const name = t.name.toLowerCase()
      const desc = (t.description ?? '').toLowerCase()
      let score = 0
      for (const w of words) {
        if (name === w) score += 10
        else if (name.includes(w)) score += 4
        if (desc.includes(w)) score += 1
      }
      return { t, score }
    })
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score || a.t.name.localeCompare(b.t.name))
    .slice(0, Math.max(1, Math.min(limit, 30)))
    .map(({ t }) => ({ name: t.name, server: t.server, summary: toolSummary(t.description) }))
}

/** Resolves "tool", "server__tool" or "server.tool" to an available tool. */
export function resolveTool(tools: McpToolInfo[], name: string): McpToolInfo | undefined {
  const n = name.trim()
  const exact = tools.find((t) => t.qualifiedName === n)
  if (exact) return exact
  const sep = n.match(/^(.+?)(?:__|\.|\/)(.+)$/)
  if (sep) {
    const hit = tools.find((t) => t.server === sep[1] && t.name === sep[2])
    if (hit) return hit
  }
  const bare = tools.filter((t) => t.name === n)
  return bare.length === 1 ? bare[0] : undefined
}

/**
 * The nearest place at or before `at` where text can be cut without splitting a character such as an emoji. Half of one
 * is written by JSON.stringify as "\\ud83d", which llama-server refuses together with the whole request.
 */
export function cutAt(text: string, at: number): number {
  if (at <= 0 || at >= text.length) return at
  const low = text.charCodeAt(at)
  const high = text.charCodeAt(at - 1)
  return low >= 0xdc00 && low <= 0xdfff && high >= 0xd800 && high <= 0xdbff ? at - 1 : at
}

/** Tool arguments as they are shown: indented when they are JSON. */
export function prettyJson(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2)
  } catch {
    return text
  }
}

/** Text with every half character (see cutAt) replaced by the usual sign for an unreadable one. */
export function wellFormed(text: string): string {
  return text.replace(/\p{Surrogate}/gu, '\uFFFD')
}

// ---------- Compacting old tool results ----------

/** Results at or below this size are always sent in full. */
export const COMPACT_MIN_CHARS = 800
const HEAD_CHARS = 500
const TAIL_CHARS = 200

/**
 * Shortens a tool result to its beginning and end. The chat keeps the full text; only what is
 * sent to the model is shortened, and the model is told it can run the tool again.
 */
export function compactToolResult(text: string): string {
  if (text.length <= COMPACT_MIN_CHARS) return text
  // Cut on line breaks when one is near, so the excerpt doesn't end mid-line.
  let head = text.slice(0, cutAt(text, HEAD_CHARS))
  const nl = head.lastIndexOf('\n')
  if (nl > HEAD_CHARS * 0.6) head = head.slice(0, nl)
  let tail = text.slice(cutAt(text, text.length - TAIL_CHARS))
  const tnl = tail.indexOf('\n')
  if (tnl >= 0 && tnl < TAIL_CHARS * 0.4) tail = tail.slice(tnl + 1)
  const omitted = text.length - head.length - tail.length
  return `${head}\n[… ${omitted.toLocaleString('en-US')} characters of this older tool result omitted to save context; call the tool again if you need them …]\n${tail}`
}

/** Rough characters per token, for sizing only. */
const CHARS_PER_TOKEN = 3
/** Rough size of an image, as context.ts counts it (600 tokens). */
const IMAGE_CHARS = 1800
/** Context assumed when the model's own size is not known. */
const FALLBACK_CONTEXT = 32_768
/** Shortening waits until it would free this share of the context... */
const SHORTEN_SHARE = 0.2
/** ...or this much smaller share once the chat fills most of it. */
const SHORTEN_SHARE_FULL = 0.05
const NEARLY_FULL = 0.7

interface CompactableMessage {
  role: string
  content?: string
  reasoning?: string
  attachments?: { kind: string; text?: string }[]
  toolCalls?: { id: string; name: string; arguments?: string; result?: string }[]
}

/**
 * Ids of tool calls whose results are sent complete.
 *
 * Results from earlier turns are shortened, since the model has already answered from them. In the
 * turn still in progress they are shortened in batches: every change to text the model has read
 * makes llama-server process the prompt again from there (from the user's message on hybrid models
 * such as Qwen4, which can only go back to a checkpoint), so shortening one more result on every
 * step would cost almost the whole prompt each time. Results stay complete until shortening all but
 * the `keep` most recent ones frees a fair share of the context, and then those go together.
 *
 * The batches are worked out from the history alone, by going through the turn's requests in order,
 * so each request repeats the choices of the one before it. The built-in loader tools' results don't
 * count toward `keep` and are always shortened, from the first time they are sent. The one exception is a
 * rulz_load_tools result that carries tool definitions: it is the only place the model sees them, so it is
 * never shortened, in any turn, and counts at its full size.
 */
export function fullToolCallIds(messages: CompactableMessage[], keep: number, contextTokens?: number | null, systemChars = 0): Set<string> {
  const contextChars = (contextTokens || FALLBACK_CONTEXT) * CHARS_PER_TOKEN
  let start = messages.length
  while (start > 0 && messages[start - 1].role !== 'user') start--

  const calls: { id: string; saving: number }[] = []
  /** Load results that carry definitions. */
  const whole = new Set<string>()
  let used = systemChars
  let shortened = 0
  const add = (m: CompactableMessage, current: boolean): void => {
    used += (m.content?.length ?? 0) + (current ? (m.reasoning?.length ?? 0) : 0)
    for (const a of m.attachments ?? []) used += a.kind === 'image' ? IMAGE_CHARS : (a.text?.length ?? 0)
    for (const c of m.toolCalls ?? []) {
      const full = c.result?.length ?? 0
      if (c.name === META_LOAD && c.result && toolsDescribedIn(c.result).length) {
        whole.add(c.id)
        used += (c.arguments?.length ?? 0) + full
        continue
      }
      const short = compactToolResult(c.result ?? '').length
      const inBatches = current && !META_TOOLS.has(c.name)
      used += (c.arguments?.length ?? 0) + (inBatches ? full : short)
      if (inBatches) calls.push({ id: c.id, saving: full - short })
    }
  }
  /** What the request sent at this point of the turn shortens. */
  const request = (): void => {
    const end = Math.max(shortened, calls.length - keep)
    const saving = calls.slice(shortened, end).reduce((sum, c) => sum + c.saving, 0)
    const share = used > contextChars * NEARLY_FULL ? SHORTEN_SHARE_FULL : SHORTEN_SHARE
    if (saving < contextChars * share) return
    shortened = end
    used -= saving
  }

  messages.slice(0, start).forEach((m) => add(m, false))
  for (const m of messages.slice(start)) {
    // Every assistant message is the answer to one request, made with what came before it.
    if (m.role === 'assistant') request()
    add(m, true)
  }
  request()
  return new Set([...calls.slice(shortened).map((c) => c.id), ...whole])
}

const CATALOG_CHAR_LIMIT = 6000

/** In the note for models run by llama-server: where the definitions of tools loaded later are. Fixed text, so the start of the prompt stays the same. */
export const TOOLS_DESCRIBED_NOTE = `Tools you load later are described in the result of ${META_LOAD}; call them directly by name from then on.`

/**
 * System-prompt note for on-demand mode: how to load tools, and which exist. With `describing`, the model is not asked to
 * unload tools: that frees nothing already in the chat, and unloading a listed tool changes the start of the prompt.
 */
export function toolCatalogNote(available: McpToolInfo[], active: string[], describing = false): string {
  const byServer = new Map<string, string[]>()
  for (const t of available) byServer.set(t.server, [...(byServer.get(t.server) ?? []), t.name])
  const full = [...byServer].map(([server, names]) => ({ server, names, line: `- ${server}: ${names.join(', ')}\n` }))
  // Servers that fit whole come first; the others share the room that is left. Every server is named: one that is not
  // would be unknown to the model, which then has nothing to search for.
  let room = CATALOG_CHAR_LIMIT
  const whole = new Set<string>()
  for (const { server, line } of full) {
    if (line.length > room) continue
    room -= line.length
    whole.add(server)
  }
  let catalog = ''
  let omitted = 0
  for (const { server, names, line } of full) {
    if (whole.has(server)) {
      catalog += line
      continue
    }
    let part = `- ${server}: `
    let n = 0
    // 20: room for "... (N more)".
    while (n < names.length && part.length + names[n].length + 2 + 20 <= room) part += `${names[n++]}, `
    part += n ? `... (${names.length - n} more)\n` : `(${names.length} tools)\n`
    room -= part.length
    omitted += names.length - n
    catalog += part
  }
  // Sorted: the caller keeps `active` in least-recently-used order, and a line that changed with
  // every tool call would make llama-server re-read the whole chat instead of reusing its cache.
  const loaded = active.length ? [...active].sort().join(', ') : 'none'
  return [
    'You can use tools from connected MCP servers, but only loaded tools can be called.',
    `Loaded tools: ${loaded}.`,
    `To use another tool, call ${META_LOAD} with its name (or ${META_SEARCH} to find one by keyword). Load only what the next step needs${describing ? '.' : `, and call ${META_UNLOAD} for tools you are finished with.`}`,
    ...(describing ? [TOOLS_DESCRIBED_NOTE] : []),
    ...(available.some((t) => t.server === 'rulz' && t.name === 'list_directory')
      ? [
          "If you have a folder but a tool needs a file (such as a program's .exe), call rulz__list_directory or " +
            'rulz__find_files to find the exact path first. Never guess file names. rulz__grep searches the text inside files.'
        ]
      : []),
    'Available tools by server:',
    catalog.trimEnd() + (omitted ? `\n(${omitted} more tools not listed; use ${META_SEARCH}.)` : '')
  ].join('\n')
}
