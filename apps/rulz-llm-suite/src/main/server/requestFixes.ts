// Small changes to a request from another program before the model server gets it. None changes what was asked; each
// removes a way a request goes wrong on a local model:
//
// - Claude Code starts its system prompt with a line that differs from one conversation to the next, so the model server
//   finds nothing of its saved prompt and reads the whole system prompt and tool list again (pinBillingStamp).
// - The same tools in another order change the start of the prompt too (ToolOrders).
// - A reply may think until its token limit and never answer (withAnswerRoom).
// - An effort level the model's chat template refuses is answered with an error (withSupportedEffort).
//
// After the Basalt engine's serve/frontend.py and serve/service_core.py (MIT).

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

const MESSAGES_PATHS = new Set(['/v1/messages', '/v1/messages/count_tokens'])
const CHAT_PATHS = new Set(['/v1/chat/completions', '/v1/chat/completions/input_tokens'])
const RESPONSES_PATHS = new Set(['/v1/responses', '/v1/responses/input_tokens'])

// ---------- Claude Code's billing line ----------

const BILLING_HEADER = 'x-anthropic-billing-header:'
/** The line is short; nothing past this many characters is looked at. */
const BILLING_LINE_MAX = 300

/**
 * The billing line with its changing values written as zeros: the 4th part of `cc_version` (it follows the first
 * message of the conversation) and a `cch` value (some versions write one per request). Null when nothing changes.
 */
function pinLine(text: string): string | null {
  if (!text.startsWith(BILLING_HEADER)) return null
  const nl = text.indexOf('\n')
  const end = Math.min(nl < 0 ? text.length : nl, BILLING_LINE_MAX)
  const zeros = (s: string): string => '0'.repeat(s.length)
  const line = text
    .slice(0, end)
    .replace(/(cc_version=[^.;\s]+\.[^.;\s]+\.[^.;\s]+\.)([^;\s]{1,64})/, (_m, head: string, tail: string) => head + zeros(tail))
    .replace(/(\bcch=)([^;\s]{1,64})/, (_m, head: string, value: string) => head + zeros(value))
  return line === text.slice(0, end) ? null : line + text.slice(end)
}

/**
 * A Messages request whose system prompt starts with Claude Code's billing line, with the values of that line that
 * change between conversations pinned. Only the first line of the system prompt is touched. Null when there is nothing to pin.
 */
export function pinBillingStamp(json: Record<string, unknown>): Record<string, unknown> | null {
  const system = json.system
  if (typeof system === 'string') {
    const pinned = pinLine(system)
    return pinned === null ? null : { ...json, system: pinned }
  }
  if (!Array.isArray(system) || !isObject(system[0]) || system[0].type !== 'text' || typeof system[0].text !== 'string') return null
  const pinned = pinLine(system[0].text)
  return pinned === null ? null : { ...json, system: [{ ...system[0], text: pinned }, ...system.slice(1)] }
}

// ---------- tool order ----------

/**
 * Remembers the orders tool names were seen in, so the same tools sent in another order are put back the way they
 * were first sent. Chat templates write the tool list near the start of the prompt, so one swap makes the model
 * server read the whole conversation again.
 */
export class ToolOrders {
  /** Orders seen, as their names joined; the oldest first. */
  private readonly orders = new Map<string, string[]>()

  constructor(private readonly max = 64) {}

  /**
   * The order to use for tools with these names: the closest remembered order that shares at least half of them
   * decides (its names keep its order, new names follow as sent); of those that share as many, the one with the fewest
   * other names, so a list seen before keeps its own order. Names with a duplicate, or fewer than two, are left alone.
   */
  order(names: string[]): string[] {
    if (names.length < 2) return names
    const have = new Set(names)
    if (have.size !== names.length) return names
    let best: string[] | null = null
    let shared = 0
    // The newest first, so of two equally close orders the newer decides.
    for (const order of [...this.orders.values()].reverse()) {
      let n = 0
      for (const name of order) if (have.has(name)) n++
      if (n > shared || (best && n === shared && order.length < best.length)) {
        best = order
        shared = n
      }
    }
    let result = names
    if (best && shared * 2 >= names.length) {
      const known = new Set(best)
      result = [...best.filter((n) => have.has(n)), ...names.filter((n) => !known.has(n))]
    }
    const key = JSON.stringify(result)
    this.orders.delete(key)
    this.orders.set(key, result)
    while (this.orders.size > this.max) this.orders.delete(this.orders.keys().next().value as string)
    return result
  }
}

/** The name of a tool as each request shape writes it, or null for a tool without one (a built-in tool). */
function toolName(path: string, tool: unknown): string | null {
  if (!isObject(tool)) return null
  if (CHAT_PATHS.has(path)) return isObject(tool.function) && typeof tool.function.name === 'string' ? tool.function.name : null
  return typeof tool.name === 'string' ? tool.name : null
}

/** The request with its tools in the remembered order, or null when they are in it already (or cannot be ordered). */
export function withStableTools(path: string, json: Record<string, unknown>, orders: ToolOrders): Record<string, unknown> | null {
  if (!MESSAGES_PATHS.has(path) && !CHAT_PATHS.has(path) && !RESPONSES_PATHS.has(path)) return null
  const tools = json.tools
  if (!Array.isArray(tools) || tools.length < 2) return null
  const names = tools.map((t) => toolName(path, t))
  if (names.some((n) => n === null)) return null
  const sent = names as string[]
  const order = orders.order(sent)
  if (order === sent || order.every((n, i) => n === sent[i])) return null
  const at = new Map(order.map((n, i) => [n, i]))
  return { ...json, tools: [...tools].sort((a, b) => at.get(toolName(path, a) as string)! - at.get(toolName(path, b) as string)!) }
}

// ---------- room for the answer ----------

/** A limit below this is too small to split between thinking and answer. */
const ANSWER_ROOM_MIN_LIMIT = 32
const ANSWER_ROOM_MIN = 512

/** The tokens of a reply's limit kept for its answer: a quarter, at least 512, at most half. 0 for a limit too small to split. */
export function answerReserve(limit: number): number {
  if (!Number.isFinite(limit) || limit < ANSWER_ROOM_MIN_LIMIT) return 0
  return Math.min(Math.max(ANSWER_ROOM_MIN, Math.floor(limit / 4)), Math.floor(limit / 2))
}

const positiveInt = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 1 ? Math.floor(v) : null)

export interface AnswerRoom {
  json: Record<string, unknown>
  /** The reply's token limit. */
  limit: number
  /** The most tokens the reply may now think. */
  budget: number
  /** The budget the request asked for itself, when it had one. */
  asked?: number
}

/**
 * The request with its thinking limited so that part of its token limit is left for the answer. Without this a
 * reply can think until the limit and end with no answer: Claude Code asks for 31,999 thinking tokens of 32,000.
 * Null when nothing changes: no token limit, thinking turned off, a budget that leaves room already, or a budget of
 * 0 or below (the request's own way to say "off" or "no limit").
 *
 * `serverBudget` is the budget the model was loaded with (null = none): a request without one of its own gets the
 * smaller of the two.
 */
export function withAnswerRoom(path: string, json: Record<string, unknown>, serverBudget: number | null = null): AnswerRoom | null {
  if (path === '/v1/messages') {
    const limit = positiveInt(json.max_tokens)
    const thinking = isObject(json.thinking) ? json.thinking : undefined
    if (limit === null || thinking?.type === 'disabled') return null
    const own = thinking?.type === 'enabled' ? thinking.budget_tokens : undefined
    const budget = roomFor(limit, own, serverBudget)
    if (budget === null) return null
    // llama-server reads the budget of an "enabled" block only; the type does not turn thinking on or off there.
    return { json: { ...json, thinking: { ...thinking, type: 'enabled', budget_tokens: budget } }, limit, budget, ...(typeof own === 'number' ? { asked: own } : {}) }
  }
  if (path === '/v1/chat/completions' || path === '/v1/responses') {
    const responses = path === '/v1/responses'
    const limit = responses ? positiveInt(json.max_output_tokens) : (positiveInt(json.max_completion_tokens) ?? positiveInt(json.max_tokens))
    if (limit === null) return null
    const kwargs = isObject(json.chat_template_kwargs) ? json.chat_template_kwargs : {}
    const effort = responses ? (isObject(json.reasoning) ? json.reasoning.effort : undefined) : json.reasoning_effort
    if (kwargs.enable_thinking === false || effort === 'none' || effort === 'off') return null
    // llama-server reads reasoning_budget_tokens first, then thinking_budget_tokens.
    const key = 'reasoning_budget_tokens' in json ? 'reasoning_budget_tokens' : 'thinking_budget_tokens' in json ? 'thinking_budget_tokens' : null
    const own = key ? json[key] : undefined
    const budget = roomFor(limit, own, serverBudget)
    if (budget === null) return null
    return { json: { ...json, [key ?? 'reasoning_budget_tokens']: budget }, limit, budget, ...(typeof own === 'number' ? { asked: own } : {}) }
  }
  return null
}

/** The thinking budget that leaves the answer its room, or null when the request's own budget does (or opts out). */
function roomFor(limit: number, own: unknown, serverBudget: number | null): number | null {
  const reserve = answerReserve(limit)
  if (!reserve) return null
  const room = limit - reserve
  if (typeof own === 'number' && Number.isFinite(own)) {
    // 0 is thinking off and a negative budget is "no limit": both are the request's own choice.
    if (own <= 0 || own <= room) return null
    return room
  }
  // No budget of its own: the one the model was loaded with applies, when it is the smaller.
  if (serverBudget !== null && serverBudget <= room) return null
  return room
}

// ---------- effort levels ----------

/** What a model's chat template does with effort levels (llama-server's /props, chat_template_caps). */
export interface EffortCaps {
  /** The levels the template has. Levels it treats alike are listed once, under the highest. */
  levels: string[]
  /** The levels the template refuses; a request with one is answered with an error. */
  rejected: string[]
}

/** The levels a program may ask for, lowest first. */
const EFFORT_ORDER = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max']

/** The effort caps in a /props reply, or undefined when it has none (an older build, or a template without levels). */
export function effortCapsOf(props: unknown): EffortCaps | undefined {
  const caps = isObject(props) ? props.chat_template_caps : undefined
  if (!isObject(caps)) return undefined
  const list = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [])
  const levels = list(caps.reasoning_effort_levels)
  const rejected = list(caps.reasoning_effort_rejected)
  return levels.length || rejected.length ? { levels, rejected } : undefined
}

/**
 * The level to use in place of one the template refuses: the nearest level it has, the higher of two equally near.
 * Null when the template has no level to offer (the request then goes without one).
 */
export function nearestEffort(asked: string, caps: EffortCaps): string | null {
  const at = EFFORT_ORDER.indexOf(asked)
  let best: string | null = null
  let bestGap = Infinity
  for (const level of caps.levels) {
    const i = EFFORT_ORDER.indexOf(level)
    if (i < 0 || caps.rejected.includes(level)) continue
    const gap = Math.abs(i - at)
    if (gap < bestGap || (gap === bestGap && best !== null && i > EFFORT_ORDER.indexOf(best))) {
      best = level
      bestGap = gap
    }
  }
  return best
}

export interface EffortFix {
  json: Record<string, unknown>
  asked: string
  /** The level sent in its place; null = sent without a level. */
  used: string | null
}

/**
 * The request with an effort level the model's template refuses replaced by the nearest one it has. llama-server
 * answers such a request with 400, and a program like Claude Code that offers "xhigh" or "max" then cannot be used
 * with the model at all. Null when the level is fine, or the model's levels are not known.
 */
export function withSupportedEffort(path: string, json: Record<string, unknown>, caps: EffortCaps | undefined): EffortFix | null {
  if (!caps?.rejected.length) return null
  const holder = path === '/v1/chat/completions' ? 'reasoning_effort' : path === '/v1/messages' ? 'output_config' : path === '/v1/responses' ? 'reasoning' : null
  if (!holder) return null
  const inner = holder === 'reasoning_effort' ? null : json[holder]
  const raw = holder === 'reasoning_effort' ? json.reasoning_effort : isObject(inner) ? inner.effort : undefined
  if (typeof raw !== 'string' || !caps.rejected.includes(raw)) return null
  const used = nearestEffort(raw, caps)
  let fixed: Record<string, unknown>
  if (holder === 'reasoning_effort') {
    fixed = { ...json }
    if (used === null) delete fixed.reasoning_effort
    else fixed.reasoning_effort = used
  } else {
    const rest = { ...(inner as Record<string, unknown>) }
    if (used === null) delete rest.effort
    else rest.effort = used
    fixed = { ...json, [holder]: rest }
  }
  return { json: fixed, asked: raw, used }
}

// ---------- all of them ----------

export interface RequestFixOptions {
  toolOrders: ToolOrders
  /** Limit thinking so the answer keeps part of the token limit. */
  answerRoom: boolean
  /** The model's thinking is off for every request (its load setting). */
  thinkingOff: boolean
  /** The thinking budget the model was loaded with; null = none. */
  serverBudget: number | null
  effort?: EffortCaps
  /**
   * What the model runs on; absent = llama-server. NInfer reads a thinking budget only from an Anthropic request's `thinking`
   * block, and only one of at least 1024 tokens (it answers a smaller one with 400), so room for the answer is made there
   * alone. Basalt keeps room for the answer by itself, and there a budget would also change how hard the model thinks (an
   * Anthropic one stands for an effort level), so it gets none.
   */
  engine?: 'ninfer' | 'basalt'
}

/** The smallest thinking.budget_tokens NInfer takes (as Anthropic's API). */
export const NINFER_MIN_THINKING_BUDGET = 1024

const count = (n: number): string => n.toLocaleString('en-US')

/**
 * A request for a model this app runs, with the fixes above applied. Returns the changed request and a short line for
 * each change (for the request log), or null when nothing changed. The request given is not changed.
 */
export function fixRequest(path: string, json: Record<string, unknown>, opts: RequestFixOptions): { json: Record<string, unknown>; notes: string[] } | null {
  const notes: string[] = []
  let out = json
  if (MESSAGES_PATHS.has(path)) {
    const pinned = pinBillingStamp(out)
    if (pinned) {
      out = pinned
      notes.push("Claude Code's session stamp pinned")
    }
  }
  const ordered = withStableTools(path, out, opts.toolOrders)
  if (ordered) {
    out = ordered
    notes.push('tools put in their earlier order')
  }
  const effort = withSupportedEffort(path, out, opts.effort)
  if (effort) {
    out = effort.json
    notes.push(effort.used === null ? `effort "${effort.asked}" left out (the model has no such level)` : `effort "${effort.asked}" sent as "${effort.used}" (the model has no "${effort.asked}")`)
  }
  if (opts.answerRoom && opts.engine !== 'basalt' && !opts.thinkingOff && opts.serverBudget !== 0) {
    const ninfer = opts.engine === 'ninfer'
    const room = ninfer && path !== '/v1/messages' ? null : withAnswerRoom(path, out, opts.serverBudget)
    if (room && !(ninfer && room.budget < NINFER_MIN_THINKING_BUDGET)) {
      out = room.json
      notes.push(`thinking limited to ${count(room.budget)} of ${count(room.limit)} tokens${room.asked !== undefined ? ` (${count(room.asked)} asked)` : ''}`)
    }
  }
  return notes.length ? { json: out, notes } : null
}
