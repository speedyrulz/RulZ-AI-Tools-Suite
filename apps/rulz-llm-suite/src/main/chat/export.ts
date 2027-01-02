// Chat export (feature 4): a chat, or a folder of chats, as Markdown or JSON; and rated, edited and regenerated replies
// as training data in the formats Writing mode and Reverse Engineering mode already export (train.jsonl, pairs.jsonl,
// manifest.json), so RulZ LLM Trainer reads them as they are. No Electron here: the caller picks the folders.
import { promises as fs } from 'node:fs'
import { isAbsolute, join, resolve } from 'node:path'
import type { Attachment, ChatMessage, Conversation, ReplacedReply, WireMessage } from '@shared/types'
import { buildWire, partialReply } from '@shared/wire'
import { LineSink, bump } from '../novel/records'
import { scrub, scrubbedLine } from '../re/traces'
import { isInside, realNearest } from '../util/realPath'

// ---------------------------------------------------------------------------------------------
// Folders and file names
// ---------------------------------------------------------------------------------------------

/** Refuses a target inside a forbidden folder, comparing real paths (and the typed paths too). */
async function assertOutside(dir: string, forbid: readonly string[]): Promise<void> {
  if (typeof dir !== 'string' || !isAbsolute(dir)) throw new Error('Choose a folder to export to.')
  const real = await realNearest(dir)
  for (const root of forbid) {
    if (!root) continue
    if (isInside(root, dir) || isInside(await realNearest(root), real)) throw new Error("Choose a folder outside the app's data folder.")
  }
}

/**
 * The folder a training-data export goes into: it must not exist yet or be empty, and not lie inside `forbid`
 * (the app's data folder). Returns whether this call created it, so a failed export can remove it again.
 */
export async function prepareNewFolder(dir: string, forbid: readonly string[]): Promise<{ dir: string; created: boolean }> {
  await assertOutside(dir, forbid)
  const target = resolve(dir)
  const st = await fs.stat(target).catch(() => null)
  if (st) {
    if (!st.isDirectory()) throw new Error('That path is a file. Choose a new folder name.')
    if ((await fs.readdir(target)).length) throw new Error('That folder is not empty. Choose a new folder, or an empty one.')
    return { dir: target, created: false }
  }
  await fs.mkdir(target, { recursive: true })
  return { dir: target, created: true }
}

const RESERVED_NAME = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$/i

/** A file name (no extension) made from a chat title that Windows accepts. */
export function safeFileName(title: string, fallback = 'chat'): string {
  let name = (title ?? '')
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, '_')
    .replace(/\s+/g, ' ')
    .trim()
  name = Array.from(name).slice(0, 80).join('').replace(/[. ]+$/, '').trim()
  if (!name || /^_+$/.test(name)) name = fallback
  if (RESERVED_NAME.test(name)) name = `_${name}`
  return name
}

/**
 * Writes `text` to `dir/<name><ext>`, or `<name> (2)<ext>` and so on when that exists; never overwrites. Returns the path.
 * `next` keeps the number to go on with per name, for a caller that writes many files: without it every file of one name
 * tries all the numbers before it again.
 */
export async function writeUniqueFile(dir: string, name: string, ext: string, text: string, next?: Map<string, number>): Promise<string> {
  // Windows file names do not differ by case.
  const key = name.toLowerCase()
  const from = next?.get(key) ?? 1
  for (let n = from; n < from + 10_000; n++) {
    const path = join(dir, n === 1 ? `${name}${ext}` : `${name} (${n})${ext}`)
    try {
      await fs.writeFile(path, text, { encoding: 'utf8', flag: 'wx' })
      next?.set(key, n + 1)
      return path
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err
    }
  }
  throw new Error('Could not find a free file name for the export.')
}

// ---------------------------------------------------------------------------------------------
// Markdown and JSON
// ---------------------------------------------------------------------------------------------

/** A time as ISO text, or null if it is missing or not a date (a chat file edited by hand or made by another tool). */
function isoOrNull(ms: number): string | null {
  const d = new Date(Number.isFinite(ms) ? ms : NaN)
  return Number.isNaN(d.getTime()) ? null : d.toISOString()
}

const when = (ms: number): string => {
  const iso = isoOrNull(ms)
  return iso ? iso.slice(0, 16).replace('T', ' ') + ' UTC' : 'unknown'
}

/** One line of text for a summary: whitespace collapsed, cut at `max`, backticks swapped so a code span holds. */
function oneLine(text: string, max: number): string {
  const flat = (text ?? '').replace(/\s+/g, ' ').trim().replace(/`/g, "'")
  return flat.length > max ? `${flat.slice(0, max)}...` : flat
}

function sizeText(bytes: number): string {
  if (!Number.isFinite(bytes)) return ''
  return bytes < 1024 ? `${bytes} B` : bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

/** The thinking and the visible answer of a reply (an inline <think> block is split out). */
function splitReply(m: { content: string; reasoning?: string }): { reasoning: string; answer: string } {
  return partialReply(m as ChatMessage)
}

/**
 * The chat without the image data of its attachments (name, kind, mime and size stay). No export writes that data, so the
 * chats of a big export are cut down as they are read and the images can be freed. Attachments live only on messages.
 * It never throws: anything that is not shaped as expected (a damaged file) is passed on as it is, for the export to judge.
 */
export function withoutImageData(c: Conversation): Conversation {
  if (!Array.isArray(c.messages)) return c
  const hasData = (a: Attachment): boolean => a?.dataUrl !== undefined
  const strip = (a: Attachment): Attachment => {
    if (!hasData(a)) return a
    const { dataUrl: _dropped, ...rest } = a
    return rest
  }
  return {
    ...c,
    messages: c.messages.map((m) =>
      Array.isArray(m?.attachments) && m.attachments.some(hasData) ? { ...m, attachments: m.attachments.map(strip) } : m
    )
  }
}

/** A text without the blank lines around it; those inside stay (they can be part of code). */
const block = (text: string): string => text.replace(/^(?:[ \t]*\r?\n)+/, '').trimEnd()

/** A chat as a readable Markdown document. Attachments are named, not embedded; tool calls and results are summarised. */
export function chatToMarkdown(c: Conversation): string {
  const out: string[] = [`# ${(c.title || 'Chat').replace(/\s+/g, ' ')}`, '']
  const model = [...c.messages].reverse().find((m) => m.role === 'assistant' && m.stats?.modelName)?.stats?.modelName ?? c.modelId
  out.push(`- Model: ${model ?? 'unknown'}`)
  out.push(`- Created: ${when(c.createdAt)}`)
  out.push(`- Last changed: ${when(c.updatedAt)}`)
  if (c.folder) out.push(`- Folder: ${c.folder}`)
  out.push(`- Messages: ${c.messages.length}`, '')
  if (c.systemPrompt?.trim()) out.push('<details>', '<summary>System prompt</summary>', '', c.systemPrompt.trim(), '', '</details>', '')
  for (const m of c.messages) {
    if (m.role === 'user') {
      out.push('## User', '')
      if (m.attachments?.length) {
        out.push(`Attachments: ${m.attachments.map((a) => `${a.name} (${a.kind}${a.sizeBytes ? `, ${sizeText(a.sizeBytes)}` : ''})`).join(', ')}`, '')
      }
      if (m.content.trim()) out.push(block(m.content), '')
      continue
    }
    if (m.role === 'system') {
      out.push('## System', '')
      if (m.content.trim()) out.push(block(m.content), '')
      continue
    }
    out.push('## Assistant', '')
    const note = [m.stats?.modelName, m.rating === 'up' ? 'rated good' : m.rating === 'down' ? 'rated bad' : '', m.originalContent !== undefined ? 'edited by the user' : '']
      .filter(Boolean)
      .join(', ')
    if (note) out.push(`_${note}_`, '')
    const { reasoning, answer } = splitReply(m)
    if (reasoning) out.push('<details>', '<summary>Thinking</summary>', '', block(reasoning), '', '</details>', '')
    if (answer.trim()) out.push(block(answer), '')
    if (m.toolCalls?.length) {
      out.push('Tool calls:', '')
      for (const t of m.toolCalls) {
        const result = t.result !== undefined ? ` Result: ${oneLine(t.result, 300)}` : ''
        out.push(`- \`${oneLine(t.name, 80)}\` (${t.status}) with \`${oneLine(t.arguments, 200)}\`.${result}`)
      }
      out.push('')
    }
    if (m.interrupted) out.push('> Stopped here so the user could add a note.', '')
    if (m.error) out.push(`> Error: ${oneLine(m.error, 500)}`, '')
  }
  return out.join('\n').trimEnd() + '\n'
}

/** A chat's own stored data as a plain object: no ids, no image data, the thinking as stored. */
export function chatToJsonObject(c: Conversation): Record<string, unknown> {
  const message = (m: ChatMessage): Record<string, unknown> => ({
    role: m.role,
    content: m.content,
    ...(m.reasoning ? { reasoning: m.reasoning } : {}),
    ...(m.attachments?.length
      ? { attachments: m.attachments.map((a) => ({ name: a.name, kind: a.kind, mime: a.mime, sizeBytes: a.sizeBytes, ...(a.kind === 'text' && a.text !== undefined ? { text: a.text } : {}) })) }
      : {}),
    ...(m.toolCalls?.length ? { toolCalls: m.toolCalls.map((t) => ({ name: t.name, arguments: t.arguments, status: t.status, ...(t.result !== undefined ? { result: t.result } : {}) })) } : {}),
    ...(m.rating ? { rating: m.rating } : {}),
    ...(m.originalContent !== undefined ? { originalContent: m.originalContent } : {}),
    ...(m.replacedReplies?.length
      ? {
          replacedReplies: m.replacedReplies.map((r) => ({
            content: r.content,
            ...(r.reasoning ? { reasoning: r.reasoning } : {}),
            ...(r.rating ? { rating: r.rating } : {}),
            ...(r.originalContent !== undefined ? { originalContent: r.originalContent } : {}),
            ...(r.incomplete ? { incomplete: true } : {}),
            ...(r.stats?.modelName ? { model: r.stats.modelName } : {}),
            ...(r.stats?.stopReason ? { stopReason: r.stats.stopReason } : {})
          }))
        }
      : {}),
    ...(m.interrupted ? { interrupted: true } : {}),
    ...(m.error ? { error: m.error } : {}),
    ...(m.stats?.modelName ? { model: m.stats.modelName } : {}),
    ...(m.stats?.stopReason ? { stopReason: m.stats.stopReason } : {}),
    createdAt: isoOrNull(m.createdAt)
  })
  return {
    format: 'rulz-llm-suite-chat',
    version: 1,
    title: c.title,
    folder: c.folder,
    model: c.modelId,
    systemPrompt: c.systemPrompt,
    createdAt: isoOrNull(c.createdAt),
    updatedAt: isoOrNull(c.updatedAt),
    sampling: c.sampling,
    messages: c.messages.map(message)
  }
}

export interface DocsExportOptions {
  /** Folders the export must stay out of (the app's data folder). */
  forbid: readonly string[]
}

export interface DocsExportOutcome {
  outDir: string
  files: string[]
}

/** Writes each chat as `<title>.md` or `<title>.json` into `outDir` (created if missing); an existing file is never overwritten. */
export async function exportChatDocuments(chats: Conversation[], outDir: string, format: 'markdown' | 'json', opts: DocsExportOptions): Promise<DocsExportOutcome> {
  await assertOutside(outDir, opts.forbid)
  const dir = resolve(outDir)
  await fs.mkdir(dir, { recursive: true })
  const files: string[] = []
  const next = new Map<string, number>()
  for (const c of chats) {
    const text = format === 'markdown' ? chatToMarkdown(c) : JSON.stringify(chatToJsonObject(c), null, 2) + '\n'
    files.push(await writeUniqueFile(dir, safeFileName(c.title), format === 'markdown' ? '.md' : '.json', text, next))
  }
  return { outDir: dir, files }
}

// ---------------------------------------------------------------------------------------------
// Training data
// ---------------------------------------------------------------------------------------------

/** One train.jsonl row: the shape the RE export writes (OpenAI / Hugging Face chat). */
export interface ChatTrainRow {
  messages: (WireMessage & { reasoning_content?: string })[]
  tools: unknown[]
  meta: Record<string, unknown>
}

/** One pairs.jsonl row: the shape the Writing export writes. */
export interface ChatPairRow {
  prompt: WireMessage[]
  chosen: string
  rejected: string
  meta: { id: string; source: 'alts' | 'edit'; rejectedId?: string }
}

export interface ChatRows {
  train: ChatTrainRow[]
  pairs: ChatPairRow[]
  /** Why replies and pairs were left out, counted. */
  dropped: Record<string, number>
  /** Train rows per rule, and pairs per source. */
  rules: Record<string, number>
}

const RULE_UP = 'ratedUp'
const RULE_KEPT = 'keptAfterRegenerate'
const RULE_EDITED = 'edited'

/** Why a reply cannot be training data, or null. Replies the user stopped, that hit the limit or failed are never used. */
function replyProblem(m: ChatMessage): string | null {
  if (m.rating === 'down') return 'ratedDown'
  if (m.toolCalls?.length) return 'toolCallTurn'
  if (m.error) return 'error'
  if (m.interrupted || m.stats?.stopReason === 'stopped') return 'stopped'
  if (m.stats?.stopReason === 'length') return 'cutOff'
  if (!splitReply(m).answer.trim()) return 'empty'
  return null
}

/** An earlier reply that must not be trained on: rated down, stopped, cut off, interrupted or ended on an error. */
function badEarlierReply(x: ChatMessage): boolean {
  if (x.rating === 'down' || x.interrupted) return true
  if (x.stats?.stopReason === 'stopped' || x.stats?.stopReason === 'length') return true
  // An errored reply with nothing in it is not sent to the model at all.
  return !!x.error && (!!x.content.trim() || !!x.toolCalls?.length)
}

/**
 * The train and pair rows of one chat.
 * Train rows: an assistant reply rated up, or kept after the user regenerated others away, or edited by the user (the
 * edited text is used), with the conversation up to and including it. Pairs: the reply over its other versions (unless
 * those were rated up; the model's own text of an edited one), and the user's edited text over the model's own.
 */
export function chatRows(c: Conversation): ChatRows {
  const rows: ChatRows = { train: [], pairs: [], dropped: {}, rules: {} }
  const drop = (why: string): void => bump(rows.dropped, why)
  c.messages.forEach((m, i) => {
    if (m.role !== 'assistant') return
    const edited = m.originalContent !== undefined && m.originalContent.trim() !== m.content.trim()
    // A turn that starts with a tool call is not a reply of its own: its replaced replies belong to the final answer.
    if (m.toolCalls?.length) {
      if (m.rating === 'up' || edited) drop('toolCallTurn')
      else if (m.rating === 'down') drop('ratedDown')
      return
    }
    // The replies regenerated away for this prompt, from any assistant message of the turn (since the last user message).
    let turnStart = i
    while (turnStart > 0 && c.messages[turnStart - 1].role !== 'user') turnStart--
    const replaced: ReplacedReply[] = []
    const seen = new Set<string>()
    for (let j = turnStart; j <= i; j++) {
      for (const r of c.messages[j].role === 'assistant' ? (c.messages[j].replacedReplies ?? []) : []) {
        if (!seen.has(r.id)) {
          seen.add(r.id)
          replaced.push(r)
        }
      }
    }
    const rules: string[] = []
    if (m.rating === 'up') rules.push(RULE_UP)
    if (replaced.length) rules.push(RULE_KEPT)
    if (edited) rules.push(RULE_EDITED)
    if (!rules.length) {
      if (m.rating === 'down') drop('ratedDown')
      return
    }
    const problem = replyProblem(m)
    if (problem) return drop(problem)
    const before = c.messages.slice(0, i)
    if (!before.some((x) => x.role === 'user')) return drop('noPrompt')
    // An image would be missing from the row, so the row would teach an answer to a question it does not show.
    if (before.some((x) => x.attachments?.some((a) => a.kind === 'image'))) return drop('hasImage')

    const prompt = buildWire(before, c.systemPrompt ?? '', false, null, true)
    const { reasoning, answer } = splitReply(m)
    const id = `${c.id}:${m.id}`
    const callsTools = prompt.some((x) => x.tool_calls?.length)
    // The Trainer trains EVERY assistant turn of a row, so an earlier reply the user marked bad or that did not finish
    // must not be in it. Unrated earlier replies stay in, as the RE export trains whole sessions. A pair's prompt is not
    // trained (the preference code labels only the answer), so pairs do not need this.
    const earlierBad = before.some((x) => x.role === 'assistant' && badEarlierReply(x))
    if (earlierBad) drop('badEarlierReply')
    else rows.train.push({
      messages: [...prompt, { role: 'assistant', content: answer, ...(reasoning ? { reasoning_content: reasoning } : {}) }],
      // The chat does not keep the tool definitions it offered, so the row has none.
      tools: [],
      meta: {
        id,
        chat: c.id,
        title: c.title,
        at: isoOrNull(m.createdAt),
        model: m.stats?.modelName ?? c.modelId ?? 'unknown',
        rules,
        ...(m.rating ? { rating: m.rating } : {}),
        ...(callsTools ? { toolsNotRecorded: true } : {})
      }
    })
    if (!earlierBad) for (const r of rules) bump(rows.rules, r)

    // Pairs: this reply over the ones regenerated away.
    for (const alt of replaced) {
      // Of an edited version the model's own text counts, which can be cut off although Continue finished the edited one.
      if (alt.incomplete || alt.originalIncomplete) {
        bump(rows.dropped, 'pairAltIncomplete')
        continue
      }
      if (alt.rating === 'up') {
        bump(rows.dropped, 'pairAltRatedUp')
        continue
      }
      // Of a version the user had edited, the model's own text is the rejected one, never the user's correction.
      const rejected = splitReply({ ...alt, content: alt.originalContent ?? alt.content }).answer
      if (!rejected.trim()) {
        bump(rows.dropped, 'pairAltEmpty')
        continue
      }
      if (rejected.trim() === answer.trim()) {
        bump(rows.dropped, 'pairAltSame')
        continue
      }
      rows.pairs.push({ prompt, chosen: answer, rejected, meta: { id, source: 'alts', rejectedId: `${c.id}:${alt.id}` } })
      bump(rows.rules, 'pairsFromRegenerations')
    }
    // Pairs: the user's edited text over the model's own.
    if (edited) {
      const original = splitReply({ content: m.originalContent ?? '' }).answer
      // Text only added after the model's text is a continuation, not a correction (the Writing export's rule).
      const appendOnly = answer.length > original.length && answer.startsWith(original)
      if (!original.trim()) bump(rows.dropped, 'pairEditEmpty')
      else if (appendOnly) bump(rows.dropped, 'pairEditAppendOnly')
      else if (m.originalIncomplete) bump(rows.dropped, 'pairEditIncomplete')
      else {
        rows.pairs.push({ prompt, chosen: answer, rejected: original, meta: { id, source: 'edit' } })
        bump(rows.rules, 'pairsFromEdits')
      }
    }
  })
  return rows
}

export interface TrainingExportOptions {
  forbid: readonly string[]
  appVersion: string
  /** What the export covers, for the manifest (a chat title, a folder name, "All chats"). */
  label: string
  /** Chats that could not be read, listed in the manifest. */
  unreadable?: { id: string; reason: string }[]
  now?: () => Date
}

export interface TrainingExportOutcome {
  outDir: string
  train: number
  pairs: number
  chats: number
  dropped: Record<string, number>
}

/**
 * Writes train.jsonl, pairs.jsonl and manifest.json into a new (or empty) folder. Email addresses are replaced in every
 * string. A failed export leaves nothing behind. The files are written like the Writing export's (a temporary file, then a rename).
 */
export async function exportChatTraining(chats: Conversation[], outDir: string, opts: TrainingExportOptions): Promise<TrainingExportOutcome> {
  const target = await prepareNewFolder(outDir, opts.forbid)
  const now = (opts.now ?? (() => new Date()))()
  const tag = Math.random().toString(16).slice(2, 10)
  const sink = (name: string): LineSink => new LineSink(join(target.dir, name), join(target.dir, `.${name}.${tag}.tmp`))
  const train = sink('train.jsonl')
  const pairs = sink('pairs.jsonl')
  const mf = sink('manifest.json')
  const dropped: Record<string, number> = {}
  const rules: Record<string, number> = {}
  const perChat: { id: string; title: string; folder: string | null; train: number; pairs: number }[] = []
  try {
    await train.open()
    await pairs.open()
    for (const c of [...chats].sort((a, b) => a.createdAt - b.createdAt)) {
      const r = chatRows(c)
      for (const row of r.train) await train.write(scrubbedLine(row))
      for (const row of r.pairs) await pairs.write(scrubbedLine(row))
      for (const [k, n] of Object.entries(r.dropped)) bump(dropped, k, n)
      for (const [k, n] of Object.entries(r.rules)) bump(rules, k, n)
      perChat.push({ id: c.id, title: c.title, folder: c.folder, train: r.train.length, pairs: r.pairs.length })
    }
    await train.commit()
    await pairs.commit()
    const manifest = {
      format: 1,
      kind: 'chat',
      app: opts.appVersion,
      created: now.toISOString(),
      project: opts.label,
      files: { 'train.jsonl': train.count, 'pairs.jsonl': pairs.count },
      // Train rows per rule (ratedUp, keptAfterRegenerate, edited; a reply can meet several) and pairs per source.
      rules,
      chats: perChat.filter((p) => p.train || p.pairs),
      chatsRead: chats.length,
      unreadable: opts.unreadable ?? [],
      dropped,
      options: { rules: [RULE_UP, RULE_KEPT, RULE_EDITED], thinking: 'reasoning_content', tools: 'definitions are not stored in chats, so rows have none' }
    }
    await mf.open()
    await mf.write(JSON.stringify(manifest, (_k, v: unknown) => (typeof v === 'string' ? scrub(v) : v), 2))
    await mf.commit()
  } catch (err) {
    await Promise.all([train.abort(), pairs.abort(), mf.abort()])
    for (const n of ['train.jsonl', 'pairs.jsonl', 'manifest.json']) await fs.rm(join(target.dir, n), { force: true }).catch(() => undefined)
    if (target.created) await fs.rmdir(target.dir).catch(() => undefined)
    throw new Error(`The export failed: ${err instanceof Error ? err.message : String(err)}`)
  }
  return { outDir: target.dir, train: train.count, pairs: pairs.count, chats: chats.length, dropped }
}
