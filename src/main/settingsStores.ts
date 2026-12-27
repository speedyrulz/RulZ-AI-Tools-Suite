import { randomBytes } from 'node:crypto'
import { lstat, mkdir, mkdtemp, open, readFile, rename, rm } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import type { FieldKind, StoreSpec } from '@shared/settingsBackup'
import { hasControl, joinPath, sameValue, splitPath, type Plain } from '@shared/settingsCheck'
import { within } from './cleanup'

// Back up and restore settings: reading and writing the four formats the apps keep their settings in.
//
// A store is never written out anew. It is taken apart into its pieces with every space and line break, only the planned
// pieces are changed, and it is put together again, so what the plan does not name stays as it is to the byte. The new
// text is then read again with a second, independent reader and compared with the old one plus the plan (see `change`).

// ---------- JSON with the numbers as they were written ----------

/** A number with its own text: Python programs tell 1.0 from 1. (Node 24 and Electron 44 have this; TypeScript's library not yet.) */
export interface RawNumber {
  readonly rawJSON: string
}

const exactJson = JSON as unknown as {
  rawJSON(text: string): RawNumber
  isRawJSON(value: unknown): value is RawNumber
  parse(text: string, reviver: (key: string, value: unknown, context: { source?: string }) => unknown): unknown
}

export const rawNumber = (text: string): RawNumber => exactJson.rawJSON(text)
export const isRawNumber = (value: unknown): value is RawNumber => exactJson.isRawJSON(value)

/** JSON.parse, but each number is a RawNumber. A key named __proto__ stays an ordinary key. Throws on damaged text. */
export function parseExact(text: string): unknown {
  return exactJson.parse(text, (_key, value, context) => (typeof value === 'number' ? exactJson.rawJSON(context.source ?? String(value)) : value))
}

/** There is nothing at that place (undefined and null are values a file could hold). */
export const ABSENT: unique symbol = Symbol('absent')

type Tree = unknown
type TreeObject = Record<string, unknown>

export function isTreeObject(v: unknown): v is TreeObject {
  return typeof v === 'object' && v !== null && !Array.isArray(v) && !isRawNumber(v)
}

/** An own member. Never `o[key]` alone: "constructor" would find JavaScript's own. */
export function member(o: unknown, key: string): unknown {
  if (Array.isArray(o)) return /^(0|[1-9]\d*)$/.test(key) && Number(key) < o.length ? o[Number(key)] : ABSENT
  return isTreeObject(o) && Object.hasOwn(o, key) ? o[key] : ABSENT
}

/** Sets an own member whatever its name is: `o['__proto__'] = v` would change the object's kind instead. */
export function setMember(o: TreeObject, key: string, value: unknown): void {
  Object.defineProperty(o, key, { value, enumerable: true, configurable: true, writable: true })
}

/** A tree value as a plain one; undefined when there is an object in it. */
export function plainOf(v: Tree): Plain | undefined {
  if (isRawNumber(v)) return Number(v.rawJSON)
  if (v === null || typeof v === 'string' || typeof v === 'boolean' || typeof v === 'number') return v
  if (!Array.isArray(v)) return undefined
  const out: Plain[] = []
  for (const x of v) {
    const p = plainOf(x)
    if (p === undefined) return undefined
    out.push(p)
  }
  return out
}

/** The same value, each number with the same text. */
export function treeEqual(a: Tree, b: Tree): boolean {
  if (isRawNumber(a) || isRawNumber(b)) return isRawNumber(a) && isRawNumber(b) && a.rawJSON === b.rawJSON
  if (Array.isArray(a) || Array.isArray(b)) return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, n) => treeEqual(v, b[n]))
  if (isTreeObject(a) && isTreeObject(b)) {
    const ka = Object.keys(a)
    return ka.length === Object.keys(b).length && ka.every((k) => Object.hasOwn(b, k) && treeEqual(a[k], b[k]))
  }
  return a === b
}

// ---------- What every format can do ----------

export type Edit =
  /** `source`: the exact text to put there (undo); without it the value is written in the file's own style. */
  | { op: 'set'; path: readonly string[]; value: unknown; source?: string }
  /** A new last entry of the list at `path`; a missing list is made. */
  | { op: 'push'; path: readonly string[]; value: unknown }
  /** `keep`: how many parts of the path were there before the restore; emptied parents beyond that go too. */
  | { op: 'remove'; path: readonly string[]; keep: number }

export type Changed = { text: string } | { registry: Map<string, RegistryValue | null> }

export interface StoreDoc {
  /** The value at a place as the format holds it, or ABSENT. */
  read(path: readonly string[]): unknown
  /** Its exact text, for the undo record; null when absent. */
  source(path: readonly string[]): string | null
  /** The opposite of source: what read() would give for it. Throws on a text that source() never makes. */
  fromSource(text: string): unknown
  /** How many leading parts of the path exist. (Qt ini: -1 when even the [General] section is missing.) */
  depth(path: readonly string[]): number
  /** Nothing but objects lies above the place, so a value can be put there. */
  holds(path: readonly string[]): boolean
  /** Makes the changes and proves them: throws StoreError('proof') when anything else would differ. */
  change(edits: readonly Edit[]): Changed
  /** Nothing is in it (a file the restore made, after everything was undone). */
  isEmpty(text: string): boolean
}

export type StoreFault = 'damaged' | 'wrongKind' | 'tooDeep' | 'proof' | 'place'

export class StoreError extends Error {
  constructor(readonly fault: StoreFault) {
    super(`settings store: ${fault}`)
  }
}

// ---------- JSON ----------

const MAX_DEPTH = 100

interface JsonItem {
  /** Spaces and line breaks before the key (or the value, in a list). */
  lead: string
  key: string
  /** The key as written, the colon and the spaces around it; '' in a list. */
  head: string
  node: JsonNode
  /** Spaces and line breaks after the value, before "," or the closing bracket. */
  trail: string
}

type JsonNode = { t: 'atom'; raw: string } | { t: 'obj' | 'arr'; items: JsonItem[]; /** What is between the brackets of an empty one. */ inner: string }
type JsonBox = Extract<JsonNode, { items: JsonItem[] }>

/** Takes apart a text that JSON.parse has already accepted. */
function takeApart(text: string): { before: string; node: JsonNode; after: string } {
  let at = 0
  const space = (): string => {
    const from = at
    while (at < text.length && ' \t\r\n'.includes(text[at])) at++
    return text.slice(from, at)
  }
  const quoted = (): string => {
    const from = at++
    while (at < text.length && text[at] !== '"') at += text[at] === '\\' ? 2 : 1
    at++
    return text.slice(from, at)
  }
  const value = (depth: number): JsonNode => {
    if (depth > MAX_DEPTH) throw new StoreError('tooDeep')
    const c = text[at]
    if (c === '"') return { t: 'atom', raw: quoted() }
    if (c !== '{' && c !== '[') {
      const from = at
      while (at < text.length && !' \t\r\n,]}'.includes(text[at])) at++
      if (at === from) throw new StoreError('damaged')
      return { t: 'atom', raw: text.slice(from, at) }
    }
    at++
    const box: JsonBox = { t: c === '{' ? 'obj' : 'arr', items: [], inner: '' }
    const close = c === '{' ? '}' : ']'
    let lead = space()
    if (text[at] === close) {
      at++
      box.inner = lead
      return box
    }
    for (;;) {
      let key = ''
      let head = ''
      if (c === '{') {
        const from = at
        const raw = quoted()
        key = JSON.parse(raw) as string
        space()
        if (text[at++] !== ':') throw new StoreError('damaged')
        space()
        head = text.slice(from, at)
      }
      const node = value(depth + 1)
      box.items.push({ lead, key, head, node, trail: space() })
      const next = text[at++]
      if (next === close) return box
      if (next !== ',') throw new StoreError('damaged')
      lead = space()
    }
  }
  const before = space()
  const node = value(0)
  return { before, node, after: text.slice(at) }
}

function putTogether(node: JsonNode): string {
  if (node.t === 'atom') return node.raw
  const body = node.items.length ? node.items.map((i) => i.lead + i.head + putTogether(i.node) + i.trail).join(',') : node.inner
  return node.t === 'obj' ? `{${body}}` : `[${body}]`
}

interface JsonStyle {
  pretty: boolean
  unit: string
  eol: string
  /** The file has only plain ASCII characters, as Python writes by default: new text keeps to that. */
  ascii: boolean
}

function jsonText(text: string, style: JsonStyle): string {
  const s = JSON.stringify(text)
  return style.ascii ? s.replace(/[^\x00-\x7f]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`) : s
}

/** A new value in the file's own style. `indent`: that of the line it starts on; null writes it on one line. */
function layout(v: Tree, style: JsonStyle, indent: string | null): string {
  if (isRawNumber(v)) return v.rawJSON
  if (typeof v === 'string') return jsonText(v, style)
  if (v === null || typeof v === 'boolean' || (typeof v === 'number' && Number.isFinite(v))) return String(v)
  const list = Array.isArray(v)
  if (!list && !isTreeObject(v)) throw new StoreError('proof')
  const inside = indent === null ? null : indent + style.unit
  const parts = list
    ? v.map((x) => layout(x, style, inside))
    : Object.keys(v).map((k) => `${jsonText(k, style)}: ${layout(v[k], style, inside)}`)
  const [a, z] = list ? ['[', ']'] : ['{', '}']
  if (!parts.length) return a + z
  if (inside === null) return a + parts.join(', ') + z
  return `${a}${style.eol}${inside}${parts.join(`,${style.eol}${inside}`)}${style.eol}${indent}${z}`
}

const lineIndent = (lead: string): string | null => {
  const n = lead.lastIndexOf('\n')
  return n < 0 ? null : lead.slice(n + 1)
}

function findItem(box: JsonNode, key: string): number {
  if (box.t === 'atom') return -1
  if (box.t === 'arr') return /^(0|[1-9]\d*)$/.test(key) && Number(key) < box.items.length ? Number(key) : -1
  // The last one counts when a key is there twice, for JSON.parse and for Python alike.
  return box.items.findLastIndex((i) => i.key === key)
}

/** {a: {b: value}} for the parts of a path that are not there yet. */
function wrap(parts: readonly string[], value: Tree): Tree {
  return parts.reduceRight<Tree>((inner, key) => {
    const o: TreeObject = {}
    setMember(o, key, inner)
    return o
  }, value)
}

class JsonDoc implements StoreDoc {
  private readonly bom: string
  private readonly body: string
  private readonly tree: Tree
  /** The text taken apart once, for source(): a restore asks it for every field. Never edited: change() makes its own. */
  private readonly node: JsonNode

  constructor(text: string, root: 'object' | 'array') {
    this.bom = text.startsWith('\ufeff') ? '\ufeff' : ''
    this.body = text.slice(this.bom.length)
    try {
      this.tree = parseExact(this.body)
    } catch {
      throw new StoreError('damaged')
    }
    if (root === 'array' ? !Array.isArray(this.tree) : !isTreeObject(this.tree)) throw new StoreError('wrongKind')
    const parts = takeApart(this.body)
    // Putting the untouched pieces together must give the very same text, or nothing is changed in this file.
    if (parts.before + putTogether(parts.node) + parts.after !== this.body) throw new StoreError('proof')
    this.node = parts.node
  }

  read(path: readonly string[]): unknown {
    let v: unknown = this.tree
    for (const key of path) {
      v = member(v, key)
      if (v === ABSENT) return ABSENT
    }
    return v
  }

  source(path: readonly string[]): string | null {
    let node = this.node
    for (const key of path) {
      const n = findItem(node, key)
      if (n < 0) return null
      node = (node as JsonBox).items[n].node
    }
    return putTogether(node)
  }

  fromSource(text: string): unknown {
    return parseExact(text)
  }

  depth(path: readonly string[]): number {
    let v: unknown = this.tree
    for (let n = 0; n < path.length; n++) {
      v = member(v, path[n])
      if (v === ABSENT) return n
    }
    return path.length
  }

  holds(path: readonly string[]): boolean {
    let v: unknown = this.tree
    for (let n = 0; n < path.length; n++) {
      // An entry of a list can only be one that is there.
      if (Array.isArray(v) ? member(v, path[n]) === ABSENT : !isTreeObject(v)) return false
      v = member(v, path[n])
      if (v === ABSENT) return true
    }
    return true
  }

  isEmpty(text: string): boolean {
    const v = parseExact(text.replace(/^\ufeff/, ''))
    return Array.isArray(v) ? v.length === 0 : isTreeObject(v) && Object.keys(v).length === 0
  }

  change(edits: readonly Edit[]): Changed {
    const parts = takeApart(this.body)
    const root = parts.node as JsonBox
    const style = this.style(root)
    let expected = this.tree
    for (const e of edits) {
      this.edit(root, style, e)
      expected = editTree(expected, e)
    }
    const body = parts.before + putTogether(root) + parts.after
    let got: Tree
    try {
      got = parseExact(body)
    } catch {
      throw new StoreError('proof')
    }
    // The proof: read by JSON.parse, the new text is the old tree with exactly the planned changes.
    if (!treeEqual(got, expected)) throw new StoreError('proof')
    return { text: this.bom + body }
  }

  private style(root: JsonBox): JsonStyle {
    const first = root.items.length ? lineIndent(root.items[0].lead) : '  '
    return {
      pretty: first !== null,
      unit: first || '  ',
      eol: this.body.includes('\r\n') ? '\r\n' : '\n',
      ascii: !/[^\x00-\x7f]/.test(this.body)
    }
  }

  private edit(root: JsonBox, style: JsonStyle, e: Edit): void {
    // The boxes from the root down to the one that holds the last part that exists, with the indent of each one's line.
    const chain: { box: JsonBox; indent: string | null; at: number }[] = []
    let node: JsonNode = root
    let indent: string | null = style.pretty ? '' : null
    let n = 0
    for (; n < e.path.length; n++) {
      const at = findItem(node, e.path[n])
      if (node.t === 'atom') throw new StoreError('place')
      chain.push({ box: node, indent, at })
      if (at < 0) break
      const item: JsonItem = node.items[at]
      indent = indent === null ? null : lineIndent(item.lead)
      node = item.node
    }
    const missing = e.path.slice(n)

    if (e.op === 'remove') {
      if (missing.length) throw new StoreError('place')
      for (let k = chain.length - 1; k >= 0; k--) {
        dropItem(chain[k].box, chain[k].at)
        // The box that is empty now belongs to the first k parts: it goes too when the restore made it.
        if (chain[k].box.items.length || k <= e.keep || k === 0) break
      }
      return
    }
    if (missing.length) {
      const { box, indent: own } = chain[chain.length - 1]
      if (box.t !== 'obj') throw new StoreError('place')
      const value = e.op === 'push' ? [e.value] : e.value
      const source = e.op === 'set' && missing.length === 1 ? e.source : undefined
      addItem(box, own, style, missing[0], wrap(missing.slice(1), value), source)
      return
    }
    if (e.op === 'push') {
      if (node.t !== 'arr') throw new StoreError('place')
      addItem(node, indent, style, null, e.value)
      return
    }
    const last = chain[chain.length - 1]
    if (!last) throw new StoreError('place')
    last.box.items[last.at].node = takeApart(e.source ?? layout(e.value, style, indent)).node
  }
}

function addItem(box: JsonBox, indent: string | null, style: JsonStyle, key: string | null, value: Tree, source?: string): void {
  const last = box.items.at(-1)
  const lead = last ? last.lead : indent === null ? '' : style.eol + indent + style.unit
  const trail = last ? last.trail : indent === null ? '' : style.eol + indent
  if (last) last.trail = ''
  box.items.push({
    lead,
    key: key ?? '',
    head: key === null ? '' : `${jsonText(key, style)}: `,
    node: takeApart(source ?? layout(value, style, lineIndent(lead))).node,
    trail
  })
}

/** The opposite of addItem: after adding and dropping the same entry the text is the one from before. */
function dropItem(box: JsonBox, at: number): void {
  const [gone] = box.items.splice(at, 1)
  if (!box.items.length) box.inner = ''
  else if (at === box.items.length) box.items[at - 1].trail ||= gone.trail
  else if (at === 0) box.items[0].lead = gone.lead
}

/** The same change on the plain tree; the old tree stays as it was. */
function editTree(tree: Tree, e: Edit): Tree {
  const step = (v: Tree, n: number): Tree => {
    if (n === e.path.length) {
      if (e.op === 'push') {
        if (!Array.isArray(v)) throw new StoreError('place')
        return [...v, e.value]
      }
      return e.op === 'set' ? (e.source === undefined ? e.value : parseExact(e.source)) : ABSENT
    }
    const key = e.path[n]
    if (Array.isArray(v)) {
      const next = step(member(v, key), n + 1)
      const at = Number(key)
      return next === ABSENT ? (v.length === 1 && n > e_keep(e) ? ABSENT : v.toSpliced(at, 1)) : v.with(at, next)
    }
    if (!isTreeObject(v)) throw new StoreError('place')
    const here = member(v, key)
    const value = e.op === 'push' ? [e.value] : e.op === 'set' ? (e.source === undefined ? e.value : parseExact(e.source)) : ABSENT
    const next = here === ABSENT ? (e.op === 'remove' ? ABSENT : wrap(e.path.slice(n + 1), value)) : step(here, n + 1)
    const out: TreeObject = {}
    for (const k of Object.keys(v)) {
      if (k !== key) setMember(out, k, v[k])
      else if (next !== ABSENT) setMember(out, k, next)
    }
    if (here === ABSENT && next !== ABSENT) setMember(out, key, next)
    return next === ABSENT && n > e_keep(e) && !Object.keys(out).length ? ABSENT : out
  }
  return step(tree, 0)
}

/** How many leading parts stay even when empty; the root always does. */
const e_keep = (e: Edit): number => (e.op === 'remove' ? Math.max(0, e.keep) : Number.POSITIVE_INFINITY)

// ---------- key=value files ----------

interface Line {
  text: string
  eol: string
  /** The key in small letters (both readers ignore case); null for a line that holds no setting of ours. */
  key: string | null
  /** Where the value starts in `text`. */
  from: number
}

const GENERAL = '[General]'

/**
 * ini: one setting per line, no sections (Image Tournament, Image Grid: the key is trimmed, its case is ignored, the first
 * "=" splits, and the last line with a key counts). qtini: Qt's form; only plain values under [General] are understood.
 */
class IniDoc implements StoreDoc {
  /** A byte order mark, kept apart so that no line takes it along when it goes. */
  private readonly bom: string
  private readonly lines: Line[]

  constructor(
    text: string,
    private readonly qt: boolean
  ) {
    this.bom = text.startsWith('\ufeff') ? '\ufeff' : ''
    this.lines = this.split(text.slice(this.bom.length))
    if (this.bom + this.lines.map((l) => l.text + l.eol).join('') !== text) throw new StoreError('proof')
  }

  private split(text: string): Line[] {
    const out: Line[] = []
    let at = 0
    let start = 0
    let general = true
    while (start < text.length) {
      let inQuotes = false
      while (at < text.length && (inQuotes || (text[at] !== '\n' && text[at] !== '\r'))) {
        // Qt: a quoted value may go over several lines, and a backslash joins the next line to this one.
        if (this.qt && text[at] === '"') inQuotes = !inQuotes
        if (this.qt && text[at] === '\\') at += text.startsWith('\r\n', at + 1) ? 2 : 1
        at++
      }
      at = Math.min(at, text.length)
      const eol = text.startsWith('\r\n', at) ? '\r\n' : text.slice(at, at + 1)
      const line: Line = { text: text.slice(start, at), eol, key: null, from: 0 }
      const bare = line.text.trim()
      if (this.qt && bare.startsWith('[')) general = bare.toLowerCase() === GENERAL.toLowerCase()
      else if (general && !(this.qt && bare.startsWith(';'))) {
        const eq = line.text.indexOf('=')
        const key = eq > 0 ? line.text.slice(0, eq).trim().toLowerCase() : ''
        if (key) Object.assign(line, { key, from: eq + 1 })
      }
      out.push(line)
      at += eol.length
      start = at
    }
    return out
  }

  private keyOf(path: readonly string[]): string {
    // Neither format has anything below a key here.
    if (path.length !== 1 || !/^[A-Za-z0-9_.-]+$/.test(path[0])) throw new StoreError('place')
    return path[0].toLowerCase()
  }

  private static find(lines: readonly Line[], key: string): Line | undefined {
    return lines.findLast((l) => l.key === key)
  }

  read(path: readonly string[]): unknown {
    const line = IniDoc.find(this.lines, this.keyOf(path))
    return line ? line.text.slice(line.from) : ABSENT
  }

  source(path: readonly string[]): string | null {
    const v = this.read(path)
    return v === ABSENT ? null : (v as string)
  }

  fromSource(text: string): unknown {
    if (hasControl(text)) throw new StoreError('place')
    return text
  }

  depth(path: readonly string[]): number {
    if (this.read(path) !== ABSENT) return 1
    return this.qt && !this.lines.some((l) => isGeneral(l)) ? -1 : 0
  }

  holds(path: readonly string[]): boolean {
    this.keyOf(path)
    return true
  }

  isEmpty(text: string): boolean {
    return text.replace(/^\ufeff/, '').trim() === ''
  }

  change(edits: readonly Edit[]): Changed {
    const lines = this.lines.map((l) => ({ ...l }))
    const eol = this.lines.find((l) => l.eol)?.eol ?? '\r\n'
    const planned = new Map<string, string | null>()
    for (const e of edits) {
      const key = this.keyOf(e.path)
      if (e.op === 'push') throw new StoreError('place')
      const line = IniDoc.find(lines, key)
      if (e.op === 'remove') {
        if (!line) throw new StoreError('place')
        this.drop(lines, line)
        if (this.qt && e.keep < 0) this.dropSection(lines)
        planned.set(key, null)
        continue
      }
      const value = e.source ?? e.value
      if (typeof value !== 'string' || hasControl(value)) throw new StoreError('place')
      if (line) line.text = line.text.slice(0, line.from) + value
      else this.add(lines, { text: `${e.path[0]}=${value}`, eol, key, from: e.path[0].length + 1 }, eol)
      planned.set(key, value)
    }
    const text = lines.map((l) => l.text + l.eol).join('')
    this.prove(text, planned)
    return { text: this.bom + text }
  }

  private add(lines: Line[], line: Line, eol: string): void {
    let at = lines.length
    if (this.qt) {
      const head = lines.findIndex((l) => isGeneral(l))
      if (head < 0) {
        lines.unshift({ text: GENERAL, eol, key: null, from: 0 }, line)
        return
      }
      at = head + 1
      for (let n = head + 1; n < lines.length && !lines[n].text.trim().startsWith('['); n++) if (lines[n].text.trim()) at = n + 1
    }
    const before = lines[at - 1]
    // The last line has no line break: the new one gets it in its place, so that taking it away gives the old text.
    if (before && !before.eol) {
      before.eol = eol
      line.eol = ''
    }
    lines.splice(at, 0, line)
  }

  private drop(lines: Line[], line: Line): void {
    const at = lines.indexOf(line)
    lines.splice(at, 1)
    if (!line.eol && at > 0) lines[at - 1].eol = ''
  }

  /** The [General] line the restore made goes when nothing is under it any more. */
  private dropSection(lines: Line[]): void {
    const head = lines.findIndex((l) => isGeneral(l))
    if (head < 0) return
    const next = lines[head + 1]
    if (next && !next.text.trim().startsWith('[')) return
    this.drop(lines, lines[head])
  }

  /** Read again: each planned key has its value, and every other line is there, in its order, as it was. */
  private prove(text: string, planned: ReadonlyMap<string, string | null>): void {
    const now = this.split(text)
    for (const [key, value] of planned) {
      const line = IniDoc.find(now, key)
      if (value === null ? line : line?.text.slice(line.from) !== value) throw new StoreError('proof')
    }
    const rest = (lines: readonly Line[]): string =>
      lines
        .filter((l) => (l.key === null || !planned.has(l.key)) && !isGeneral(l))
        .map((l) => l.text + l.eol)
        .join('')
        // The line break of the last line may have moved to the line after it.
        .replace(/[\r\n]+$/, '')
    if (rest(now) !== rest(this.lines)) throw new StoreError('proof')
  }
}

const isGeneral = (l: Line): boolean => l.key === null && l.text.trim().toLowerCase() === GENERAL.toLowerCase()

// ---------- The registry ----------

export interface RegistryValue {
  /** other: a kind the launcher neither reads nor writes; `data` only tells whether it changed. */
  type: 'sz' | 'dword' | 'other'
  data: string | number
}

/** The names are paths below the key as joinPath writes them: "defaults/codec" is the value codec of the subkey defaults. */
export interface RegistryPort {
  /** Null when the key does not exist. Throws when it can't be read. */
  read(key: string): Promise<Map<string, RegistryValue> | null>
  /** null removes a value. */
  write(key: string, changes: ReadonlyMap<string, RegistryValue | null>): Promise<void>
}

export function sameRegistryValue(a: RegistryValue | null | undefined, b: RegistryValue | null | undefined): boolean {
  return a && b ? a.type === b.type && a.data === b.data : !a && !b
}

class RegistryDoc implements StoreDoc {
  /** Windows ignores the case of names. */
  private readonly values = new Map<string, RegistryValue>()

  constructor(values: ReadonlyMap<string, RegistryValue>) {
    for (const [name, v] of values) this.values.set(name.toLowerCase(), v)
  }

  read(path: readonly string[]): unknown {
    return this.values.get(joinPath(path).toLowerCase()) ?? ABSENT
  }

  source(path: readonly string[]): string | null {
    const v = this.read(path)
    return v === ABSENT ? null : JSON.stringify([(v as RegistryValue).type, (v as RegistryValue).data])
  }

  fromSource(text: string): unknown {
    const v: unknown = JSON.parse(text)
    if (!Array.isArray(v) || v.length !== 2) throw new StoreError('place')
    const [type, data] = v as unknown[]
    const ok = type === 'sz' ? typeof data === 'string' && !hasControl(data) : type === 'dword' && Number.isInteger(data) && (data as number) >= 0 && (data as number) <= 0xffffffff
    if (!ok) throw new StoreError('place')
    return { type, data } as RegistryValue
  }

  depth(path: readonly string[]): number {
    return this.read(path) === ABSENT ? 0 : path.length
  }

  holds(): boolean {
    return true
  }

  isEmpty(): boolean {
    return false
  }

  change(edits: readonly Edit[]): Changed {
    const registry = new Map<string, RegistryValue | null>()
    for (const e of edits) {
      if (e.op === 'push') throw new StoreError('place')
      registry.set(joinPath(e.path), e.op === 'remove' ? null : ((e.source === undefined ? e.value : this.fromSource(e.source)) as RegistryValue))
    }
    return { registry }
  }
}

// ---------- Opening a store ----------

/** Takes a file's text apart. Throws StoreError. */
export function openText(format: 'json' | 'ini' | 'qtini', text: string, root: 'object' | 'array' = 'object'): StoreDoc {
  return format === 'json' ? new JsonDoc(text, root) : new IniDoc(text, format === 'qtini')
}

export function openRegistry(values: ReadonlyMap<string, RegistryValue>): StoreDoc {
  return new RegistryDoc(values)
}

/** The text a new file starts from. */
export function emptyText(format: 'json' | 'ini' | 'qtini', root: 'object' | 'array'): string {
  return format !== 'json' ? '' : root === 'array' ? '[]\n' : '{}\n'
}

/** Text as UTF-8; null when the bytes are not that (a byte order mark stays the first character). */
export function decodeText(bytes: Uint8Array): string | null {
  try {
    return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes)
  } catch {
    return null
  }
}

// ---------- A field's value in each format ----------

type Format = StoreSpec['format']

/** Plain characters that Qt writes without quotes or escapes. ("@" at the start marks Qt's own kinds of value.) */
const QT_PLAIN = /^(?!@)[A-Za-z0-9_.:/()+@#~-](?:[A-Za-z0-9_.:/()+@#~ -]*[A-Za-z0-9_.:/()+@#~-])?$/
const NUMBER = /^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/

/** `qt`: Qt reads "1" and "0" as a switch too; .NET does not, so there they are no value of one. */
function fromText(kind: FieldKind, text: string, qt: boolean): Plain | undefined {
  const t = text.trim()
  switch (kind.t) {
    case 'bool':
      if (qt && (t === '1' || t === '0')) return t === '1'
      return /^true$/i.test(t) ? true : /^false$/i.test(t) ? false : undefined
    case 'int':
    case 'num':
      return NUMBER.test(t) ? Number(t) : undefined
    case 'enum':
      return kind.values.find((v) => String(v) === t) ?? text
    case 'list':
      return undefined
    default:
      return text
  }
}

/**
 * What a store's value means for a field; undefined when it has another form than the field's. Such a value is neither
 * saved nor replaced: whatever it is, it is not what the table knows.
 */
export function decodeValue(format: Format, kind: FieldKind, stored: unknown): Plain | undefined {
  if (format === 'json') return plainOf(stored)
  if (format === 'registry') {
    const { type, data } = stored as RegistryValue
    // Qt writes whole numbers as dword and everything else, switches and fractions included, as text.
    if (type === 'dword') {
      if (kind.t === 'bool') return data === 1 ? true : data === 0 ? false : undefined
      const whole = kind.t === 'int' || kind.t === 'num' || (kind.t === 'enum' && kind.values.some((v) => typeof v === 'number'))
      return whole ? (data as number) | 0 : undefined
    }
    if (type !== 'sz' || kind.t === 'int' || (data as string).startsWith('@')) return undefined
    return fromText(kind, data as string, true)
  }
  if (format === 'ini') return fromText(kind, stored as string, false)
  const t = (stored as string).trim()
  return t === '' || QT_PLAIN.test(t) ? fromText(kind, t, true) : undefined
}

/** Whether the value that is there may be replaced by one of this field: the same kind of value, or none. */
export function fitsField(format: Format, kind: FieldKind, stored: unknown): boolean {
  if (stored === ABSENT || stored === null) return true
  const v = decodeValue(format, kind, stored)
  // A text file holds any value as text, so a wrong one ("abc" for a number) is still only that one value.
  if (format === 'ini') return kind.t !== 'list'
  if (v === undefined) return false
  switch (kind.t) {
    case 'bool':
      return typeof v === 'boolean'
    case 'int':
    case 'num':
      return typeof v === 'number'
    case 'enum':
      return kind.values.some((x) => typeof x === typeof v)
    case 'list':
      return Array.isArray(v)
    default:
      return typeof v === 'string'
  }
}

const isFloatText = (v: unknown): boolean => isRawNumber(v) && /[.eE]/.test(v.rawJSON)

/** The numbers directly inside a value (the value itself, or a list's). */
function numbersIn(v: unknown): RawNumber[] {
  return isRawNumber(v) ? [v] : Array.isArray(v) ? v.flatMap(numbersIn) : []
}

function jsonValue(value: Plain, float: boolean): unknown {
  if (typeof value === 'number') return rawNumber(float && Number.isInteger(value) && !/[.e]/.test(String(value)) ? `${value}.0` : JSON.stringify(value))
  return Array.isArray(value) ? value.map((v) => jsonValue(v, float)) : value
}

/**
 * A checked value as the store holds it; undefined when the format can't hold it. `live` is what is there now and `saved`
 * what the backup holds: a whole number is written "2.0" when the live one (or, without one, the saved one) was written like that.
 */
export function encodeValue(format: Format, kind: FieldKind, value: Plain, live: unknown, saved: unknown): unknown {
  const stored = encode(format, kind, value, live, saved)
  if (stored === undefined) return undefined
  // Read back as the app's reader would: what comes out must be what was meant.
  const back = stored === null ? null : decodeValue(format, kind, stored)
  // A registry value keeps its type: the app reads it by that.
  if (format === 'registry' && live !== ABSENT && (live as RegistryValue).type !== (stored as RegistryValue).type) return undefined
  return back !== undefined && sameValue(kind, back, value) ? stored : undefined
}

function encode(format: Format, kind: FieldKind, value: Plain, live: unknown, saved: unknown): unknown {
  if (format === 'json') {
    const there = numbersIn(live)
    // Only for a field that may have a fraction: an app can refuse "4.0" where it counts.
    const whole = kind.t === 'int' || (kind.t === 'list' && kind.of.t === 'int')
    return jsonValue(value, !whole && (there.length ? there : numbersIn(saved)).some(isFloatText))
  }
  if (value === null || Array.isArray(value)) return undefined
  // A switch keeps the form it has: 1/0, True/False or true/false. A new one gets the form the app writes: .NET "True", Qt "true".
  const there = format === 'registry' ? (live === ABSENT ? undefined : (live as RegistryValue).data) : live
  const before = typeof there === 'string' ? there.trim() : ''
  const asBool = (v: boolean): string => {
    if (format !== 'ini' && (before === '1' || before === '0')) return v ? '1' : '0'
    const capital = /^[A-Z]/.test(before) || (format === 'ini' && !/^[a-z]/.test(before))
    return capital ? (v ? 'True' : 'False') : String(v)
  }
  if (format === 'registry') {
    if (typeof value === 'boolean' && typeof there === 'number') return { type: 'dword', data: value ? 1 : 0 }
    if (typeof value === 'number' && (kind.t !== 'num' || (live !== ABSENT && (live as RegistryValue).type === 'dword'))) {
      return Number.isInteger(value) && value >= -0x80000000 && value <= 0x7fffffff ? { type: 'dword', data: value >>> 0 } : undefined
    }
    const data = typeof value === 'boolean' ? asBool(value) : String(value)
    return hasControl(data) || data.startsWith('@') ? undefined : { type: 'sz', data }
  }
  const text = typeof value === 'boolean' ? asBool(value) : String(value)
  if (hasControl(text)) return undefined
  return format === 'qtini' && text !== '' && !QT_PLAIN.test(text) ? undefined : text
}

// ---------- Secrets of a store ----------

/** Every text (and long number) at or below the places named as secret; '*' stands for every key or entry. */
export function secretsAt(tree: unknown, path: readonly string[]): string[] {
  if (path.length) {
    const [key, ...rest] = path
    if (key !== '*') {
      const v = member(tree, key)
      return v === ABSENT ? [] : secretsAt(v, rest)
    }
    return Array.isArray(tree) ? tree.flatMap((v) => secretsAt(v, rest)) : isTreeObject(tree) ? Object.keys(tree).flatMap((k) => secretsAt(tree[k], rest)) : []
  }
  if (typeof tree === 'string') return [tree]
  if (isRawNumber(tree)) return [tree.rawJSON]
  if (Array.isArray(tree)) return tree.flatMap((v) => secretsAt(v, []))
  return isTreeObject(tree) ? Object.keys(tree).flatMap((k) => secretsAt(tree[k], [])) : []
}

/** The same from a text that is no valid JSON any more: the values written after the names of the secret fields. */
export function secretsInDamaged(text: string, secrets: readonly (readonly string[])[]): string[] {
  const out: string[] = []
  for (const path of secrets) {
    const name = path.findLast((p) => p !== '*')
    if (!name) continue
    const quoted = JSON.stringify(name).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    for (const m of text.matchAll(new RegExp(`${quoted}\\s*:\\s*"((?:[^"\\\\\\r\\n]|\\\\.){1,4000})`, 'g'))) {
      out.push(m[1])
      try {
        out.push(JSON.parse(`"${m[1]}"`) as string)
      } catch {
        // Cut off in the middle of an escape: the text as written is all there is.
      }
    }
  }
  return out
}

// ---------- Files ----------

/** No settings file of an app is near this size; a bigger one is not read. */
export const LIVE_MAX_BYTES = 32 * 1024 * 1024

export type LiveFile = { state: 'ok'; bytes: Buffer } | { state: 'missing' | 'link' | 'notFile' | 'tooBig' | 'unreadable' }

const codeOf = (e: unknown): string => (e as NodeJS.ErrnoException | null)?.code ?? ''

async function readOnce(file: string, max: number): Promise<LiveFile> {
  // lstat, not stat: a link would lead the new file somewhere else than the place the table names.
  const st = await lstat(file)
  if (st.isSymbolicLink()) return { state: 'link' }
  if (!st.isFile()) return { state: 'notFile' }
  if (st.size > max) return { state: 'tooBig' }
  return { state: 'ok', bytes: await readFile(file) }
}

/** Reads a file, trying a few times while another program holds it. Never throws; each try has a time limit. */
export async function readLive(file: string, ms: number, max = LIVE_MAX_BYTES): Promise<LiveFile> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await within(readOnce(file, max), ms)
    } catch (e) {
      if (codeOf(e) === 'ENOENT' || codeOf(e) === 'ENOTDIR') return { state: 'missing' }
      if (attempt >= 5 || !['EBUSY', 'EPERM', 'EACCES', 'UNKNOWN'].includes(codeOf(e))) return { state: 'unreadable' }
      await new Promise((r) => setTimeout(r, 50 * attempt))
    }
  }
}

/**
 * Puts new bytes in a file's place: a temporary file beside it, flushed to the disk and read back, then a rename. `ready`
 * runs right before the rename; anything but null stops there and is given back. No temporary file stays behind.
 */
export async function replaceFile(file: string, bytes: Uint8Array, ready: () => Promise<string | null> = async () => null): Promise<string | null> {
  const tmp = `${file}.rulz-${randomBytes(6).toString('hex')}.tmp`
  try {
    const handle = await open(tmp, 'wx')
    try {
      await handle.writeFile(bytes)
      await handle.sync()
    } finally {
      await handle.close()
    }
    if (!(await readFile(tmp)).equals(bytes)) throw new Error('The new file was not written correctly')
    // Windows refuses the rename while another program has the file open. That program may be the app saving, so `ready`
    // looks again before each try.
    for (let attempt = 1; ; attempt++) {
      const problem = await ready()
      if (problem !== null) return problem
      try {
        await rename(tmp, file)
        return null
      } catch (e) {
        if (attempt >= 5 || !['EPERM', 'EBUSY', 'EACCES'].includes(codeOf(e))) throw e
        await new Promise((r) => setTimeout(r, 50 * attempt))
      }
    }
  } finally {
    await rm(tmp, { force: true }).catch(() => undefined)
  }
}

export async function makeFolderOf(file: string): Promise<void> {
  await mkdir(dirname(file), { recursive: true })
}

// ---------- reg.exe ----------

/** Runs reg.exe with these arguments and gives its exit code. */
export type RegRun = (args: string[]) => Promise<{ code: number | null }>

const REG_HEAD = 'Windows Registry Editor Version 5.00'
const SUBKEY = /^[A-Za-z0-9 _.()-]+$/

function fixedKey(key: string): string {
  const parts = key.split('\\')
  if (parts.length < 2 || parts[0].toLowerCase() !== 'software' || !parts.every((p) => SUBKEY.test(p))) throw new StoreError('place')
  return key
}

/** Reads what `reg export` wrote for one key. Throws on anything unexpected: a guess could hide a value that is there. */
export function parseRegFile(text: string, key: string): Map<string, RegistryValue> {
  const out = new Map<string, RegistryValue>()
  const t = text.replace(/^\ufeff/, '')
  const root = `HKEY_CURRENT_USER\\${key}`.toLowerCase()
  let at = 0
  let sub: string[] | null = null
  const fail = (): never => {
    throw new StoreError('damaged')
  }
  const restOfLine = (): string => {
    const end = t.indexOf('\n', at)
    const line = t.slice(at, end < 0 ? t.length : end)
    at = end < 0 ? t.length : end + 1
    return line.replace(/\r$/, '')
  }
  // A text value can hold line breaks, which reg.exe writes as they are: read up to the closing quote, not the line's end.
  const quoted = (): string => {
    let s = ''
    for (at++; ; at++) {
      if (at >= t.length) return fail()
      if (t[at] === '"') break
      if (t[at] === '\\') at++
      s += t[at] ?? ''
    }
    at++
    return s
  }
  if (restOfLine().trim() !== REG_HEAD) fail()
  while (at < t.length) {
    if (/\s/.test(t[at])) {
      at++
      continue
    }
    if (t[at] === '[') {
      const m = /^\[(.*)\]\s*$/.exec(restOfLine())
      if (!m) return fail()
      const name = m[1].toLowerCase()
      if (name !== root && !name.startsWith(`${root}\\`)) return fail()
      sub = m[1].length === root.length ? [] : m[1].slice(root.length + 1).split('\\')
      continue
    }
    if (sub === null) return fail()
    let name: string | null = null
    if (t[at] === '"') name = quoted()
    else if (t[at] === '@') at++
    else return fail()
    if (t[at++] !== '=') return fail()
    let value: RegistryValue
    if (t[at] === '"') value = { type: 'sz', data: quoted() }
    else {
      let line = restOfLine()
      const long = [line]
      while (line.endsWith('\\')) {
        if (at >= t.length) return fail()
        line = restOfLine()
        long.push(line)
      }
      const m = /^(?:dword:([0-9a-f]{8})|hex(?:\(([0-9a-f]+)\))?:([0-9a-f,]*))$/i.exec(long.map((l) => l.replace(/\\$/, '').trim()).join(''))
      if (!m) return fail()
      if (m[1]) value = { type: 'dword', data: parseInt(m[1], 16) }
      else if (m[2] === '1') value = { type: 'sz', data: Buffer.from(m[3].replace(/,/g, ''), 'hex').toString('utf16le').replace(/\0+$/, '') }
      else value = { type: 'other', data: `${m[2] ?? ''}:${m[3].toLowerCase()}` }
    }
    // The unnamed value of a key is no setting of any app here.
    if (name) out.set(joinPath([...sub, name]), value)
  }
  return out
}

/** The file for `reg import`: only the fixed key and subkeys of it, every text as bytes so that none can break out. */
export function makeRegFile(key: string, changes: ReadonlyMap<string, RegistryValue | null>): string {
  const sections = new Map<string, string[]>()
  for (const [name, v] of changes) {
    const parts = splitPath(name)
    if (!parts?.length) throw new StoreError('place')
    const value = parts[parts.length - 1]
    const subs = parts.slice(0, -1)
    if (!subs.every((s) => SUBKEY.test(s)) || hasControl(value)) throw new StoreError('place')
    const section = [`HKEY_CURRENT_USER\\${fixedKey(key)}`, ...subs].join('\\')
    let data: string
    if (v === null) data = '-'
    else if (v.type === 'dword') data = `dword:${(Number(v.data) >>> 0).toString(16).padStart(8, '0')}`
    else if (v.type === 'sz' && !hasControl(String(v.data))) {
      const hex = Buffer.from(`${v.data}\0`, 'utf16le').toString('hex').match(/../g) ?? []
      const rows: string[] = []
      for (let n = 0; n < hex.length; n += 24) rows.push(hex.slice(n, n + 24).join(','))
      data = `hex(1):${rows.join(',\\\r\n  ')}`
    } else throw new StoreError('place')
    const line = `"${value.replace(/["\\]/g, '\\$&')}"=${data}`
    sections.set(section, [...(sections.get(section) ?? []), line])
  }
  return `${REG_HEAD}\r\n${[...sections].map(([name, lines]) => `\r\n[${name}]\r\n${lines.join('\r\n')}\r\n`).join('')}\r\n`
}

/**
 * The registry through reg.exe, which `run` starts (it is always given, so a test never reaches the real one). Both
 * directions go through a file in a fresh folder below `tempDir`, removed at once: it holds the app's settings.
 */
export function realRegistry(run: RegRun, tempDir: string): RegistryPort {
  const withFolder = async <T>(work: (dir: string) => Promise<T>): Promise<T> => {
    const dir = await mkdtemp(join(tempDir, 'rulz-reg-'))
    try {
      return await work(dir)
    } finally {
      await rm(dir, { recursive: true, force: true }).catch(() => undefined)
    }
  }
  return {
    read: (key) =>
      withFolder(async (dir) => {
        const file = join(dir, 'out.reg')
        const r = await run(['export', `HKCU\\${fixedKey(key)}`, file, '/y', '/reg:64'])
        if (r.code !== 0) {
          // reg.exe says "no such key" and "not allowed" the same way. If it can't read a key that always exists either, this
          // is not "no such key".
          const other = await run(['query', 'HKCU\\Software', '/reg:64'])
          if (other.code !== 0) throw new Error('The registry can not be read')
          return null
        }
        const bytes = await readFile(file)
        if (bytes[0] !== 0xff || bytes[1] !== 0xfe) throw new StoreError('damaged')
        return parseRegFile(bytes.toString('utf16le'), key)
      }),
    write: (key, changes) =>
      withFolder(async (dir) => {
        const file = join(dir, 'in.reg')
        const handle = await open(file, 'wx')
        try {
          await handle.writeFile(Buffer.from(`\ufeff${makeRegFile(key, changes)}`, 'utf16le'))
        } finally {
          await handle.close()
        }
        const r = await run(['import', file, '/reg:64'])
        if (r.code !== 0) throw new Error('The registry can not be written')
      })
  }
}
