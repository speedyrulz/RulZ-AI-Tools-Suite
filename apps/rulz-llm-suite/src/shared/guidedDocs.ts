// Guided writing: pure planning for `guided:saveDoc`. Given the file as it is on disk and the form, builds the whole
// new file text, or says why the form cannot be saved. The caller (main) does the conflict check, the write and the
// project.json / guided.json steps. Desktop only (uses frontMatter.ts). Design: docs/guided-writing-design.md, section 5.
import { formatEntry, parseEntry } from './frontMatter'
import type { GuidedTemplateId, GuidedValues } from './guided'
import { formToBody, readFrontMatterKey, templateOf } from './guidedTemplates'

/** The value of a top-level front-matter key; null when the file has no front matter or no such key. */
export function frontMatterValue(fileText: string, key: string): string | null {
  return readFrontMatterKey(fileText, key)
}

/** Quoted unless it reads back as the same text (parseEntry reads bare numbers and yes/no as values). */
function scalar(value: string): string {
  return /^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(value) && !/^(true|false|yes|no|\d+(\.\d+)?)$/i.test(value) ? value : JSON.stringify(value)
}

/** Splits text into lines that keep their own line break. */
function linesOf(text: string): string[] {
  return text.match(/[^\n]*\n|[^\n]+$/g) ?? []
}

function breakOf(line: string): string {
  return /\r?\n$/.exec(line)?.[0] ?? ''
}

/**
 * Sets front-matter keys: an existing key (and its list lines) is replaced in place, a new key is added before the
 * closing `---`. Other keys, comments, blank lines and the body are copied exactly; the file's own line endings are
 * used for new lines. A file without front matter gets one in front.
 */
export function withFrontMatterKeys(fileText: string, keys: Record<string, string>): string {
  const bom = fileText.startsWith('\uFEFF') ? '\uFEFF' : ''
  const text = bom ? fileText.slice(1) : fileText
  const eol = /\r\n/.test(text) ? '\r\n' : '\n'
  let lines = linesOf(text)
  let close = -1
  if (lines.length > 0 && /^---[ \t]*\r?\n?$/.test(lines[0]) && breakOf(lines[0]) !== '') {
    for (let i = 1; i < lines.length; i++) {
      if (/^---[ \t]*\r?\n?$/.test(lines[i])) {
        close = i
        break
      }
    }
  }
  if (close < 0) {
    // No usable front matter (none, or not closed: the parser reads the whole file as body): put one in front.
    const head = ['---' + eol, ...Object.entries(keys).map(([k, v]) => `${k}: ${scalar(v)}${eol}`), '---' + eol]
    return bom + head.join('') + text
  }
  const added: string[] = []
  for (const [key, value] of Object.entries(keys)) {
    const keyRe = new RegExp(`^${key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}[ \\t]*:`, 'i')
    const at = lines.findIndex((l, i) => i > 0 && i < close && keyRe.test(l))
    const line = `${key}: ${scalar(value)}`
    if (at < 0) {
      added.push(line)
      continue
    }
    // The key's own line and the indented or "- item" lines under it.
    let end = at + 1
    while (end < close && (/^\s/.test(lines[end]) || /^-(\s|$)/.test(lines[end])) && lines[end].trim() !== '') end++
    const br = breakOf(lines[at]) || eol
    lines = [...lines.slice(0, at), line + br, ...lines.slice(end)]
    close -= end - at - 1
  }
  if (added.length > 0) {
    // The line before the closing --- may lack a break only when it is the first line; every front-matter line has one.
    lines = [...lines.slice(0, close), ...added.map((l) => l + eol), ...lines.slice(close)]
  }
  return bom + lines.join('')
}

/** The entry that carries `guided_request: <requestId>` in its front matter, so a retried save reuses it. */
export function findEntryByRequest(files: { id: string; text: string }[], requestId: string): string | null {
  if (requestId === '') return null
  for (const f of files) if (frontMatterValue(f.text, 'guided_request') === requestId) return f.id
  return null
}

export interface PlanEntrySaveInput {
  /** The file as it is on disk, or null for a new entry. LF or CRLF; the same line endings come back. */
  originalFileText: string | null
  template: GuidedTemplateId
  /** The form's values as last loaded or saved. */
  before: GuidedValues
  values: GuidedValues
  /** The entry's name (front-matter `name`); empty keeps the file's name. */
  name: string
  /** New entries: written as `guided_request: <id>` so a retry finds the entry again. */
  requestId?: string
}

export type PlanResult = { text: string } | { refused: string }

/**
 * The whole text of a bible entry file after the form is saved: `formatEntry` with the body from `formToBody`, so the
 * file's name, aliases, triggers, priority, always, unknown front-matter keys and every section outside the changed
 * fields stay as they were. Sets `kind` from the template and the `template:` key; new entries also get
 * `guided_request:` and (overview) priority 100 and always on.
 */
export function planEntrySave(input: PlanEntrySaveInput): PlanResult {
  const { originalFileText, template, before, values, requestId } = input
  const tpl = templateOf(template)
  if (tpl.kind === null) return { refused: 'The writing style is not a story bible entry.' }
  const name = input.name.trim()
  if (/[\r\n]/.test(name)) return { refused: 'A name must be on one line.' }
  const crlf = originalFileText !== null && /\r\n/.test(originalFileText)
  const original = originalFileText === null ? null : originalFileText.replace(/\r\n/g, '\n')
  const parsed = original === null ? null : parseEntry('entry', original)
  // parseEntry falls back to the id when the file has no name: that is not a name the author gave.
  const fileName = original !== null && frontMatterValue(original, 'name') ? (parsed?.name ?? '') : ''
  const finalName = name || fileName
  if (finalName === '') return { refused: 'Give it a name first.' }
  const made = formToBody(parsed?.body ?? '', template, before, values)
  if ('refused' in made) return made
  if (original !== null && parsed !== null) {
    // An existing file: its front matter is copied byte for byte (comments, duplicate keys, hand-set values such as a
    // priority outside 0-100); only the keys this save must change are set: the name when it changed, and the
    // wizard's `template:` key when it is not there yet. kind, priority and always are left as the author wrote them.
    const bom = original.charCodeAt(0) === 0xfeff ? String.fromCharCode(0xfeff) : ''
    const plain = bom ? original.slice(1) : original
    let head = plain.slice(0, plain.length - parsed.body.length)
    if (head !== '' && !head.endsWith('\n') && made.body !== '') head += '\n'
    const keys: Record<string, string> = {}
    if (finalName !== parsed.name || (fileName === '' && name !== '')) keys.name = finalName
    if (frontMatterValue(original, 'template') !== template) keys.template = template
    const rebuilt = head + made.body
    const out = Object.keys(keys).length > 0 ? withFrontMatterKeys(rebuilt, keys) : rebuilt
    return { text: bom + (crlf ? out.replace(/\n/g, '\r\n') : out) }
  }
  const isNew = parsed === null
  const text = formatEntry(
    {
      name: finalName,
      kind: tpl.kind,
      aliases: parsed?.aliases ?? [],
      triggers: parsed?.triggers ?? [],
      priority: parsed?.priority ?? (template === 'overview' ? 100 : 50),
      always: parsed?.always ?? template === 'overview',
      body: made.body
    },
    original ?? undefined
  )
  const keys: Record<string, string> = { template }
  if (isNew && requestId) keys.guided_request = requestId
  const out = withFrontMatterKeys(text, keys)
  return { text: crlf ? out.replace(/\n/g, '\r\n') : out }
}

/** style.md after the form is saved: the whole file is the body (it has no front matter). */
export function planStyleSave(originalText: string, before: GuidedValues, values: GuidedValues): PlanResult {
  const made = formToBody(originalText, 'style', before, values)
  return 'refused' in made ? made : { text: made.body }
}
