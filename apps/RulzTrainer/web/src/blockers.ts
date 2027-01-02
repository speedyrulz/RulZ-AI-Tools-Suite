// What holds a run back, said for someone on a first run: the refusals of the server's checks that the Train page
// knows, each with where to go to put it right (docs/new-ui-contract.md, "The summary"). The server's words stay the
// source: the page reads them whole, never changes them, and prints an issue this table does not know as it came.
// Three of its checks answer "no dataset" in three wordings (and two answer "a run is going"), with the classic UI's
// place names; those fold into one line of the page's own, and the server's words stay one click away under it.
// blockers.test.ts reads the Python source for every `from` piece, so a reworded check fails a test and is seen.
import { DATASETS_HREF, RUNS_HREF } from './route'
import { PC, testHref } from './testRoute'
import type { Layout, SectionId } from './trainModel'
import { findSetting } from './settingJump'
import { SECTION_LOOK } from './trainParts'
import type { SummaryIssue } from './trainTypes'

/** Where a fix is: a part of the run (the step's card in Guided, the section in All settings), a setting's part, or a page. */
export type Go = { part: SectionId } | { key: string } | { href: string; link: string }

export interface Rule {
  id: string
  /** Matched against the whole text of an issue. */
  test: RegExp
  /** The page's own line, in place of the server's texts (which fold under it); without one the server's text stays. `queue`: Add to queue is on. */
  say?: string | ((can: { queue: boolean }) => string)
  go: Go | ((m: RegExpExecArray) => Go)
  /** Where each wording is written: a file under apps/RulzTrainer and a piece of the text as that file has it. */
  from: [file: string, piece: string][]
}

const FILE_KEY: Record<string, string> = { 'Diffusion model': 'transformer_file', 'Low-noise expert': 'transformer_file_2', 'Text encoder': 'text_encoder_file', VAE: 'vae_file' }

export const RULES: Rule[] = [
  {
    id: 'no-dataset',
    test: /^(?:Dataset folder not found: \(none picked\)|No dataset: pick at least one \(datasets\), or set dataset_dir|No dataset picked: pick one or more \(Photos page\), or create one on the Dataset tab\.)$/,
    say: 'No dataset picked yet. Add or tick one under Dataset.',
    go: { part: 'dataset' },
    from: [
      ['webui.py', 'sp.path or "(none picked)"'],
      ['webui.py', 'f"Dataset folder not found: {\', \'.join(missing)}"'],
      ['rulztrainer/config.py', 'No dataset: pick at least one (datasets), or set dataset_dir'],
      ['webui.py', 'No dataset picked: pick one or more (Photos page), or create one on the Dataset tab.']
    ]
  },
  {
    id: 'dataset-missing',
    test: /^Dataset folder not found: /,
    go: { part: 'dataset' },
    from: [['webui.py', 'f"Dataset folder not found: {\', \'.join(missing)}"']]
  },
  {
    id: 'no-images',
    test: /^The datasets have no images \(/,
    go: { href: DATASETS_HREF, link: 'Open Datasets' },
    from: [['webui.py', 'The datasets have no images (png, jpg, webp or bmp).']]
  },
  {
    id: 'running',
    test: /^A training job is already running\.(?: Stop it \(Monitor tab\) before starting another\.)?$/,
    // (the queue is the way round a run that is going, unless something else holds the queue too)
    say: (can) => (can.queue ? 'A run is going on this PC. Add this one to the queue, or stop that run first.' : 'A run is going on this PC. Start is off until it ends or is stopped.'),
    go: { href: RUNS_HREF, link: 'Open Runs' },
    from: [
      ['webui.py', 'return "A training job is already running." if _running() else None'],
      ['webui.py', 'A training job is already running. Stop it (Monitor tab) before starting another.']
    ]
  },
  {
    id: 'lora-test',
    test: /^Not started: LoRA test (.+) is running and uses the GPUs\. /,
    go: (m) => ({ href: testHref(PC, m[1]), link: 'Open the test' }),
    from: [['webui.py', 'f"Not started: LoRA test {live} is running and uses the GPUs. Wait for it or stop it first."']]
  },
  {
    id: 'reg-missing',
    test: /^Regularisation folder not found: /,
    go: { key: 'reg_dir' },
    from: [['webui.py', 'f"Regularisation folder not found: {cfg.reg_dir}"']]
  },
  {
    id: 'model-file',
    test: /^(transformer_file|text_encoder_file|vae_file) not found: /,
    go: (m) => ({ key: m[1] }),
    from: [['webui.py', 'return f"{n} not found: {getattr(cfg, n)!r}"'], ['webui.py', 'for n in ("transformer_file", "text_encoder_file", "vae_file"):']]
  },
  {
    id: 'model-file-named',
    test: /^(Diffusion model|Low-noise expert|Text encoder|VAE) file not found: /,
    go: (m) => ({ key: FILE_KEY[m[1]] }),
    from: [
      ['webui.py', 'f"{label} file not found: {getattr(cfg, key)}"'],
      ['webui.py', '(("transformer_file", "Diffusion model"), ("transformer_file_2", "Low-noise expert"),'],
      ['webui.py', '("text_encoder_file", "Text encoder"), ("vae_file", "VAE")):']
    ]
  },
  {
    id: 'no-refs',
    test: /^No face or body references: likeness scores, the best checkpoint and early stop need them \(Photos page, Advanced\)\.$/,
    say: 'No face or body reference pictures: likeness scores, the best checkpoint and early stop need them.',
    go: { key: 'face_refs' },
    from: [
      ['webui.py', '"No face or body references: likeness scores, the best checkpoint and early stop "'],
      ['webui.py', '"need them (Photos page, Advanced)."']
    ]
  },
  {
    id: 'no-caption',
    test: /^\d+ of \d+ images have no caption: /,
    go: { href: DATASETS_HREF, link: 'Open Datasets' },
    from: [['webui.py', 'f"{missing} of {images} images have no caption: they train on "']]
  }
]

export interface Fix {
  rule: string
  go: Go
}

/** The rule an issue's text falls under, with where its fix is; null for a text the table does not know. */
export function fixFor(text: string, queueCan = true): (Fix & { say?: string }) | null {
  for (const r of RULES) {
    const m = r.test.exec(text)
    if (m) return { rule: r.id, say: typeof r.say === 'function' ? r.say({ queue: queueCan }) : r.say, go: typeof r.go === 'function' ? r.go(m) : r.go }
  }
  return null
}

/** An issue as the ticket lists it: the server's own, or several of its texts under one line of the page's. */
export interface ShownIssue {
  level: SummaryIssue['level']
  message: string
  blocks: string[]
  fix: Fix | null
  /** The server's texts this line stands for, where the line is the page's own. */
  said: string[]
}

const LEVELS = ['error', 'warning', 'info']
const BLOCKS = ['start', 'queue']

/**
 * The issues to list, in the order given: one line per issue, except that the texts of a rule with a line of its own
 * (`say`) make one line between them, at the place of the first, with the gravest level and every button they stop.
 * `queueCan`: Add to queue is on (a line that sends the reader to the queue does not while it is off).
 */
export function shownIssues(issues: SummaryIssue[], queueCan = true): ShownIssue[] {
  const out: ShownIssue[] = []
  const folded = new Map<string, ShownIssue>()
  for (const i of issues) {
    const f = fixFor(i.message, queueCan)
    const blocks = i.blocks ?? []
    if (!f || f.say == null) {
      out.push({ level: i.level, message: i.message, blocks, fix: f && { rule: f.rule, go: f.go }, said: [] })
      continue
    }
    const had = folded.get(f.rule)
    if (!had) {
      const row: ShownIssue = { level: i.level, message: f.say, blocks: [...blocks], fix: { rule: f.rule, go: f.go }, said: [i.message] }
      folded.set(f.rule, row)
      out.push(row)
      continue
    }
    if (LEVELS.indexOf(i.level) < LEVELS.indexOf(had.level)) had.level = i.level
    had.blocks = [...new Set([...had.blocks, ...blocks])].sort((a, b) => BLOCKS.indexOf(a) - BLOCKS.indexOf(b))
    if (!had.said.includes(i.message)) had.said.push(i.message)
  }
  return out
}

/** One text (the status line under the ticket, a button's hint) as the page says it, with where its fix is. */
export function shownWhy(text: string, queueCan = true): { text: string; fix: Fix | null } {
  const f = fixFor(text, queueCan)
  return { text: f?.say ?? text, fix: f && { rule: f.rule, go: f.go } }
}

/** A fix's part of the run: its own, or the one that holds its setting; null for a page, and for a setting the form has no place for. */
export function fixPart(go: Go, layout: Layout | null): SectionId | null {
  if ('part' in go) return go.part
  if ('key' in go) return findSetting(layout, go.key)?.section.id ?? null
  return null
}

/** The words on a fix's link ("Go to Dataset", "Open Runs"), or null when there is nowhere to send the reader. */
export function fixLink(go: Go, layout: Layout | null): string | null {
  if ('href' in go) return go.link
  const part = fixPart(go, layout)
  return part ? `Go to ${SECTION_LOOK[part].short}` : null
}
