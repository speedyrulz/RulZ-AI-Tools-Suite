// A stand-in for window.files, used only in a plain browser while the window is built (the real one comes from the
// preload). An in-memory tree with neutral demo names: normal folders, one with 20,000 files, one that cannot be
// opened, name conflicts, and a slow copy so the progress bar can be seen.
import type {
  ConflictChoice, Drive, Entry, FileManagerApi, Listing, OperationProgress, OperationResult, PasteCheck, Place, Problem, Result, SearchBatch, Settings
} from '@shared/types'
import { DEFAULT_SETTINGS, SEARCH_LIMIT } from '@shared/types'
import { breadcrumbs, dirName, joinPath, samePath } from './breadcrumbs'

interface Node {
  name: string
  folder: boolean
  size: number | null
  modified: number
  hidden?: boolean
  kids?: Map<string, Node>
  /** A folder whose files are made when it is first opened. */
  generate?: number
  locked?: boolean
}

const DAY = 86_400_000
const NOW = Date.now()

function seeded(seed: number): () => number {
  let a = seed
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function file(name: string, size: number, daysAgo: number, hidden = false): Node {
  return { name, folder: false, size, modified: NOW - daysAgo * DAY, hidden }
}

function dir(name: string, kids: Node[] = [], extra: Partial<Node> = {}): Node {
  return { name, folder: true, size: null, modified: NOW - 3 * DAY, kids: new Map(kids.map((k) => [k.name.toLowerCase(), k])), ...extra }
}

function pictures(prefix: string, n: number, seed: number): Node[] {
  const rnd = seeded(seed)
  const exts = ['jpg', 'png', 'jpg', 'webp']
  return Array.from({ length: n }, (_, i) => file(`${prefix} ${String(i + 1).padStart(3, '0')}.${exts[i % exts.length]}`, Math.floor(200_000 + rnd() * 5_000_000), Math.floor(rnd() * 400)))
}

function buildTree(): Map<string, Node> {
  const roots = new Map<string, Node>()
  const demo = dir('Demo', [
    dir('Desktop', [file('Shortcut notes.txt', 1200, 4), dir('Sketches', pictures('Sketch', 6, 5))]),
    dir('Downloads', [
      file('demo-model.safetensors', 2_400_000_000, 9), file('small-model.gguf', 780_000_000, 12), file('setup.exe', 48_000_000, 20),
      file('archive.zip', 12_300_000, 31), file('Notes.txt', 900, 2), dir('Reports', [file('Old report.docx', 45_000, 90)]), file('track.mp3', 4_200_000, 40), file('clip.mp4', 83_000_000, 7)
    ]),
    dir('Documents', [
      dir('Reports', [file('Q1.xlsx', 88_000, 60), file('Q2.xlsx', 91_000, 30)]), dir('Archive'),
      file('Notes.txt', 2_300, 1), file('Budget.xlsx', 54_000, 14), file('Plan v2.docx', 31_000, 20), file('Plan v10.docx', 33_000, 10), file('Plan v3.docx', 32_000, 15),
      file('readme.md', 4_100, 3), file('script.py', 2_000, 5), file('config.json', 800, 5), file('.hidden-notes.txt', 300, 2, true), file('Résumé draft.pdf', 210_000, 44)
    ]),
    dir('Pictures', [dir('Holiday', pictures('Holiday', 40, 7)), ...pictures('Photo', 60, 11)]),
    dir('Music', [file('Song one.mp3', 5_100_000, 100), file('Song two.flac', 31_000_000, 120)]),
    dir('Videos', [file('Recording.mp4', 210_000_000, 8), file('Intro.mkv', 90_000_000, 80)])
  ])
  const c = dir('C:', [
    dir('Users', [demo]),
    dir('Demo data', [
      dir('Big folder', [], { generate: 20_000 }),
      dir('Locked folder', [], { locked: true }),
      dir('Conflicts', [file('Notes.txt', 100, 1), file('Budget.xlsx', 100, 1), dir('Reports', [file('Existing.txt', 10, 1)]), file('Unique.txt', 10, 1)]),
      dir('Empty folder')
    ]),
    dir('Program Files', [dir('Demo app', [file('app.exe', 9_000_000, 200), file('app.dll', 400_000, 200)])])
  ])
  roots.set('c:', c)
  roots.set('d:', dir('D:', [dir('Data', pictures('Scan', 25, 21)), file('backup.zip', 5_000_000_000, 15)]))
  roots.set('e:', dir('E:', [file('usb-file.txt', 100, 1)]))
  return roots
}

const HOME = 'C:\\Users\\Demo'
const ERR_LOCKED = 'Windows does not let you open this folder. Ask the person who owns it for access.'
const ERR_MISSING = 'That folder was not found. It may have been moved or deleted.'

export function makeFakeFiles(): FileManagerApi {
  const roots = buildTree()
  const generated = new Map<string, Node[]>()
  let settings: Settings = { ...DEFAULT_SETTINGS }
  const pinListeners = new Set<(pinned: string[]) => void>()
  let clip: { mode: 'copy' | 'move'; paths: string[] } | null = null
  let watching: string | null = null
  const changed = new Set<(p: string) => void>()
  const progress = new Set<(p: OperationProgress | null) => void>()
  const search = new Set<(b: SearchBatch) => void>()
  let searchToken = 0
  let opSeq = 0
  const cancelled = new Set<string>()
  let currentOp = ''

  const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

  function resolve(path: string): Node | null {
    const crumbs = breadcrumbs(path.trim().replace(/^"|"$/g, ''))
    if (crumbs.length === 0) return null
    let node = roots.get((crumbs[0] as { label: string }).label.toLowerCase()) ?? null
    for (const c of crumbs.slice(1)) {
      if (!node?.kids) return null
      node = node.kids.get(c.label.toLowerCase()) ?? null
    }
    return node
  }

  function kidsOf(node: Node, path: string): Node[] {
    if (node.generate) {
      let list = generated.get(path.toLowerCase())
      if (!list) {
        const rnd = seeded(99)
        const exts = ['jpg', 'png', 'txt', 'json', 'mp4', 'safetensors', 'py', 'zip']
        list = Array.from({ length: node.generate }, (_, i) => file(`Item ${String(i + 1).padStart(5, '0')}.${exts[i % exts.length]}`, Math.floor(1000 + rnd() * 9_000_000), Math.floor(rnd() * 700)))
        generated.set(path.toLowerCase(), list)
      }
      return [...list, ...(node.kids?.values() ?? [])]
    }
    return [...(node.kids?.values() ?? [])]
  }

  function entryOf(n: Node, parent: string): Entry {
    return { name: n.name, path: joinPath(parent, n.name), isFolder: n.folder, isLink: false, hidden: n.hidden === true, size: n.size, modified: n.modified }
  }

  function canonical(path: string): string {
    const crumbs = breadcrumbs(path.trim().replace(/^"|"$/g, ''))
    return crumbs[crumbs.length - 1]?.path ?? path
  }

  function emit(path: string): void {
    for (const l of changed) l(path)
  }

  function uniqueName(parent: Node, base: string, suffix = (n: number) => ` (${n})`): string {
    if (!parent.kids?.has(base.toLowerCase())) return base
    for (let i = 2; i < 1000; i++) {
      const name = `${base}${suffix(i)}`
      if (!parent.kids.has(name.toLowerCase())) return name
    }
    return base
  }

  function clone(n: Node, name: string): Node {
    return { ...n, name, kids: n.kids ? new Map([...n.kids].map(([k, v]) => [k, clone(v, v.name)])) : undefined }
  }

  async function runJob(kind: OperationProgress['kind'], target: string | null, names: string[], work: (i: number) => Problem | null): Promise<{ problems: Problem[]; cancelled: boolean }> {
    const id = `op${++opSeq}`
    currentOp = id
    const problems: Problem[] = []
    const steps = Math.max(1, names.length)
    const totalBytes = 400_000_000
    for (let i = 0; i < steps; i++) {
      if (cancelled.has(id)) break
      for (let tick = 0; tick < 4; tick++) {
        const done = (i + tick / 4) / steps
        for (const l of progress) l({ id, kind, target, current: names[i] ?? '', doneFiles: i, totalFiles: steps, doneBytes: Math.floor(done * totalBytes), totalBytes })
        await wait(kind === 'recycle' ? 40 : 160)
        if (cancelled.has(id)) break
      }
      const p = work(i)
      if (p) problems.push(p)
    }
    const wasCancelled = cancelled.has(id)
    cancelled.delete(id)
    for (const l of progress) l(null)
    return { problems, cancelled: wasCancelled }
  }
  async function doPaste(check: PasteCheck, choice: ConflictChoice): Promise<Result<OperationResult>> {
    const target = resolve(check.target)
    if (!target?.kids) return { ok: false, error: ERR_MISSING }
    const created: string[] = []
    const names = check.sources.map((s) => s.slice(s.lastIndexOf('\\') + 1))
    const conflictNames = new Set(check.conflicts.map((c) => c.name.toLowerCase()))
    const r = await runJob(check.mode, check.target, names, (i) => {
      const src = check.sources[i] as string
      const node = resolve(src)
      const name = names[i] as string
      if (!node) return { path: src, reason: 'It is no longer there.' }
      const dup = conflictNames.has(name.toLowerCase())
      let finalName = name
      if (dup) {
        if (choice === 'skip') return null
        if (choice === 'keep-both' || node.folder) finalName = uniqueName(target, name)
        else target.kids?.delete(name.toLowerCase())
      } else if (check.mode === 'copy' && samePath(dirName(src), check.target)) {
        finalName = uniqueName(target, `${name.replace(/(\.[^.]*)?$/, ' - Copy$1')}`)
      }
      target.kids?.set(finalName.toLowerCase(), clone(node, finalName))
      created.push(joinPath(check.target, finalName))
      if (check.mode === 'move') {
        const parentPath = dirName(src)
        const parent = parentPath ? resolve(parentPath) : null
        parent?.kids?.delete(name.toLowerCase())
        if (parentPath) emit(parentPath)
      }
      return null
    })
    emit(check.target)
    return { ok: true, value: { created, problems: r.problems, cancelled: r.cancelled } }
  }

  function* walk(node: Node, path: string): Generator<Entry> {
    for (const k of kidsOf(node, path)) {
      const e = entryOf(k, path)
      yield e
      if (k.folder && !k.locked && k.kids) yield* walk(k, e.path)
    }
  }

  const api: FileManagerApi = {
    version: 'fake',
    async startFolder() {
      const q = typeof location !== 'undefined' ? new URLSearchParams(location.search).get('start') : null
      return q ?? HOME
    },
    async getSettings() {
      const q = typeof location !== 'undefined' ? new URLSearchParams(location.search) : null
      const theme = q?.get('theme')
      const view = q?.get('view')
      const zoom = Number(q?.get('zoom'))
      return {
        ...settings,
        ...(theme === 'light' || theme === 'dark' ? { theme } : {}),
        ...(view === 'icons' || view === 'details' ? { view } : {}),
        ...([80, 90, 100, 110, 125].includes(zoom) ? { zoom: zoom as Settings['zoom'] } : {})
      }
    },
    async setSettings(change) {
      settings = { ...settings, ...change }
      return settings
    },
    async places(): Promise<Place[]> {
      return [
        { id: 'home', label: 'Home', path: HOME }, { id: 'desktop', label: 'Desktop', path: `${HOME}\\Desktop` },
        { id: 'downloads', label: 'Downloads', path: `${HOME}\\Downloads` }, { id: 'documents', label: 'Documents', path: `${HOME}\\Documents` },
        { id: 'pictures', label: 'Pictures', path: `${HOME}\\Pictures` }, { id: 'music', label: 'Music', path: `${HOME}\\Music` },
        { id: 'videos', label: 'Videos', path: `${HOME}\\Videos` }
      ]
    },
    async drives(): Promise<Drive[]> {
      return [
        { path: 'C:\\', label: 'Local disk', kind: 'fixed', total: 1_000_000_000_000, free: 312_000_000_000 },
        { path: 'D:\\', label: 'Data', kind: 'fixed', total: 2_000_000_000_000, free: 1_900_000_000_000 },
        { path: 'E:\\', label: 'USB drive', kind: 'removable', total: 64_000_000_000, free: 3_000_000_000 },
        { path: 'Z:\\', label: 'Network share', kind: 'network', total: null, free: null }
      ]
    },
    async list(path): Promise<Result<Listing>> {
      await wait(path.includes('Big folder') ? 250 : 80)
      const node = resolve(path)
      if (!node || !node.folder) return { ok: false, error: ERR_MISSING }
      if (node.locked) return { ok: false, error: ERR_LOCKED }
      const p = canonical(path)
      return { ok: true, value: { path: p, parent: dirName(p), entries: kidsOf(node, p).map((k) => entryOf(k, p)) } }
    },
    async watch(path) {
      watching = path
    },
    onFolderChanged(l) {
      changed.add(l)
      return () => changed.delete(l)
    },
    async open(path) {
      const n = resolve(path)
      if (n?.folder) return { ok: true, value: { folder: path } }
      return n ? { ok: true, value: { folder: null } } : { ok: false, error: 'That file is no longer there.' }
    },
    async showInExplorer() {},
    async newWindow() {},
    async thumbnail(path, size, modified) {
      await wait(40 + ((path.length * 37) % 120))
      if ((path.length + (modified ?? 0)) % 11 === 0 || typeof document === 'undefined') return null
      const edge = Math.max(32, Math.round(size / 2))
      const canvas = document.createElement('canvas')
      const tall = [1, 0.56, 1.5, 0.75][path.length % 4] as number // height for a width of 1
      const width = Math.round(edge / Math.max(1, tall))
      const height = Math.round(width * tall)
      canvas.width = width
      canvas.height = height
      const g = canvas.getContext('2d')
      if (!g) return null
      const css = getComputedStyle(document.documentElement)
      let h = 0
      for (const ch of path) h = (h * 31 + ch.charCodeAt(0)) >>> 0
      g.fillStyle = css.getPropertyValue(`--chart-${(h % 6) + 1}`).trim() || css.getPropertyValue('--muted')
      g.fillRect(0, 0, width, height)
      g.fillStyle = css.getPropertyValue('--media-bg').trim()
      g.globalAlpha = 0.35
      g.beginPath()
      g.arc(width * ((h % 7) / 10 + 0.3), height * 0.45, Math.min(width, height) * 0.28, 0, Math.PI * 2)
      g.fill()
      g.fillRect(0, height * 0.75, width, height * 0.25)
      return canvas.toDataURL('image/png')
    },
    async newFolder(parent): Promise<Result<string>> {
      const node = resolve(parent)
      if (!node?.kids) return { ok: false, error: ERR_MISSING }
      const name = uniqueName(node, 'New folder')
      node.kids.set(name.toLowerCase(), dir(name))
      const path = joinPath(canonical(parent), name)
      setTimeout(() => emit(canonical(parent)), 30)
      return { ok: true, value: path }
    },
    async rename(path, newName): Promise<Result<string>> {
      const parentPath = dirName(path)
      const parent = parentPath ? resolve(parentPath) : null
      const node = resolve(path)
      if (!parent?.kids || !node) return { ok: false, error: 'That item is no longer there.' }
      const exists = parent.kids.get(newName.toLowerCase())
      if (exists && exists !== node) return { ok: false, error: `There is already an item named “${newName}” in this folder. Choose another name.` }
      parent.kids.delete(node.name.toLowerCase())
      node.name = newName
      parent.kids.set(newName.toLowerCase(), node)
      setTimeout(() => emit(parentPath as string), 30)
      return { ok: true, value: joinPath(parentPath as string, newName) }
    },
    async clipboardSet(mode, paths) {
      clip = { mode, paths }
      return { ok: true, value: null }
    },
    async copyPathText() {},
    async pasteCheck(target): Promise<Result<PasteCheck | null>> {
      if (!clip) return { ok: true, value: null }
      const node = resolve(target)
      if (!node?.kids) return { ok: false, error: ERR_MISSING }
      const conflicts = clip.paths
        .filter((p) => !samePath(dirName(p), target))
        .map((p) => resolve(p))
        .filter((n): n is Node => n !== null && node.kids?.has(n.name.toLowerCase()) === true)
        .map((n) => ({ name: n.name, isFolder: n.folder }))
      return { ok: true, value: { id: 1, mode: clip.mode, sources: clip.paths, target: canonical(target), conflicts } }
    },
    paste: doPaste,
    async recycle(paths): Promise<Result<OperationResult>> {
      const names = paths.map((p) => p.slice(p.lastIndexOf('\\') + 1))
      const parents = new Set<string>()
      const r = await runJob('recycle', null, names, (i) => {
        const p = paths[i] as string
        const parentPath = dirName(p)
        const parent = parentPath ? resolve(parentPath) : null
        if (!parent?.kids?.has((names[i] as string).toLowerCase())) return { path: p, reason: 'It is no longer there.' }
        if (/^d:/i.test(p)) return { path: p, reason: 'Windows cannot move items on this drive to the Recycle Bin.' }
        parent.kids.delete((names[i] as string).toLowerCase())
        parents.add(parentPath as string)
        return null
      })
      for (const p of parents) emit(p)
      return { ok: true, value: { created: [], problems: r.problems, cancelled: r.cancelled } }
    },
    async cancelOperation() {
      cancelled.add(currentOp)
    },
    onProgress(l) {
      progress.add(l)
      return () => progress.delete(l)
    },
    async searchStart(id, folder, query) {
      const token = ++searchToken
      const node = resolve(folder)
      if (!node) return
      const q = query.toLowerCase()
      let batch: Entry[] = []
      let found = 0
      let limited = false
      const send = (finished: boolean): void => {
        const b: SearchBatch = { id, entries: batch, finished, limited, skippedFolders: finished ? 1 : 0 }
        batch = []
        for (const l of search) l(b)
      }
      let scanned = 0
      for (const e of walk(node, canonical(folder))) {
        if (token !== searchToken) return
        if (++scanned % 400 === 0) await wait(20)
        if (token !== searchToken) return
        if (!e.name.toLowerCase().includes(q)) continue
        batch.push(e)
        found++
        if (found >= SEARCH_LIMIT) {
          limited = true
          break
        }
        if (batch.length >= 250) send(false)
      }
      if (token === searchToken) send(true)
    },
    async searchStop() {
      searchToken++
    },
    onSearch(l) {
      search.add(l)
      return () => search.delete(l)
    },
    async dragOut() {
      return { ok: true, value: null }
    },
    async dragCancel() {},
    pathOf: () => '',
    async dropCheck(paths, target) {
      return { ok: true, value: { id: 1, mode: 'copy', sources: paths, target, conflicts: [] } }
    },
    async setFolderView(folder, view) {
      settings = { ...settings, folderViews: { ...settings.folderViews, [folder.toLowerCase()]: view } }
      return { ok: true, value: null }
    },
    onFolderViews: () => () => undefined,
    async pin(folder, on) {
      settings = { ...settings, pinned: [...settings.pinned.filter((p) => p !== folder), ...(on ? [folder] : [])] }
      pinListeners.forEach((l) => l([...settings.pinned]))
      return { ok: true, value: null }
    },
    onProblems: () => () => undefined,
    onPins(listener) {
      pinListeners.add(listener)
      return () => pinListeners.delete(listener)
    },
    async gitRepo(folder) {
      return /projects/i.test(folder)
    },
    async gitPull(folder) {
      await new Promise((r) => setTimeout(r, 1500))
      return { ok: true, value: { name: folder.slice(folder.lastIndexOf('\\') + 1), commits: 3 } }
    },
    async openHelp() {}
  }
  void watching
  return api
}
