import { describe, expect, it } from 'vitest'
import type { ProjectFileContent, ProjectFileEntry, ProjectFileListing } from '../src/shared/types'
import { BLOCKED_MESSAGE, LINES_CUT_MESSAGE, MAX_SHOWN_LINES, SKIPPED_MESSAGE, contentMessage, createBrowseStore, crumbs, joinPath, languageOf, limitLines, parentDir, sortEntries, tapEntry, type BrowseDeps } from '../src/lib/browseLogic'
import { isUnknownChannel } from '../src/lib/modeLogic'

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const msg = (e: unknown): string => (e instanceof Error ? e.message : String(e))

describe('paths', () => {
  it('joins and goes up', () => {
    expect(joinPath('', 'a')).toBe('a')
    expect(joinPath('src/lib', 'a.ts')).toBe('src/lib/a.ts')
    expect(parentDir('src/lib')).toBe('src')
    expect(parentDir('src')).toBe('')
    expect(parentDir('')).toBe('')
  })
  it('makes breadcrumbs from the project folder down', () => {
    expect(crumbs('', 'app')).toEqual([{ label: 'app', dir: '' }])
    expect(crumbs('src/lib', 'app')).toEqual([
      { label: 'app', dir: '' },
      { label: 'src', dir: 'src' },
      { label: 'lib', dir: 'src/lib' }
    ])
  })
  it('sorts folders first, then by name ignoring case', () => {
    const e: ProjectFileEntry[] = [
      { name: 'b.txt', kind: 'file' },
      { name: 'Zed', kind: 'folder' },
      { name: 'A.txt', kind: 'file' },
      { name: 'alpha', kind: 'folder' }
    ]
    expect(sortEntries(e).map((x) => x.name)).toEqual(['alpha', 'Zed', 'A.txt', 'b.txt'])
  })
  it('shows at most 5000 lines of a file, and says so', () => {
    expect(limitLines('')).toEqual({ text: '', lines: 0, cut: false })
    expect(limitLines('a')).toEqual({ text: 'a', lines: 1, cut: false })
    expect(limitLines('a\n')).toEqual({ text: 'a\n', lines: 1, cut: false })
    expect(limitLines('a\nb')).toEqual({ text: 'a\nb', lines: 2, cut: false })
    expect(limitLines('a\nb\n', 2)).toEqual({ text: 'a\nb\n', lines: 2, cut: false })
    expect(limitLines('a\nb\nc', 2)).toEqual({ text: 'a\nb\n', lines: 2, cut: true })
    expect(limitLines('\n\n\n', 2)).toEqual({ text: '\n\n', lines: 2, cut: true })
    const exact = 'x\n'.repeat(MAX_SHOWN_LINES)
    expect(limitLines(exact)).toEqual({ text: exact, lines: MAX_SHOWN_LINES, cut: false })
    // A 1 MB file of newlines: 5000 lines, not a million.
    const r = limitLines('\n'.repeat(1_048_576))
    expect(r).toEqual({ text: '\n'.repeat(MAX_SHOWN_LINES), lines: MAX_SHOWN_LINES, cut: true })
    expect(LINES_CUT_MESSAGE).toBe('Showing the first 5000 lines.')
  })
  it('counts "\\r\\n", "\\n" and a lone "\\r" each as one line break', () => {
    expect(limitLines('a\r\nb\r\n')).toEqual({ text: 'a\r\nb\r\n', lines: 2, cut: false })
    expect(limitLines('a\rb\nc\r\nd')).toEqual({ text: 'a\rb\nc\r\nd', lines: 4, cut: false })
    expect(limitLines('a\r\nb\r\nc', 2)).toEqual({ text: 'a\r\nb\r\n', lines: 2, cut: true })
    expect(limitLines('a\r\n', 1)).toEqual({ text: 'a\r\n', lines: 1, cut: false })
    // A 1 MB file of lone carriage returns: 5000 lines, not a million.
    expect(limitLines('\r'.repeat(1_048_576))).toEqual({ text: '\r'.repeat(MAX_SHOWN_LINES), lines: MAX_SHOWN_LINES, cut: true })
    expect(limitLines('\r\n'.repeat(MAX_SHOWN_LINES + 1)).text).toBe('\r\n'.repeat(MAX_SHOWN_LINES))
  })
  it('picks a language from the file name', () => {
    expect(languageOf('src/a.ts')).toBe('ts')
    expect(languageOf('x/b.yml')).toBe('yaml')
    expect(languageOf('Dockerfile')).toBe('dockerfile')
    expect(languageOf('.gitignore')).toBeUndefined()
    expect(languageOf('LICENSE')).toBeUndefined()
  })
})

describe('what a tap does and what a file says', () => {
  it('enters folders and reads files', () => {
    expect(tapEntry('src', { name: 'lib', kind: 'folder' })).toEqual({ action: 'enter', dir: 'src/lib' })
    expect(tapEntry('', { name: 'a.ts', kind: 'file', size: 3 })).toEqual({ action: 'read', path: 'a.ts' })
  })
  it('refuses blocked and skipped entries with the sentences', () => {
    expect(tapEntry('', { name: '.env', kind: 'file', blocked: true })).toEqual({ action: 'say', message: BLOCKED_MESSAGE })
    expect(tapEntry('', { name: 'node_modules', kind: 'folder', skipped: true })).toEqual({ action: 'say', message: SKIPPED_MESSAGE })
    expect(BLOCKED_MESSAGE).toBe("This file may hold keys or passwords, so it isn't shown on the phone.")
    expect(SKIPPED_MESSAGE).toBe("Installed or generated files aren't shown.")
  })
  it('words files that are not shown as text', () => {
    expect(contentMessage({ path: 'a', size: 1, kind: 'text', text: 'x' })).toBeNull()
    expect(contentMessage({ path: 'a', size: 1, kind: 'binary' })).toBe('Not a text file.')
    expect(contentMessage({ path: 'a', size: 2 * 1024 * 1024, kind: 'tooLarge' })).toBe('Too large to show on the phone (over 1 MB). This file is 2 MB.')
    expect(contentMessage({ path: 'a', size: 1, kind: 'blocked' })).toBe(BLOCKED_MESSAGE)
  })
})

function fake(opts: { list?: (project: string, dir: string) => Promise<ProjectFileListing>; read?: (project: string, path: string) => Promise<ProjectFileContent> } = {}) {
  const calls: string[] = []
  const deps: BrowseDeps = {
    list: (p, d) => {
      calls.push(`list ${p} ${d}`)
      return opts.list ? opts.list(p, d) : Promise.resolve({ dir: d, entries: [{ name: 'x', kind: 'file' }] })
    },
    read: (p, path) => {
      calls.push(`read ${p} ${path}`)
      return opts.read ? opts.read(p, path) : Promise.resolve({ path, size: 1, kind: 'text', text: 'x' })
    },
    isUnknown: isUnknownChannel,
    isConnection: (e) => /connection|Not connected|took too long/i.test(msg(e)),
    message: msg
  }
  return { store: createBrowseStore(deps), calls }
}

const scope = { computer: 'c1', project: 'P1' }

describe('probe', () => {
  it('shows the tab for a computer that answers', async () => {
    const { store } = fake()
    store.getState().setScope(scope)
    await store.getState().probe(scope)
    expect(store.getState().supported.c1).toBe(true)
    // The probe's own answer is the project folder's list.
    expect(store.getState().listing?.entries).toHaveLength(1)
  })
  it('hides the tab for an older computer (Unknown request)', async () => {
    const { store } = fake({ list: () => Promise.reject(new Error('Unknown request: files:list')) })
    store.getState().setScope(scope)
    await store.getState().probe(scope)
    expect(store.getState().supported.c1).toBe(false)
  })
  it('does not decide on a dropped connection, but does on the computer\'s own refusal', async () => {
    const a = fake({ list: () => Promise.reject(new Error('Not connected')) })
    a.store.getState().setScope(scope)
    await a.store.getState().probe(scope)
    expect(a.store.getState().supported.c1).toBeUndefined()
    const b = fake({ list: () => Promise.reject(new Error('Open this project once on the computer to browse its files from the phone.')) })
    b.store.getState().setScope(scope)
    await b.store.getState().probe(scope)
    expect(b.store.getState().supported.c1).toBe(true)
  })
  it('is asked again while the answer is no', async () => {
    let n = 0
    const { store } = fake({ list: (_p, d) => (n++ === 0 ? Promise.reject(new Error('Unknown request')) : Promise.resolve({ dir: d, entries: [] })) })
    store.getState().setScope(scope)
    await store.getState().probe(scope)
    expect(store.getState().supported.c1).toBe(false)
    await store.getState().probe(scope)
    expect(store.getState().supported.c1).toBe(true)
  })
})

describe('browsing', () => {
  it('goes into a folder, up, and shows the computer\'s error with a retry', async () => {
    let fail = true
    const { store, calls } = fake({
      list: async (_p, d) => {
        if (d === 'bad' && fail) throw new Error('Open this project once on the computer to browse its files from the phone.')
        return { dir: d, entries: [{ name: 'b', kind: 'file' }, { name: 'a', kind: 'folder' }] }
      }
    })
    store.getState().setScope(scope)
    await store.getState().go('src')
    expect(store.getState().dir).toBe('src')
    expect(store.getState().listing?.entries.map((e) => e.name)).toEqual(['a', 'b'])
    expect(store.getState().back()).toBe(true)
    await tick()
    expect(store.getState().dir).toBe('')
    expect(store.getState().back()).toBe(false)
    await store.getState().go('bad')
    expect(store.getState().error).toBe('Open this project once on the computer to browse its files from the phone.')
    fail = false
    await store.getState().reload()
    expect(store.getState().error).toBe('')
    expect(calls.filter((c) => c === 'list P1 bad')).toHaveLength(2)
  })
  it('back closes an open file before going up a folder', async () => {
    const { store } = fake()
    store.getState().setScope(scope)
    await store.getState().go('src')
    await store.getState().openFile('src/a.ts')
    expect(store.getState().file?.state).toBe('ready')
    expect(store.getState().back()).toBe(true)
    expect(store.getState().file).toBeNull()
    expect(store.getState().dir).toBe('src')
  })
  it('keeps a read error for Try again', async () => {
    let fail = true
    const { store } = fake({ read: async (_p, path) => { if (fail) throw new Error('took too long'); return { path, size: 1, kind: 'text', text: 'ok' } } })
    store.getState().setScope(scope)
    await store.getState().openFile('a.ts')
    expect(store.getState().file).toEqual({ path: 'a.ts', state: 'error', error: 'took too long' })
    fail = false
    await store.getState().retryFile()
    expect(store.getState().file?.state).toBe('ready')
  })
})

describe('late answers', () => {
  it('drops a list for a project left meanwhile', async () => {
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    const { store } = fake({ list: async (p, d) => { if (p === 'P1') await gate; return { dir: d, entries: [{ name: p, kind: 'file' }] } } })
    store.getState().setScope(scope)
    const slow = store.getState().go('')
    store.getState().setScope({ computer: 'c1', project: 'P2' })
    await store.getState().go('')
    release()
    await slow
    expect(store.getState().listing?.entries[0].name).toBe('P2')
  })
  it('drops a list for a folder left meanwhile', async () => {
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    const { store } = fake({ list: async (_p, d) => { if (d === 'slow') await gate; return { dir: d, entries: [{ name: d || 'root', kind: 'file' }] } } })
    store.getState().setScope(scope)
    const slow = store.getState().go('slow')
    await store.getState().go('')
    release()
    await slow
    expect(store.getState().dir).toBe('')
    expect(store.getState().listing?.entries[0].name).toBe('root')
  })
  it('drops a file read after the file was closed or the project changed', async () => {
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    const { store } = fake({ read: async (_p, path) => { await gate; return { path, size: 1, kind: 'text', text: 'late' } } })
    store.getState().setScope(scope)
    const p = store.getState().openFile('a.ts')
    store.getState().setScope({ computer: 'c1', project: 'P2' })
    release()
    await p
    expect(store.getState().file).toBeNull()
  })
  it('drops the old entries as soon as another folder is asked for (entering, going up, a breadcrumb)', async () => {
    let release!: () => void
    let gate = Promise.resolve()
    const { store } = fake({ list: async (_p, d) => { await gate; return { dir: d, entries: [{ name: `in-${d || 'root'}`, kind: 'file' }] } } })
    store.getState().setScope(scope)
    await store.getState().go('src')
    gate = new Promise<void>((r) => (release = r))
    // Entering a folder: while its list is on the way, nothing of the old folder can be tapped.
    const entering = store.getState().go('src/lib')
    expect(store.getState().dir).toBe('src/lib')
    expect(store.getState().listing).toBeNull()
    expect(store.getState().loading).toBe(true)
    release()
    await entering
    expect(store.getState().listing?.entries[0].name).toBe('in-src/lib')
    // Up one folder (the back button) and a breadcrumb do the same.
    gate = new Promise<void>((r) => (release = r))
    expect(store.getState().back()).toBe(true)
    expect(store.getState().dir).toBe('src')
    expect(store.getState().listing).toBeNull()
    release()
    await tick()
    expect(store.getState().listing?.entries[0].name).toBe('in-src')
    gate = new Promise<void>((r) => (release = r))
    const crumb = store.getState().go('')
    expect(store.getState().listing).toBeNull()
    release()
    await crumb
    expect(store.getState().listing?.entries[0].name).toBe('in-root')
    // Try again in the same folder keeps what is showing.
    gate = new Promise<void>((r) => (release = r))
    const again = store.getState().reload()
    expect(store.getState().listing?.entries[0].name).toBe('in-root')
    release()
    await again
  })
  it('resets to the project folder when the project changes', async () => {
    const { store } = fake()
    store.getState().setScope(scope)
    await store.getState().go('src/lib')
    store.getState().setScope({ computer: 'c1', project: 'P2' })
    expect(store.getState().dir).toBe('')
    expect(store.getState().listing).toBeNull()
  })
})
