// Undo after made-up tasks (the same ones every time): what the restore point has comes back exactly, what it
// left out (a video over 50 MB, a big ignored folder) is never deleted, and the tasks' new files go.
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, statSync, truncateSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { expect, it } from 'vitest'
import { GitSnapshots } from '../src/main/project/snapshots'

const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

/** The files under a folder, with forward slashes, without those of git repositories. */
const filesOf = (root: string, dir = ''): string[] =>
  readdirSync(join(root, dir), { withFileTypes: true }).flatMap((e) => {
    const rel = dir ? `${dir}/${e.name}` : e.name
    if (e.name === '.git') return []
    return e.isDirectory() ? filesOf(root, rel) : [rel]
  })
const contentOf = (path: string): string => (statSync(path).size > 1e6 ? `${statSync(path).size} bytes` : readFileSync(path, 'utf8'))

/** Runs one or two made-up tasks and undoes them; returns what is wrong afterwards. */
async function tryOut(seed: number): Promise<string[]> {
  let x = seed * 7919
  const random = (n: number): number => {
    x = (Math.imul(x, 1103515245) + 12345) & 0x7fffffff
    return (x >> 8) % n
  }
  const base = mkdtempSync(join(tmpdir(), 'rulz-undo-random-'))
  const root = join(base, 'project')
  const write = (rel: string, text: string): void => {
    mkdirSync(dirname(join(root, rel)), { recursive: true })
    writeFileSync(join(root, rel), text)
  }
  const has = (rel: string): boolean => existsSync(join(root, rel))
  try {
    const start: [string, string][] = [['.gitignore', 'photos/\n.env\n'], ['.env', 'K=1'], ['src/a.js', 'a'], ['src/__init__.py', ''], ['src/b/c.js', 'cc'], ['v.mp4', 'v']]
    for (const [rel, text] of start) write(rel, text)
    const bigFolder = random(2) === 1
    for (let i = 0; i < (bigFolder ? 1010 : 5); i++) write(`photos/${i}.txt`, i % 3 ? `p${i}` : '')
    truncateSync(join(root, 'v.mp4'), 52 * 1024 * 1024)
    if (random(2)) {
      write('lib/x.js', 'x')
      execFileSync('git', ['init', '-q', join(root, 'lib')])
    }
    const git = new GitSnapshots(join(base, 'restore.git'), root)
    const points: { snapshot: Awaited<ReturnType<typeof git.begin>>; before: Map<string, string> }[] = []
    const log: string[] = []
    /** Files the tasks deleted or wrote over themselves. */
    const touched = new Set<string>()
    for (let t = 1 + random(2); t > 0; t--) {
      await wait(20)
      const snapshot = await git.begin('t', 'task')
      points.push({ snapshot, before: new Map(filesOf(root).map((f) => [f, contentOf(join(root, f))])) })
      await wait(20)
      for (let k = 1 + random(4); k > 0; k--) {
        const files = filesOf(root)
        const file = files[random(files.length)]
        const step = ['new', 'delete', 'edit', 'shrink', 'gitignore', 'move', 'thin out'][random(7)]
        log.push(`${step} ${file}`)
        if (step === 'new') write(`new${random(9)}/${k}.txt`, `n${seed}${k}`)
        else if (step === 'delete' || (step === 'edit' && file !== 'v.mp4')) {
          touched.add(file)
          if (step === 'delete') rmSync(join(root, file))
          else write(file, `edit${k}`)
        } else if (step === 'shrink' && has('v.mp4')) truncateSync(join(root, 'v.mp4'), 1000)
        else if (step === 'gitignore') write('.gitignore', random(2) ? '' : '*.zip\n')
        else if (step === 'move' && has('photos') && !has('pics')) renameSync(join(root, 'photos'), join(root, 'pics'))
        else if (step === 'thin out' && bigFolder) {
          for (let i = 0; i < 20; i++) {
            if (!has(`photos/${i}.txt`)) continue
            rmSync(join(root, `photos/${i}.txt`))
            touched.add(`photos/${i}.txt`)
          }
        }
      }
    }
    const { snapshot, before } = points[random(points.length)]
    await git.restore(snapshot, 'undo')
    const wrong: string[] = []
    for (const [file, text] of before) {
      const leftOut = file === 'v.mp4' || (bigFolder && file.startsWith('photos/'))
      const moved = file.replace(/^photos/, 'pics')
      if (!leftOut) {
        if (!has(file) || contentOf(join(root, file)) !== text) wrong.push(`${file} did not come back`)
      } else if (!has(file) && !has(moved) && !touched.has(file) && !touched.has(moved)) wrong.push(`${file} is lost`)
    }
    for (const file of filesOf(root)) if (/^new\d/.test(file) && !before.has(file)) wrong.push(`${file} stayed`)
    return wrong.map((w) => `seed ${seed}: ${w} [${log.join(', ')}]`)
  } finally {
    rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
  }
}

const first = Number(process.env.UNDO_SEED ?? 1)
const count = Number(process.env.UNDO_SEEDS ?? 16)
it('Undo after made-up tasks loses nothing', { timeout: 300_000 }, async () => {
  const wrong: string[] = []
  for (let seed = first; seed < first + count; seed++) wrong.push(...(await tryOut(seed)))
  expect(wrong.slice(0, 10)).toEqual([])
})
