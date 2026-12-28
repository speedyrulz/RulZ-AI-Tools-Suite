// One-off check on a real Windows (removed again before the merge): how often an update of a watched document folder is
// lost, and why. Copied into apps/rulz-llm-suite/tests by .github/workflows/tmp-rag-watch.yml.
import { appendFileSync, mkdirSync, mkdtempSync, promises as fs, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { it, vi } from 'vitest'
import { normalize, type Embedder } from '../src/main/rag/embedder'
import { RagService } from '../src/main/rag/service'

const refused: Record<string, number> = {}
const real = fs.rename.bind(fs)
vi.spyOn(fs, 'rename').mockImplementation(async (from, to) => {
  try {
    return await real(from, to)
  } catch (e) {
    const what = `${(e as NodeJS.ErrnoException).code} ${basename(String(to))}`
    refused[what] = (refused[what] ?? 0) + 1
    throw e
  }
})
const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

async function one(poll: number): Promise<string> {
  const root = mkdtempSync(join(tmpdir(), 'rulz-rag-watch-'))
  const docs = join(root, 'docs')
  mkdirSync(docs)
  writeFileSync(join(docs, 'a.txt'), 'plain notes')
  mkdirSync(join(root, 'v1.2'))
  writeFileSync(join(root, 'v1.2', 'b.txt'), 'more notes')
  const embedder: Embedder = { name: () => 'one', dispose: () => undefined, embed: async (texts) => texts.map(() => normalize([1, 0])) }
  const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined, watch: true })
  const inner = s as unknown as { reindexSoon: (id: string) => void; reindex: (id: string) => void }
  let events = 0
  let updates = 0
  const soon = inner.reindexSoon.bind(s)
  inner.reindexSoon = (id) => (events++, soon(id))
  const reindex = inner.reindex.bind(s)
  inner.reindex = (id) => (updates++, reindex(id))
  const files = async (): Promise<string> => (await s.search([s.list()[0].id], 'notes', 9)).map((h) => h.file).sort().join()
  const until = async (want: string): Promise<string> => {
    events = updates = 0
    for (const end = Date.now() + 15_000; Date.now() < end; await sleep(poll)) if ((await files()) === want) return ''
    return `lost: error=${s.list()[0].error?.replace(/'.*/, '') ?? 'none'} events=${events > 0} updates=${updates}`
  }
  try {
    await s.add(docs)
    await s.idle()
    renameSync(join(root, 'v1.2'), join(docs, 'v1.2'))
    const first = await until('a.txt,v1.2/b.txt')
    if (first) return `move in ${first}`
    renameSync(join(docs, 'v1.2'), join(docs, 'v1.3'))
    const second = await until('a.txt,v1.3/b.txt')
    return second ? `rename ${second}` : 'ok'
  } finally {
    s.dispose()
    await s.idle()
    rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  }
}

for (const [name, poll, rounds] of [['as in the test (100 ms)', 100, 4], ['one search after the other', 0, 2]] as const) {
  it(name, async () => {
    const out: Record<string, number> = {}
    for (let i = 0; i < rounds; i++) {
      for (const r of await Promise.all(Array.from({ length: 25 }, () => one(poll).catch((e: Error) => `threw ${e.message.replace(/'.*/, '')}`)))) out[r] = (out[r] ?? 0) + 1
    }
    appendFileSync('rag-watch.txt', `RESULT ${process.env.CODE}, ${name}: ${JSON.stringify(out)} refused renames: ${JSON.stringify(refused)}\n`)
    for (const k of Object.keys(refused)) delete refused[k]
  }, 400_000)
}
