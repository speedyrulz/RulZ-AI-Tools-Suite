// Discover asks Hugging Face for a repository's info only when it needs the answer: not again for each choice of a commit whose
// file list it holds.
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '../src/shared/defaults'
import { DiscoverService } from '../src/main/discover/service'
import { estimateMemory } from '../src/main/models/estimate'
import { buildGguf, fakeHub, LLAMA_KV } from './helpers/discoverFakes'

const REPO = 'acme/model-GGUF'
const GiB = 1024 ** 3
const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

const GGUF = buildGguf(LLAMA_KV, [['token_embd.weight', 0], ['blk.0.attn_q.weight', 512]], 2048)
const QUANTS = ['Q2_K', 'Q3_K_M', 'Q4_K_S', 'Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0', 'F16']

function setup() {
  const root = mkdtempSync(join(tmpdir(), 'rulz-opt-discover-'))
  dirs.push(root)
  mkdirSync(join(root, 'models'))
  const hub = fakeHub({ files: Object.fromEntries(QUANTS.map((q) => [`m-${q}.gguf`, GGUF])) })
  const clock = { now: 1_000_000 }
  const svc = new DiscoverService({
    fetch: hub.fetch,
    hfToken: async () => null,
    userData: join(root, 'data'),
    modelsDir: () => join(root, 'models'),
    defaultLoad: () => ({ ...DEFAULT_LOAD_CONFIG }),
    fit: (m, c) => estimateMemory(m, c, { vramBytes: 24 * GiB, ramBytes: 64 * GiB, gpus: [] }),
    trash: async () => undefined,
    onDownloaded: () => undefined,
    onChange: () => undefined,
    freeBytes: async () => 1e15,
    now: () => clock.now
  })
  const count = (re: RegExp): number => hub.seen.filter((s) => s.host === 'huggingface.co' && re.test(new URL(s.url).pathname)).length
  return { svc, clock, infos: () => count(/^\/api\/models\/acme\/model-GGUF$/), trees: () => count(/\/tree\//) }
}

describe('repository info requests', () => {
  it('one for the repository, none for the verdicts of its choices', async () => {
    const { svc, infos, trees } = setup()
    const r = await svc.repo(REPO)
    expect(r.choices).toHaveLength(QUANTS.length)
    for (const c of r.choices) expect((await svc.verdict({ repo: REPO, revision: r.revision, choiceId: c.id })).basis).toBe('header')
    expect({ infos: infos(), trees: trees() }).toEqual({ infos: 1, trees: 1 })
  })

  it('asks again without a revision, so a new commit is found', async () => {
    const { svc, infos, trees } = setup()
    await svc.repo(REPO)
    await svc.repo(REPO)
    expect({ infos: infos(), trees: trees() }).toEqual({ infos: 2, trees: 1 })
  })

  it('asks again once the list is ten minutes old', async () => {
    const { svc, clock, infos, trees } = setup()
    const r = await svc.repo(REPO)
    clock.now += 10 * 60_000 - 1
    await svc.repo(REPO, r.revision)
    expect({ infos: infos(), trees: trees() }).toEqual({ infos: 1, trees: 1 })
    clock.now += 1
    await svc.repo(REPO, r.revision)
    expect({ infos: infos(), trees: trees() }).toEqual({ infos: 2, trees: 2 })
  })
})
