import { existsSync } from 'node:fs'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { GitHubTokenSettings, GitHubTokenStore, NO_ENCRYPTION, TOKEN_REJECTED, type Cipher } from '../src/main/githubToken'

const TOKEN = 'tok_SECRET_123'
type Answer = 'ok' | 'rejected' | 'unreachable'

const reverse = (s: string): string => [...s].reverse().join('')
const cipher: Cipher = {
  isEncryptionAvailable: () => true,
  encryptString: (s) => Buffer.from(reverse(s), 'utf8'),
  decryptString: (b) => reverse(b.toString('utf8'))
}

/** A promise settled from outside: a GitHub check that is still on its way. */
function deferred<T>(): { promise: Promise<T>; resolve: (v: T) => void } {
  let resolve!: (v: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

let dir: string
let file: string

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-token-settings-'))
  file = join(dir, 'github-token.json')
})

afterEach(async () => {
  await rm(dir, { recursive: true, force: true })
})

/** The settings over a real store in the temp folder, with GitHub's check and the token in use faked and recorded. */
function setup(opts: { encryption?: boolean } = {}) {
  const store = new GitHubTokenStore(file, cipher)
  const sets: (string | null)[] = []
  const checks: string[] = []
  let current: string | null = null
  let rejected = false
  let answer: (candidate: string) => Promise<Answer> = async () => 'ok'
  const settings = new GitHubTokenSettings({
    store,
    isEncryptionAvailable: () => opts.encryption ?? true,
    checkToken: (candidate) => {
      checks.push(candidate)
      return answer(candidate)
    },
    setToken: (t) => {
      sets.push(t)
      current = t
      rejected = false
    },
    tokenState: () => ({ active: current !== null && !rejected, rejected })
  })
  return {
    settings,
    store,
    sets,
    checks,
    current: () => current,
    answer: (fn: (candidate: string) => Promise<Answer>) => (answer = fn),
    reject: () => (rejected = true)
  }
}

/** The message `p` fails with. */
async function failure(p: Promise<unknown>): Promise<string> {
  try {
    await p
  } catch (e) {
    return (e as Error).message
  }
  throw new Error('expected the call to fail')
}

describe('GitHubTokenSettings', () => {
  it('loads the saved token at start-up and puts it in use', async () => {
    await new GitHubTokenStore(file, cipher).save(TOKEN)
    const t = setup()
    await t.settings.load()
    expect(t.sets).toEqual([TOKEN])
    expect(t.settings.status()).toEqual({ saved: true, rejected: false, unreadable: false })
  })

  it('says when the saved token could not be read, and Remove clears that', async () => {
    await writeFile(file, 'not json', 'utf8')
    const t = setup()
    await t.settings.load()
    expect(t.sets).toEqual([null])
    expect(t.settings.status()).toEqual({ saved: false, rejected: false, unreadable: true })
    expect(await t.settings.set(null)).toEqual({ saved: false, rejected: false, unreadable: false })
    expect(existsSync(file)).toBe(false)
  })

  it('a slow Save followed by Remove ends removed', async () => {
    const t = setup()
    const gate = deferred<Answer>()
    t.answer(() => gate.promise)
    const save = t.settings.set(TOKEN)
    const remove = t.settings.set(null)
    // Remove waits for the Save still being checked with GitHub.
    await new Promise((r) => setTimeout(r, 20))
    expect(t.sets).toEqual([])
    gate.resolve('ok')
    expect(await save).toMatchObject({ saved: true })
    expect(await remove).toEqual({ saved: false, rejected: false, unreadable: false })
    expect(t.sets).toEqual([TOKEN, null])
    expect(t.current()).toBeNull()
    expect(existsSync(file)).toBe(false)
    expect(t.settings.status().saved).toBe(false)
  })

  it('a slow Save of one token followed by a Save of another ends with the second', async () => {
    const t = setup()
    const gateA = deferred<Answer>()
    t.answer((c) => (c === 'tok_A' ? gateA.promise : Promise.resolve('ok')))
    const a = t.settings.set('tok_A')
    const b = t.settings.set('tok_B')
    await new Promise((r) => setTimeout(r, 20))
    expect(t.checks).toEqual(['tok_A'])
    gateA.resolve('ok')
    await a
    expect(await b).toEqual({ saved: true, rejected: false, unreadable: false })
    expect(t.sets).toEqual(['tok_A', 'tok_B'])
    expect(t.current()).toBe('tok_B')
    expect(await t.store.load()).toEqual({ token: 'tok_B', unreadable: false })
  })

  it('without Windows encryption, asks GitHub nothing and writes nothing', async () => {
    const t = setup({ encryption: false })
    expect(await failure(t.settings.set(TOKEN))).toBe(NO_ENCRYPTION)
    expect(t.checks).toEqual([])
    expect(t.sets).toEqual([])
    expect(existsSync(file)).toBe(false)
  })

  it('a token GitHub rejects leaves the saved one in place and in use', async () => {
    const t = setup()
    await t.settings.set('tok_OLD')
    t.answer(async (c) => (c === TOKEN ? 'rejected' : 'ok'))
    expect(await failure(t.settings.set(TOKEN))).toBe(TOKEN_REJECTED)
    expect(t.sets).toEqual(['tok_OLD'])
    expect(t.current()).toBe('tok_OLD')
    expect(await t.store.load()).toEqual({ token: 'tok_OLD', unreadable: false })
    expect(t.settings.status()).toEqual({ saved: true, rejected: false, unreadable: false })
  })

  it('a token whose format is wrong is not sent to GitHub', async () => {
    const t = setup()
    expect(await failure(t.settings.set(`${TOKEN} extra`))).toMatch(/spaces or unusual characters/)
    expect(await failure(t.settings.set('   '))).toBe('Paste a token first.')
    expect(t.checks).toEqual([])
    expect(existsSync(file)).toBe(false)
  })

  it('saves a token GitHub could not be asked about, and says so', async () => {
    const t = setup()
    t.answer(async () => 'unreachable')
    expect(await t.settings.set(`  ${TOKEN}  `)).toEqual({ saved: true, rejected: false, unreadable: false, unchecked: true })
    expect(t.checks).toEqual([TOKEN])
    expect(t.current()).toBe(TOKEN)
    expect(await t.store.load()).toEqual({ token: TOKEN, unreadable: false })
  })

  it('reports a token GitHub rejected later, and a failed change does not stop the next one', async () => {
    const t = setup()
    await t.settings.set(TOKEN)
    t.reject()
    expect(t.settings.status()).toEqual({ saved: true, rejected: true, unreadable: false })
    t.answer(async () => 'rejected')
    await failure(t.settings.set('tok_BAD'))
    expect(await t.settings.set(null)).toEqual({ saved: false, rejected: false, unreadable: false })
  })

  it('never puts the token in a status or a message', async () => {
    const seen: string[] = []
    const t = setup()
    for (const answer of ['ok', 'unreachable'] as const) {
      t.answer(async () => answer)
      seen.push(JSON.stringify(await t.settings.set(TOKEN)))
    }
    seen.push(JSON.stringify(t.settings.status()))
    t.answer(async () => 'rejected')
    seen.push(await failure(t.settings.set(TOKEN)))
    seen.push(await failure(t.settings.set(`${TOKEN} extra`)))
    seen.push(await failure(setup({ encryption: false }).settings.set(TOKEN)))
    seen.push(JSON.stringify(await t.settings.set(null)))
    expect(seen).toHaveLength(7)
    for (const s of seen) expect(s).not.toContain(TOKEN)
  })
})
