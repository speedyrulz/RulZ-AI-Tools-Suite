// Settings' Keys section (src/main/keys.ts). Every test runs in a temporary folder used as the home folder, with a
// plain object as the environment, and through a file layer that refuses any path outside that folder: the real key
// files in the user's profile are never read, written or deleted.
import * as realFs from 'node:fs/promises'
import { mkdtemp, readdir, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { KeyResult, KeysStatus } from '@shared/ipc'
import {
  CIVITAI_FORMAT_REFUSAL,
  createKeyStores,
  HF_ORG_REFUSAL,
  hfTokenPath,
  LINK_NOTE,
  VAST_OLD_NOTE,
  type KeyFs,
  type KeyStoreDeps
} from '../src/main/keys'

/** A value no text should ever hold (it also has the Civitai format). */
const SECRET = 'SeCrEt_Zq9x8w7v6u5t4s3r2'
const SECRET2 = 'OtherKey-Yp1o2i3u4y5t6r7e'

let root: string
let home: string
let touched: string[]

/** node:fs/promises, refusing any path outside the temporary folder (and noting each path it is given). */
function guardedFs(overrides: Partial<Record<keyof KeyFs, unknown>> = {}): KeyFs {
  const inside = (p: unknown): void => {
    if (typeof p !== 'string') return
    touched.push(p)
    const full = resolve(p).toLowerCase()
    if (!full.startsWith(root.toLowerCase())) throw new Error(`test file layer: a path outside the test folder: ${p}`)
  }
  const names = ['realpath', 'lstat', 'stat', 'readlink', 'mkdir', 'open', 'rename', 'unlink', 'readFile', 'chmod', 'readdir'] as const
  const out: Record<string, unknown> = {}
  for (const name of names) {
    const fn = (overrides[name] ?? realFs[name]) as (...a: unknown[]) => Promise<unknown>
    out[name] = async (...args: unknown[]) => {
      inside(args[0])
      if (name === 'rename') inside(args[1])
      return fn(...args)
    }
  }
  return out as unknown as KeyFs
}

function stores(env: Record<string, string | undefined> = {}, extra: Partial<KeyStoreDeps> = {}) {
  return createKeyStores({ home, env, fs: guardedFs(), sleep: async () => undefined, ...extra })
}

const hfFile = (): string => join(home, '.cache', 'huggingface', 'token')
const vastFile = (): string => join(home, '.config', 'vastai', 'vast_api_key')
const vastOld = (): string => join(home, '.vast_api_key')
const civitaiFile = (): string => join(home, '.rulztrainer', 'civitai_token.json')

async function put(file: string, text: string): Promise<void> {
  await realFs.mkdir(join(file, '..'), { recursive: true })
  await realFs.writeFile(file, text, 'utf8')
}
const read = (file: string): Promise<string> => readFile(file, 'utf8')
async function missing(file: string): Promise<boolean> {
  return realFs.access(file).then(
    () => false,
    () => true
  )
}

/** Every text a result or a status holds. */
function texts(x: KeyResult | KeysStatus): string {
  return JSON.stringify(x)
}

/** Every file below a folder, temporary ones included. */
async function allFiles(dir: string): Promise<string[]> {
  const out: string[] = []
  for (const e of await readdir(dir, { withFileTypes: true, recursive: true })) {
    if (!e.isDirectory()) out.push(join(e.parentPath, e.name))
  }
  return out
}

/** Makes a file link, or null where this Windows account may not (no Developer Mode, not admin). */
async function fileLink(target: string, link: string): Promise<boolean> {
  try {
    await realFs.symlink(target, link, 'file')
    return true
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === 'EPERM') return false
    throw e
  }
}

beforeEach(async () => {
  // (its real path: a short 8.3 name would not match the paths links resolve to)
  root = await realFs.realpath(await mkdtemp(join(tmpdir(), 'rulz-keys-')))
  home = join(root, 'home')
  await realFs.mkdir(home)
  touched = []
})

afterEach(async () => {
  // every path the stores were given lay inside the test folder
  for (const p of touched) expect(resolve(p).toLowerCase().startsWith(root.toLowerCase())).toBe(true)
  await rm(root, { recursive: true, force: true })
})

describe('Hugging Face token', () => {
  it('reads HF_TOKEN, then HUGGING_FACE_HUB_TOKEN (non-blank), then the file', async () => {
    await put(hfFile(), SECRET)
    expect((await stores({ HF_TOKEN: 'x1', HUGGING_FACE_HUB_TOKEN: 'x2' }).status()).hf).toEqual({
      set: true,
      from: 'env',
      envName: 'HF_TOKEN',
      line: 'Hugging Face token: from HF_TOKEN'
    })
    expect((await stores({ HF_TOKEN: '  ', HUGGING_FACE_HUB_TOKEN: 'x2' }).status()).hf).toMatchObject({
      from: 'env',
      envName: 'HUGGING_FACE_HUB_TOKEN',
      line: 'Hugging Face token: from HUGGING_FACE_HUB_TOKEN'
    })
    const st = await stores({ HF_TOKEN: '' }).status()
    expect(st.hf).toEqual({ set: true, from: 'saved', line: 'Hugging Face token: saved on this PC' })
    expect(texts(st)).not.toContain(SECRET)
  })

  it('a missing or blank file is not set', async () => {
    expect((await stores().status()).hf).toEqual({ set: false, from: null, line: 'Hugging Face token: not set' })
    await put(hfFile(), ' \r\n\t')
    expect((await stores().status()).hf.set).toBe(false)
  })

  it('finds the file: HF_TOKEN_PATH, then HF_HOME, then XDG_CACHE_HOME, then ~/.cache', () => {
    const custom = join(root, 'custom')
    expect(hfTokenPath(home, {})).toBe(join(home, '.cache', 'huggingface', 'token'))
    expect(hfTokenPath(home, { XDG_CACHE_HOME: join(root, 'xdg') })).toBe(join(root, 'xdg', 'huggingface', 'token'))
    expect(hfTokenPath(home, { XDG_CACHE_HOME: join(root, 'xdg'), HF_HOME: join(root, 'hfhome') })).toBe(join(root, 'hfhome', 'token'))
    expect(
      hfTokenPath(home, { XDG_CACHE_HOME: join(root, 'xdg'), HF_HOME: join(root, 'hfhome'), HF_TOKEN_PATH: join(custom, 'tok') })
    ).toBe(join(custom, 'tok'))
    // empty values count as unset
    expect(hfTokenPath(home, { HF_TOKEN_PATH: '', HF_HOME: '', XDG_CACHE_HOME: '' })).toBe(hfFile())
  })

  it('expands ~ and %VAR% (also in HF_HOME and XDG_CACHE_HOME); unknown variables stay', () => {
    expect(hfTokenPath(home, { HF_TOKEN_PATH: '~/keys/tok' })).toBe(join(home, 'keys', 'tok'))
    expect(hfTokenPath(home, { HF_TOKEN_PATH: '%KEYDIR%/tok', KEYDIR: join(root, 'k') })).toBe(join(root, 'k', 'tok'))
    expect(hfTokenPath(home, { HF_HOME: '~/hf' })).toBe(join(home, 'hf', 'token'))
    expect(hfTokenPath(home, { HF_HOME: '%HFD%', HFD: join(root, 'h') })).toBe(join(root, 'h', 'token'))
    expect(hfTokenPath(home, { XDG_CACHE_HOME: '~/cache' })).toBe(join(home, 'cache', 'huggingface', 'token'))
    expect(hfTokenPath(home, { HF_TOKEN_PATH: join(root, '%NOPE%', 'tok') })).toBe(join(root, '%NOPE%', 'tok'))
  })

  it('saves the token alone, no newline, where HF_HOME says, and status then finds it', async () => {
    const env = { HF_HOME: join(root, 'hfhome') }
    const r = await stores(env).save('hf', `  ${SECRET}\n`)
    expect(r).toEqual({ ok: true, message: 'Hugging Face token saved on this PC (not checked online).' })
    expect(await read(join(root, 'hfhome', 'token'))).toBe(SECRET)
    expect(await missing(hfFile())).toBe(true)
    expect((await stores(env).status()).hf.from).toBe('saved')
  })

  it('saves to HF_TOKEN_PATH, making missing folders, and replaces an older file', async () => {
    const file = join(root, 'a', 'b', 'tok')
    const s = stores({ HF_TOKEN_PATH: file })
    expect((await s.save('hf', SECRET2)).ok).toBe(true)
    expect((await s.save('hf', SECRET)).ok).toBe(true)
    expect(await read(file)).toBe(SECRET)
    expect((await allFiles(root)).filter((f) => f.endsWith('.tmp'))).toEqual([])
  })

  it('saves while HF_TOKEN is set, and says the environment value is still used', async () => {
    const r = await stores({ HF_TOKEN: 'x' }).save('hf', SECRET)
    expect(r).toEqual({
      ok: true,
      message: 'Hugging Face token saved on this PC (not checked online). HF_TOKEN in the environment is still used instead of it.'
    })
    expect(await read(hfFile())).toBe(SECRET)
  })

  it('refuses an organization token', async () => {
    const r = await stores().save('hf', `api_org_${SECRET}`)
    expect(r).toEqual({ ok: false, message: HF_ORG_REFUSAL })
    expect(texts(r)).not.toContain(SECRET)
    expect(await missing(hfFile())).toBe(true)
  })

  it('removes the saved file; refuses while the environment has one', async () => {
    await put(hfFile(), SECRET)
    const refused = await stores({ HUGGING_FACE_HUB_TOKEN: 'x' }).clear('hf')
    expect(refused).toEqual({
      ok: false,
      message:
        'The Hugging Face token comes from HUGGING_FACE_HUB_TOKEN in the environment; it cannot be removed here. Remove that variable where it is set.'
    })
    expect(await read(hfFile())).toBe(SECRET)
    expect(await stores().clear('hf')).toEqual({ ok: true, message: 'Saved Hugging Face token removed.' })
    expect(await missing(hfFile())).toBe(true)
    expect(await stores().clear('hf')).toEqual({ ok: true, message: 'No saved Hugging Face token to remove.' })
  })
})

describe('vast.ai API key', () => {
  it('reads VAST_API_KEY, then the CLI file, then the old ~/.vast_api_key', async () => {
    await put(vastOld(), SECRET)
    expect((await stores().status()).vast).toEqual({
      set: true,
      from: 'old',
      line: 'vast.ai API key: saved on this PC (the old ~/.vast_api_key)'
    })
    await put(vastFile(), SECRET2)
    expect((await stores().status()).vast).toEqual({
      set: true,
      from: 'saved',
      line: "vast.ai API key: saved on this PC (the vastai CLI's key file)"
    })
    const st = await stores({ VAST_API_KEY: 'x' }).status()
    expect(st.vast).toEqual({ set: true, from: 'env', envName: 'VAST_API_KEY', line: 'vast.ai API key: from VAST_API_KEY' })
    expect(texts(st)).not.toContain(SECRET)
    expect(texts(st)).not.toContain(SECRET2)
    expect((await stores({ VAST_API_KEY: ' ' }).status()).vast.from).toBe('saved')
  })

  it('readVast gives the key of the place status names, trimmed', async () => {
    expect(await stores().readVast()).toBeNull()
    await put(vastOld(), `  ${SECRET}\r\n`)
    expect(await stores().readVast()).toBe(SECRET)
    await put(vastFile(), ' \n')
    expect(await stores().readVast()).toBe(SECRET)
    await put(vastFile(), `${SECRET2}\n`)
    expect(await stores().readVast()).toBe(SECRET2)
    expect(await stores({ VAST_API_KEY: '  ' }).readVast()).toBe(SECRET2)
    expect(await stores({ VAST_API_KEY: ' env-key ' }).readVast()).toBe('env-key')
  })

  it('readVast gives null, not the next place, when the first one holds no usable key', async () => {
    await put(vastOld(), SECRET)
    for (const bad of ['two words', 'two\nlines', 'x'.repeat(513), 'caf\u00e9']) {
      expect(await stores({ VAST_API_KEY: bad }).readVast(), bad).toBeNull()
      await put(vastFile(), bad)
      expect(await stores().readVast(), bad).toBeNull()
    }
  })

  it('readVast never throws: a file that cannot be read counts as none', async () => {
    const readFile = async (): Promise<never> => {
      throw Object.assign(new Error(`EBUSY ${SECRET}`), { code: 'EBUSY' })
    }
    expect(await stores({}, { fs: guardedFs({ readFile }) }).readVast()).toBeNull()
  })

  it('not set without any', async () => {
    expect((await stores().status()).vast).toEqual({ set: false, from: null, line: 'vast.ai API key: not set' })
  })

  it("saves the key alone in the vastai CLI's file", async () => {
    const r = await stores().save('vast', SECRET)
    expect(r).toEqual({ ok: true, message: "vast.ai API key saved on this PC (the vastai CLI's key file; not checked online)." })
    expect(await read(vastFile())).toBe(SECRET)
    expect(await missing(vastOld())).toBe(true)
    const env = await stores({ VAST_API_KEY: 'x' }).save('vast', SECRET2)
    expect(env.message).toBe(
      "vast.ai API key saved on this PC (the vastai CLI's key file; not checked online). VAST_API_KEY in the environment is still used instead of it."
    )
    expect(await read(vastFile())).toBe(SECRET2)
  })

  it('removes only the CLI file and says when the old file still holds a key', async () => {
    await put(vastFile(), SECRET)
    await put(vastOld(), SECRET2)
    const r = await stores().clear('vast')
    expect(r).toEqual({
      ok: true,
      message: 'Saved vast.ai API key removed: the vastai CLI and the other RulZ apps no longer have it.' + VAST_OLD_NOTE
    })
    expect(await missing(vastFile())).toBe(true)
    expect(await read(vastOld())).toBe(SECRET2)
    expect(await stores().clear('vast')).toEqual({ ok: true, message: 'No saved vast.ai API key to remove.' + VAST_OLD_NOTE })
    expect(await read(vastOld())).toBe(SECRET2)
  })

  it('refuses removal while VAST_API_KEY is set', async () => {
    await put(vastFile(), SECRET)
    expect(await stores({ VAST_API_KEY: 'x' }).clear('vast')).toEqual({
      ok: false,
      message:
        'The vast.ai API key comes from VAST_API_KEY in the environment; it cannot be removed here. Remove that variable where it is set.'
    })
    expect(await read(vastFile())).toBe(SECRET)
  })

  it('warns about a key file under XDG_CONFIG_HOME only when it holds text and is another file', async () => {
    const xdg = join(root, 'xdg')
    const xdgFile = join(xdg, 'vastai', 'vast_api_key')
    expect((await stores({ XDG_CONFIG_HOME: xdg }).status()).vast.warning).toBeUndefined()
    await put(xdgFile, '  \n')
    expect((await stores({ XDG_CONFIG_HOME: xdg }).status()).vast.warning).toBeUndefined()
    await put(xdgFile, SECRET)
    const st = await stores({ XDG_CONFIG_HOME: xdg }).status()
    expect(st.vast.warning).toBe(
      `XDG_CONFIG_HOME's key file (${xdgFile}) holds a key too: the Training Captioner, LLM Suite and Huggingface Manager read that file first, so they may use a different key.`
    )
    expect(texts(st)).not.toContain(SECRET)
    // VAST_API_KEY set: those apps use it before any file, so no warning
    expect((await stores({ XDG_CONFIG_HOME: xdg, VAST_API_KEY: 'k'.repeat(32) }).status()).vast.warning).toBeUndefined()
    // XDG_CONFIG_HOME = ~/.config: the same file as the CLI's, no warning
    await put(vastFile(), SECRET)
    expect((await stores({ XDG_CONFIG_HOME: join(home, '.config') }).status()).vast).toEqual({
      set: true,
      from: 'saved',
      line: "vast.ai API key: saved on this PC (the vastai CLI's key file)"
    })
  })

  it('never writes or deletes the XDG file', async () => {
    const xdg = join(root, 'xdg')
    const xdgFile = join(xdg, 'vastai', 'vast_api_key')
    await put(xdgFile, SECRET2)
    const s = stores({ XDG_CONFIG_HOME: xdg })
    await s.save('vast', SECRET)
    await s.clear('vast')
    expect(await read(xdgFile)).toBe(SECRET2)
  })

  it('says the XDG warning in the save message too, unless VAST_API_KEY is set', async () => {
    const xdg = join(root, 'xdg')
    const xdgFile = join(xdg, 'vastai', 'vast_api_key')
    await put(xdgFile, SECRET2)
    const warning = `XDG_CONFIG_HOME's key file (${xdgFile}) holds a key too: the Training Captioner, LLM Suite and Huggingface Manager read that file first, so they may use a different key.`
    const r = await stores({ XDG_CONFIG_HOME: xdg }).save('vast', SECRET)
    expect(r).toEqual({ ok: true, message: `vast.ai API key saved on this PC (the vastai CLI's key file; not checked online). ${warning}` })
    expect(texts(r)).not.toContain(SECRET)
    expect(texts(r)).not.toContain(SECRET2)
    const env = await stores({ XDG_CONFIG_HOME: xdg, VAST_API_KEY: 'x' }).save('vast', SECRET)
    expect(env.message).toBe(
      "vast.ai API key saved on this PC (the vastai CLI's key file; not checked online). VAST_API_KEY in the environment is still used instead of it."
    )
    // the same file as the CLI's: no warning
    const same = await stores({ XDG_CONFIG_HOME: join(home, '.config') }).save('vast', SECRET)
    expect(same.message).toBe("vast.ai API key saved on this PC (the vastai CLI's key file; not checked online).")
  })
})

describe('Civitai token', () => {
  it('reads CIVITAI_TOKEN, then the saved file', async () => {
    await put(civitaiFile(), JSON.stringify({ version: 1, token: SECRET }))
    expect((await stores({ CIVITAI_TOKEN: 'x' }).status()).civitai).toEqual({
      set: true,
      from: 'env',
      envName: 'CIVITAI_TOKEN',
      line: 'Civitai token: from CIVITAI_TOKEN'
    })
    const st = await stores({ CIVITAI_TOKEN: ' ' }).status()
    expect(st.civitai).toEqual({ set: true, from: 'saved', line: 'Civitai token: saved on this PC' })
    expect(texts(st)).not.toContain(SECRET)
  })

  it.each([
    ['not JSON', '{"token": "abc'],
    ['an array', '["abc"]'],
    ['no token', '{"version": 1}'],
    ['a blank token', '{"version": 1, "token": "   "}'],
    ['a token that is no string', '{"version": 1, "token": 123}'],
    ['empty', '']
  ])('a file that is %s is not set', async (_, text) => {
    await put(civitaiFile(), text)
    expect((await stores().status()).civitai).toEqual({ set: false, from: null, line: 'Civitai token: not set' })
  })

  it("saves the Trainer's format: JSON with indent 1", async () => {
    const r = await stores().save('civitai', SECRET)
    expect(r).toEqual({ ok: true, message: 'Civitai token saved on this PC.' })
    expect(await read(civitaiFile())).toBe(`{\n "version": 1,\n "token": "${SECRET}"\n}`)
    const env = await stores({ CIVITAI_TOKEN: 'x' }).save('civitai', SECRET2)
    expect(env.message).toBe('Civitai token saved on this PC. CIVITAI_TOKEN in the environment is still used instead of it.')
  })

  it.each([['too short', 'abcDEF123456789'], ['a dot', 'abcDEF1234567890.x'], ['too long', 'a'.repeat(129)]])(
    'refuses a token that is %s',
    async (_, value) => {
      const r = await stores().save('civitai', value)
      expect(r).toEqual({ ok: false, message: CIVITAI_FORMAT_REFUSAL })
      expect(texts(r)).not.toContain(value)
      expect(await missing(civitaiFile())).toBe(true)
    }
  )

  it('removes the saved file; refuses while CIVITAI_TOKEN is set', async () => {
    await put(civitaiFile(), JSON.stringify({ version: 1, token: SECRET }))
    expect(await stores({ CIVITAI_TOKEN: 'x' }).clear('civitai')).toEqual({
      ok: false,
      message:
        'The Civitai token comes from CIVITAI_TOKEN in the environment; it cannot be removed here. Remove that variable where it is set.'
    })
    expect(await stores().clear('civitai')).toEqual({ ok: true, message: 'Saved Civitai token removed.' })
    expect(await missing(civitaiFile())).toBe(true)
    expect(await stores().clear('civitai')).toEqual({ ok: true, message: 'No saved Civitai token to remove.' })
  })
})

describe('checking a typed value', () => {
  it.each([
    ['empty', '', 'The key is empty.'],
    ['blank', ' \t\r\n ', 'The key is empty.'],
    ['too long', SECRET + 'x'.repeat(512), 'That is longer than any of these keys (512 characters at most).'],
    ['two lines', `${SECRET}\n${SECRET}`, 'The key must be one line.'],
    ['a carriage return', `${SECRET}\r${SECRET}`, 'The key must be one line.'],
    ['a space', `${SECRET} ${SECRET}`, 'The key may hold only letters, digits and punctuation (no spaces).'],
    ['a tab', `${SECRET}\t${SECRET}`, 'The key may hold only letters, digits and punctuation (no spaces).'],
    ['non-ASCII', `${SECRET}é`, 'The key may hold only letters, digits and punctuation (no spaces).']
  ])('refuses one that is %s, without its value in the answer, for every key', async (_, value, message) => {
    for (const name of ['hf', 'vast', 'civitai'] as const) {
      const r = await stores().save(name, value)
      expect(r).toEqual({ ok: false, message })
      expect(texts(r)).not.toContain(SECRET)
    }
    expect(await allFiles(home)).toEqual([])
  })

  it('512 characters are allowed', async () => {
    const value = 'k'.repeat(512)
    expect((await stores().save('vast', value)).ok).toBe(true)
    expect(await read(vastFile())).toBe(value)
  })

  it('refuses a value that is no text, and a key name it does not know', async () => {
    expect(await stores().save('hf', 12345 as unknown as string)).toEqual({ ok: false, message: 'The key is empty.' })
    expect(await stores().save('github' as never, SECRET)).toEqual({ ok: false, message: 'No such key.' })
    expect(await stores().clear('__proto__' as never)).toEqual({ ok: false, message: 'No such key.' })
    expect(await allFiles(home)).toEqual([])
  })
})

describe('writing and removing files', () => {
  it('removes stale temporary files of an earlier save of this key, and nothing else', async () => {
    const dir = join(home, '.config', 'vastai')
    const stale = ['.vast_api_key.1234-deadbeef.tmp', '.vast_api_key.7-0123abcd.tmp']
    const kept = [
      '.vast_api_key.1234-deadbee.tmp', // 7 hex
      '.vast_api_key.1234-deadbeef0.tmp', // 9 hex
      '.vast_api_key.55-DEADBEEF.tmp', // not lower-case hex (another pid: Windows names ignore case)
      '.vast_api_key.12a4-deadbeef.tmp', // pid not digits
      '.vast_api_key.-deadbeef.tmp', // no pid
      '.vast_api_key.1234-deadbeef.tmp.bak',
      'x.vast_api_key.1234-deadbeef.tmp',
      '.vast_api_keyX1234-deadbeef.tmp', // the dot is literal
      '.other.1234-deadbeef.tmp',
      'notes.txt'
    ]
    // (all old enough: this test is about the names; the next one about the age)
    const old = new Date(Date.now() - 11 * 60 * 1000)
    for (const f of [...stale, ...kept]) {
      await put(join(dir, f), SECRET2)
      await realFs.utimes(join(dir, f), old, old)
    }
    expect((await stores().save('vast', SECRET)).ok).toBe(true)
    const left = (await readdir(dir)).sort()
    expect(left).toEqual([...kept, 'vast_api_key'].sort())
  })

  it('removes a leftover temporary file only when it is a plain file older than 10 minutes', async () => {
    const dir = join(home, '.config', 'vastai')
    const ago = (min: number): Date => new Date(Date.now() - min * 60 * 1000)
    const old = join(dir, '.vast_api_key.1234-deadbeef.tmp')
    const fresh = join(dir, '.vast_api_key.5678-0123abcd.tmp') // may be another program's save running now
    const nine = join(dir, '.vast_api_key.42-89abcdef.tmp')
    const folder = join(dir, '.vast_api_key.99-feedface.tmp') // a folder of that name is no temporary file
    await put(old, SECRET2)
    await put(fresh, SECRET2)
    await put(nine, SECRET2)
    await realFs.mkdir(folder)
    await realFs.utimes(old, ago(11), ago(11))
    await realFs.utimes(nine, ago(9), ago(9))
    await realFs.utimes(folder, ago(60), ago(60))
    expect((await stores().save('vast', SECRET)).ok).toBe(true)
    expect(await missing(old)).toBe(true)
    expect(await read(fresh)).toBe(SECRET2)
    expect(await read(nine)).toBe(SECRET2)
    expect((await realFs.lstat(folder)).isDirectory()).toBe(true)
  })

  it('leaves alone a temporary file it did not make (its own open failed)', async () => {
    const unlinked: string[] = []
    const fs = guardedFs({
      open: async () => {
        throw Object.assign(new Error(`EEXIST ${SECRET}`), { code: 'EEXIST' })
      },
      unlink: async (p: string) => {
        unlinked.push(p)
        return realFs.unlink(p)
      }
    })
    const r = await stores({}, { fs }).save('hf', SECRET)
    expect(r).toEqual({ ok: false, message: 'The Hugging Face token could not be saved on this PC.' })
    expect(unlinked).toEqual([])
  })

  it('retries removing its temporary file while Windows holds it, so no key stays in a .tmp file', async () => {
    let tmpUnlinks = 0
    const fs = guardedFs({
      rename: async () => {
        throw Object.assign(new Error('EXDEV'), { code: 'EXDEV' })
      },
      unlink: async (p: string) => {
        if (p.endsWith('.tmp') && ++tmpUnlinks <= 3) throw Object.assign(new Error('EBUSY'), { code: 'EBUSY' })
        return realFs.unlink(p)
      }
    })
    expect((await stores({}, { fs }).save('vast', SECRET)).ok).toBe(false)
    expect(tmpUnlinks).toBe(4)
    expect(await allFiles(home)).toEqual([])
  })

  it('gives up removing its temporary file after 20 tries without throwing', async () => {
    let tmpUnlinks = 0
    const fs = guardedFs({
      rename: async () => {
        throw Object.assign(new Error('EXDEV'), { code: 'EXDEV' })
      },
      unlink: async (p: string) => {
        if (p.endsWith('.tmp')) tmpUnlinks++
        throw Object.assign(new Error(`EPERM ${SECRET}`), { code: 'EPERM' })
      }
    })
    const r = await stores({}, { fs }).save('vast', SECRET)
    expect(r).toEqual({ ok: false, message: 'The vast.ai API key could not be saved on this PC.' })
    expect(tmpUnlinks).toBe(20)
  })

  it('a failed rename leaves no temporary file and says nothing of the value', async () => {
    let renames = 0
    const failing = guardedFs({
      rename: async () => {
        renames++
        throw Object.assign(new Error(`EPERM: operation not permitted, rename ${SECRET}`), { code: 'EPERM' })
      }
    })
    for (const name of ['hf', 'vast', 'civitai'] as const) {
      const r = await stores({}, { fs: failing }).save(name, SECRET)
      expect(r.ok).toBe(false)
      expect(texts(r)).not.toContain(SECRET)
    }
    expect(renames).toBe(60) // 20 tries for each
    expect(await stores({}, { fs: failing }).save('vast', SECRET)).toEqual({
      ok: false,
      message: 'The vast.ai API key could not be saved on this PC.'
    })
    expect(await allFiles(home)).toEqual([])
  })

  it('a rename that is not worth retrying fails at once', async () => {
    let renames = 0
    const failing = guardedFs({
      rename: async () => {
        renames++
        throw Object.assign(new Error('EXDEV'), { code: 'EXDEV' })
      }
    })
    expect((await stores({}, { fs: failing }).save('hf', SECRET)).ok).toBe(false)
    expect(renames).toBe(1)
    expect(await allFiles(home)).toEqual([])
  })

  it('retries a rename that Windows refuses for a moment', async () => {
    let renames = 0
    const flaky = guardedFs({
      rename: async (a: string, b: string) => {
        if (++renames <= 2) throw Object.assign(new Error('EBUSY'), { code: 'EBUSY' })
        return realFs.rename(a, b)
      }
    })
    expect((await stores({}, { fs: flaky }).save('hf', SECRET)).ok).toBe(true)
    expect(renames).toBe(3)
    expect(await read(hfFile())).toBe(SECRET)
    expect((await allFiles(home)).filter((f) => f.endsWith('.tmp'))).toEqual([])
  })

  it('a failed write of the temporary file leaves none behind', async () => {
    const failing = guardedFs({
      open: async (p: string, flags: string, mode: number) => {
        const handle = await realFs.open(p, flags, mode)
        return {
          writeFile: async () => {
            throw new Error(`disk full ${SECRET}`)
          },
          close: () => handle.close()
        }
      }
    })
    const r = await stores({}, { fs: failing }).save('vast', SECRET)
    expect(r).toEqual({ ok: false, message: 'The vast.ai API key could not be saved on this PC.' })
    expect(await allFiles(home)).toEqual([])
  })

  it('a save through a link replaces the file it points to and keeps the link', async (ctx) => {
    const target = join(root, 'elsewhere', 'real-token')
    await put(target, SECRET2)
    await realFs.mkdir(join(home, '.cache', 'huggingface'), { recursive: true })
    if (!(await fileLink(target, hfFile()))) return ctx.skip()
    expect((await stores().save('hf', SECRET)).ok).toBe(true)
    expect((await realFs.lstat(hfFile())).isSymbolicLink()).toBe(true)
    expect(await read(target)).toBe(SECRET)
    expect((await allFiles(root)).filter((f) => f.endsWith('.tmp'))).toEqual([])
  })

  it('a save through a link whose file is missing creates that file', async (ctx) => {
    const target = join(root, 'elsewhere', 'not-yet')
    await realFs.mkdir(join(home, '.config', 'vastai'), { recursive: true })
    if (!(await fileLink(target, vastFile()))) return ctx.skip()
    expect((await stores().save('vast', SECRET)).ok).toBe(true)
    expect((await realFs.lstat(vastFile())).isSymbolicLink()).toBe(true)
    expect(await read(target)).toBe(SECRET)
  })

  it('removing a link removes the link and keeps the file it points to', async (ctx) => {
    const target = join(root, 'elsewhere', 'civitai.json')
    await put(target, JSON.stringify({ version: 1, token: SECRET }))
    await realFs.mkdir(join(home, '.rulztrainer'), { recursive: true })
    if (!(await fileLink(target, civitaiFile()))) return ctx.skip()
    expect((await stores().status()).civitai.from).toBe('saved')
    expect(await stores().clear('civitai')).toEqual({ ok: true, message: 'Saved Civitai token removed.' + LINK_NOTE })
    expect(await missing(civitaiFile())).toBe(true)
    expect(JSON.parse(await read(target)).token).toBe(SECRET)
  })

  it('saves and removals run in call order', async () => {
    const s = stores()
    const [a, b, c] = await Promise.all([s.save('vast', SECRET), s.clear('vast'), s.save('vast', SECRET2)])
    expect([a.ok, b.ok, c.ok]).toEqual([true, true, true])
    expect(b.message).toBe('Saved vast.ai API key removed: the vastai CLI and the other RulZ apps no longer have it.')
    expect(await read(vastFile())).toBe(SECRET2)
  })

  it('a file that cannot be read counts as not set, and status never throws', async () => {
    await realFs.mkdir(hfFile(), { recursive: true }) // a folder where the token file should be
    const st = await stores().status()
    expect(st.hf).toEqual({ set: false, from: null, line: 'Hugging Face token: not set' })
    const r = await stores().save('hf', SECRET)
    expect(r).toEqual({ ok: false, message: 'The Hugging Face token could not be saved on this PC.' })
    expect(await stores().clear('hf')).toEqual({ ok: false, message: 'The saved Hugging Face token could not be removed.' })
  })
})
