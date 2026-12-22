// Read-aloud text keeps numbers, versions and addresses in one piece; the newest downloaded whisper.cpp build is used; a
// running whisper-server is stopped before its folder is replaced.
import { spawn, type ChildProcess } from 'node:child_process'
import { mkdirSync, mkdtempSync, promises as fs, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findFile, VoiceService } from '../src/main/voice/service'
import { DEFAULT_VOICE_SETTINGS, encodeWav, speakableText, speechParts } from '../src/shared/voice'

const EXE = process.platform === 'win32' ? '.exe' : ''

describe('read-aloud text', () => {
  it.each(['Pi is 3.14 and version 1.10.2 is out.', 'Go to example.com now.', 'It costs .5 dollars.'])('is not changed: %s', (text) => {
    expect(speechParts(speakableText(text)).join(' ')).toBe(text)
  })
  it('keeps names with underscores and products of numbers', () => {
    expect(speakableText('Set my_var_name first.')).toBe('Set my_var_name first.')
    expect(speakableText('2 * 3 * 4 is 24.')).toBe('2 * 3 * 4 is 24.')
  })
  it('still loses the Markdown marks, nested ones too', () => {
    expect(speakableText('A **bold** word, *one*, _two_, ~~old~~ and ***both***.')).toBe('A bold word, one, two, old and both.')
    expect(speakableText('**a *b* c** and *a **b** c* and **my_var_name**')).toBe('a b c and a b c and my_var_name')
  })
  it('has no part of marks alone', () => {
    expect(speechParts('...')).toEqual([])
    expect(speechParts('One. Two! "Three?" Four', 10)).toEqual(['One. Two!', '"Three?"', 'Four'])
  })
})

describe('whisper.cpp builds', () => {
  let root: string
  beforeEach(() => (root = mkdtempSync(join(tmpdir(), 'rulz-whisper-'))))
  afterEach(() => rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }))
  const build = (dir: string): string => {
    mkdirSync(dir, { recursive: true })
    const p = join(dir, `whisper-server${EXE}`)
    writeFileSync(p, '')
    return p
  }

  it('uses v1.10.0 rather than v1.9.1', async () => {
    build(join(root, 'v1.9.1-cpu'))
    const newest = build(join(root, 'v1.10.0-cpu'))
    expect(await findFile(root, `whisper-server${EXE}`)).toBe(newest)
  })

  it('stops the running server before its folder is replaced', async () => {
    const dataDir = join(root, 'voice')
    const into = join(dataDir, 'whisper', 'v1.0.0-cpu')
    const server = build(into)
    writeFileSync(join(root, 'model.bin'), 'm')
    const fake = join(root, 'fake.cjs')
    writeFileSync(fake, `const a=process.argv;require('http').createServer((q,r)=>{q.resume();q.on('end',()=>r.end('{"text":"hi"}'))}).listen(Number(a[a.indexOf('--port')+1]),'127.0.0.1')`)
    let proc: ChildProcess | null = null
    const v = new VoiceService({
      dataDir,
      settings: () => ({ ...DEFAULT_VOICE_SETTINGS, whisperModel: join(root, 'model.bin') }),
      resolveEngineExe: async () => server,
      onAudio: () => undefined,
      onDownload: () => undefined,
      spawnProcess: (_cmd, args, opts) => (proc = spawn(process.execPath, [fake, ...args], { cwd: root, env: opts.env, stdio: ['ignore', 'pipe', 'pipe'] })),
      fetch: (async (url: string, init?: RequestInit) => {
        const u = String(url)
        if (u.includes('api.github.com')) return Response.json({ tag_name: 'v1.0.0', assets: [{ name: 'whisper-bin-x64.zip', browser_download_url: 'https://dl/zip', size: 3 }] })
        if (u === 'https://dl/zip') return new Response(Buffer.from('zip'))
        return fetch(u, init)
      }) as typeof fetch,
      unzip: async (_zip, dir) => void build(dir)
    })
    // Windows refuses to delete a program that runs, so it must have ended by the time its folder goes.
    let runningAtSwap: boolean | null = null
    const rm = fs.rm.bind(fs)
    const spy = vi.spyOn(fs, 'rm').mockImplementation(async (path, opts) => {
      if (path === into) runningAtSwap = !!proc && proc.exitCode === null && proc.signalCode === null
      return rm(path, opts)
    })
    try {
      expect(await v.transcribe(encodeWav(new Float32Array(1600), 16000))).toEqual({ ok: true, text: 'hi' })
      expect(await v.get({ kind: 'whisper-build', gpu: false })).toEqual({ ok: true })
      expect(runningAtSwap).toBe(false)
      // The build downloaded last is used, also beside one with a higher name.
      build(join(dataDir, 'whisper', 'v1.0.0-cuda'))
      expect((await v.status()).whisperServer).toBe(server)
    } finally {
      spy.mockRestore()
      v.dispose()
    }
  }, 30_000)
})
