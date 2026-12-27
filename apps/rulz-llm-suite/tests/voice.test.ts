// Voice in and out (0.81.0): text clean-up, WAV encoding, release picking, and the service against fake whisper-server and
// llama-tts processes (small Node scripts) and a fake fetch. No microphone, no model, no GPU.
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { cleanTranscript, DEFAULT_VOICE_SETTINGS, encodeWav, isWav, speakableText, speechParts, type VoiceSettings } from '../src/shared/voice'
import { downloadFile, pickWhisperAsset } from '../src/main/voice/download'
import { findFile, ttsArgs, VoiceService, whisperArgs, type VoiceDeps } from '../src/main/voice/service'
import { settingsSchema } from '../src/main/settings/schema'

const EXE = process.platform === 'win32' ? '.exe' : ''

describe('text', () => {
  it('drops whisper.cpp\'s silence and noise tags', () => {
    expect(cleanTranscript(' [BLANK_AUDIO] Hello there. [Music] (silence) ')).toBe('Hello there.')
    expect(cleanTranscript('[BLANK_AUDIO]')).toBe('')
  })

  it('reads only words: no thinking, code, links or Markdown marks', () => {
    const md = '<think>plan</think>\n# Title\n\nSee **this** [page](https://x.y) and `npm i`.\n\n```js\nlet a = 1\n```\n- one\n> quoted'
    expect(speakableText(md)).toBe('Title See this page and npm i. (code) one quoted')
  })

  it('splits long text at sentence ends', () => {
    const parts = speechParts('One. Two! Three? ' + 'word '.repeat(100), 60)
    expect(parts[0]).toBe('One. Two! Three?')
    expect(parts.every((p) => p.length <= 60)).toBe(true)
    expect(parts.join(' ').replace(/\s+/g, ' ')).toBe(('One. Two! Three? ' + 'word '.repeat(100)).trim().replace(/\s+/g, ' '))
  })

  it('writes a 16-bit mono WAV', () => {
    const wav = encodeWav(Float32Array.from([0, 1, -1, 0.5]), 16000)
    expect(wav.length).toBe(44 + 8)
    expect(isWav(wav)).toBe(true)
    const v = new DataView(wav.buffer)
    expect(v.getUint32(24, true)).toBe(16000)
    expect(v.getInt16(46, true)).toBe(32767)
    expect(v.getInt16(48, true)).toBe(-32768)
    expect(isWav(new Uint8Array(60))).toBe(false)
  })
})

describe('arguments and releases', () => {
  it('keeps whisper-server on this PC and off the GPU unless asked', () => {
    const a = whisperArgs('m.bin', 9000, 'en', false)
    expect(a).toEqual(['-m', 'm.bin', '--host', '127.0.0.1', '--port', '9000', '-l', 'en', '-ng'])
    expect(whisperArgs('m.bin', 9000, '', true)).not.toContain('-ng')
    expect(ttsArgs('o.gguf', 'w.gguf', 'Hi', 'out.wav', 99)).toEqual(['-m', 'o.gguf', '-mv', 'w.gguf', '-p', 'Hi', '-o', 'out.wav', '--n-gpu-layers', '99'])
  })

  it('picks the right whisper.cpp build', () => {
    const assets = [
      { name: 'whisper-bin-Win32.zip', browser_download_url: 'u0', size: 1 },
      { name: 'whisper-bin-x64.zip', browser_download_url: 'u1', size: 2, digest: 'sha256:' + 'a'.repeat(64) },
      { name: 'whisper-cublas-11.8.0-bin-x64.zip', browser_download_url: 'u2', size: 3 },
      { name: 'whisper-cublas-12.4.0-bin-x64.zip', browser_download_url: 'u3', size: 4 },
      { name: 'whisper-blas-bin-x64.zip', browser_download_url: 'u4', size: 5 }
    ]
    expect(pickWhisperAsset(assets, false)).toEqual({ name: 'whisper-bin-x64.zip', url: 'u1', size: 2, sha256: 'a'.repeat(64) })
    expect(pickWhisperAsset(assets, true)?.url).toBe('u3')
    expect(pickWhisperAsset([], true)).toBeNull()
  })

  it('has safe defaults: dictation on the CPU, read-aloud on the GPU, nothing automatic', () => {
    expect(settingsSchema.parse({}).voice).toEqual(DEFAULT_VOICE_SETTINGS)
    expect(DEFAULT_VOICE_SETTINGS).toMatchObject({ whisperGpu: false, ttsGpuLayers: 99, autoRead: false, language: 'auto' })
    expect(settingsSchema.parse({ voice: { ...DEFAULT_VOICE_SETTINGS, language: 'en; rm -rf' } }).voice.language).toBe('auto')
  })
})

describe('downloads', () => {
  let dir: string
  beforeEach(() => (dir = mkdtempSync(join(tmpdir(), 'rulz-voice-dl-'))))
  afterEach(() => rmSync(dir, { recursive: true, force: true }))
  const body = Buffer.from('model bytes')
  const sha = createHash('sha256').update(body).digest('hex')
  const fakeFetch = (async () => new Response(body, { headers: { 'content-length': String(body.length) } })) as unknown as typeof fetch

  it('checks size and checksum, and leaves nothing behind on a mismatch', async () => {
    const dest = join(dir, 'm.bin')
    await downloadFile({ url: 'x', dest, sha256: sha, size: body.length, fetch: fakeFetch })
    expect(readFileSync(dest, 'utf8')).toBe('model bytes')
    const bad = join(dir, 'bad.bin')
    await expect(downloadFile({ url: 'x', dest: bad, sha256: 'b'.repeat(64), fetch: fakeFetch })).rejects.toThrow(/checksum/)
    expect(existsSync(bad) || existsSync(`${bad}.part`)).toBe(false)
    await expect(downloadFile({ url: 'x', dest: bad, size: 5, fetch: fakeFetch })).rejects.toThrow(/expected 5/)
  })
})

describe('the voice service', () => {
  let root: string
  let tools: string
  let s: VoiceSettings
  let audio: { id: string; part: number; wav: Uint8Array; last: boolean }[]

  // Fake whisper-server: answers /inference with the size of the uploaded WAV.
  const FAKE_WHISPER = `
const http = require('http')
const a = process.argv.slice(2)
const port = Number(a[a.indexOf('--port') + 1])
http.createServer((req, res) => {
  if (req.url === '/inference' && req.method === 'POST') {
    let n = 0
    req.on('data', (d) => (n += d.length))
    req.on('end', () => res.end(JSON.stringify({ text: ' [BLANK_AUDIO] heard ' + (n > 100 ? 'audio' : 'nothing') + ' lang=' + a[a.indexOf('-l') + 1] + (a.includes('-ng') ? ' cpu' : ' gpu') })))
  } else res.end('<html></html>')
}).listen(port, '127.0.0.1')
`
  // Fake llama-tts: writes a WAV to -o (or output.wav without it); "NO_O" builds refuse -o.
  const FAKE_TTS = `
const fs = require('fs')
const a = process.argv.slice(2)
if (process.env.NO_O && a.includes('-o')) { console.error('error: invalid argument: -o'); process.exit(1) }
const out = a.includes('-o') ? a[a.indexOf('-o') + 1] : 'output.wav'
const text = a[a.indexOf('-p') + 1]
const head = Buffer.alloc(44); head.write('RIFF', 0); head.write('WAVE', 8)
fs.writeFileSync(out, Buffer.concat([head, Buffer.from(text)]))
`

  const service = (over: Partial<VoiceDeps> = {}): VoiceService =>
    new VoiceService({
      dataDir: join(root, 'voice'),
      settings: () => s,
      resolveEngineExe: async () => join(tools, `llama-server${EXE}`),
      onAudio: (e) => audio.push(e),
      onDownload: () => undefined,
      spawnProcess: (cmd, args, opts) => spawn(process.execPath, [cmd.endsWith(EXE) && EXE ? cmd.slice(0, -EXE.length) + '.cjs' : cmd + '.cjs', ...args], { cwd: opts.cwd, env: { ...process.env, ...opts.env }, stdio: ['ignore', 'pipe', 'pipe'] }),
      ...over
    })

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'rulz-voice-'))
    tools = join(root, 'tools')
    mkdirSync(tools)
    // The service sees the real names; the spawner runs the .cjs beside them.
    writeFileSync(join(tools, `whisper-server${EXE}`), '')
    writeFileSync(join(tools, 'whisper-server.cjs'), FAKE_WHISPER)
    writeFileSync(join(tools, `llama-tts${EXE}`), '')
    writeFileSync(join(tools, 'llama-tts.cjs'), FAKE_TTS)
    writeFileSync(join(root, 'model.bin'), 'm')
    writeFileSync(join(root, 'oute.gguf'), 'm')
    writeFileSync(join(root, 'wav.gguf'), 'm')
    s = { ...DEFAULT_VOICE_SETTINGS, whisperServer: join(tools, `whisper-server${EXE}`), whisperModel: join(root, 'model.bin'), language: 'en', ttsModel: join(root, 'oute.gguf'), ttsVocoder: join(root, 'wav.gguf') }
    audio = []
    delete process.env.NO_O
  })
  afterEach(() => {
    delete process.env.NO_O
    rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  })

  it('transcribes through its own whisper-server, on the CPU by default', async () => {
    const v = service()
    try {
      const r = await v.transcribe(encodeWav(new Float32Array(16000), 16000))
      expect(r).toEqual({ ok: true, text: 'heard audio lang=en cpu' })
      expect(await v.transcribe(new Uint8Array(10))).toMatchObject({ ok: false, error: expect.stringContaining('not a WAV') })
    } finally {
      v.dispose()
    }
  }, 30_000)

  it('says what is missing before dictating or reading', async () => {
    s = { ...s, whisperServer: '', whisperModel: '' }
    const v = service()
    expect(await v.transcribe(encodeWav(new Float32Array(100), 16000))).toMatchObject({ ok: false, error: expect.stringContaining('whisper.cpp is not set up') })
    s = { ...s, ttsModel: join(root, 'missing.gguf') }
    expect(await v.speak('m1', 'Hello.')).toMatchObject({ ok: false, error: expect.stringContaining('read-aloud models') })
    expect(await service({ resolveEngineExe: async () => join(root, 'nowhere', 'llama-server') }).speak('m1', 'Hi')).toMatchObject({ ok: false, error: expect.stringContaining('llama-tts') })
    const st = await v.status()
    expect(st).toMatchObject({ whisperServer: null, whisperModel: null, ttsTool: join(tools, `llama-tts${EXE}`), ttsModel: null })
  })

  it('reads text aloud part by part, and copes with a llama-tts without -o', async () => {
    const v = service()
    const long = 'First sentence here. ' + 'Second part goes on and on. '.repeat(20)
    expect(await v.speak('m1', long)).toEqual({ ok: true })
    expect(audio.length).toBeGreaterThan(1)
    expect(audio.map((a) => a.part)).toEqual(audio.map((_, i) => i))
    expect(audio[audio.length - 1].last).toBe(true)
    expect(Buffer.from(audio[0].wav.subarray(44)).toString()).toMatch(/^First sentence here\./)
    audio = []
    process.env.NO_O = '1'
    expect(await v.speak('m2', 'Just this.')).toEqual({ ok: true })
    expect(Buffer.from(audio[0].wav.subarray(44)).toString()).toBe('Just this.')
    expect(await v.speak('m3', '<think>only thinking</think>')).toMatchObject({ ok: false, error: 'There is nothing to read aloud.' })
  }, 30_000)

  it('dictates with the speech model downloaded last, not with the first of the list', async () => {
    s = { ...s, whisperModel: '' }
    const models = join(root, 'voice', 'models')
    mkdirSync(models, { recursive: true })
    const get = (file: string, at: number): string => {
      const p = join(models, file)
      writeFileSync(p, 'm')
      utimesSync(p, at, at)
      return p
    }
    const v = service()
    const base = get('ggml-base.en-q8_0.bin', 1_700_000_000)
    expect((await v.status()).whisperModel).toBe(base)
    const large = get('ggml-large-v3-turbo-q5_0.bin', 1_700_000_100)
    expect((await v.status()).whisperModel).toBe(large)
    // Fetched again because the large one was too slow.
    get('ggml-base.en-q8_0.bin', 1_700_000_200)
    expect((await v.status()).whisperModel).toBe(base)
  })

  it('downloads and unpacks the whisper.cpp build, and finds its server', async () => {
    const zipBytes = Buffer.from('zip')
    const f = (async (url: string) =>
      String(url).includes('api.github.com')
        ? Response.json({ tag_name: 'v9.9.9', assets: [{ name: 'whisper-bin-x64.zip', browser_download_url: 'https://dl/zip', size: zipBytes.length, digest: 'sha256:' + createHash('sha256').update(zipBytes).digest('hex') }] })
        : new Response(zipBytes)) as unknown as typeof fetch
    s = { ...s, whisperServer: '' }
    const v = service({
      fetch: f,
      unzip: async (_zip, dir) => {
        mkdirSync(join(dir, 'Release'), { recursive: true })
        writeFileSync(join(dir, 'Release', `whisper-server${EXE}`), '')
      }
    })
    expect(await v.get({ kind: 'whisper-build', gpu: false })).toEqual({ ok: true })
    expect((await v.status()).whisperServer).toBe(join(root, 'voice', 'whisper', 'v9.9.9-cpu', 'Release', `whisper-server${EXE}`))
    expect(await findFile(join(root, 'voice'), 'nothing.exe')).toBeNull()
    expect(await v.get({ kind: 'nonsense' } as never)).toMatchObject({ ok: false, error: 'Unknown download.' })
  })
})
