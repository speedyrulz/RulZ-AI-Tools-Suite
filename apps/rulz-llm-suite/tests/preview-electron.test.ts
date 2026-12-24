// Runs the preview process in real Electron with protections taken out, to show that the one that is left really works:
// reading back a switch (isCutOff) cannot tell whether Chromium still knows it. Run it after every update of Electron, with
// fixtures/preview-hostile.html by hand. It opens windows, so it runs only when asked to (Linux without a screen: xvfb-run -a):
//   PREVIEW_ELECTRON=1 npx vitest run tests/preview-electron.test.ts
// PREVIEW_ELECTRON can also be the path of an Electron program. Nothing leaves this PC: all targets are 127.0.0.1 and names
// under "localhost", which Chromium answers itself. All other names stay blocked.
import { spawn } from 'node:child_process'
import { createSocket } from 'node:dgram'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { Duplex } from 'node:stream'
import { build } from 'vite'
import { describe, expect, it } from 'vitest'
import { folderPrefix, packPage, PIPE_FD, previewArgs, previewEnv } from '../src/main/preview/policy'

const ASKED = process.env.PREVIEW_ELECTRON
const PREVIEW = join(import.meta.dirname, '..', 'src', 'main', 'preview')
const isRoot = process.getuid?.() === 0

/** What each protection is in the source, and what it is without it. WebRTC looks names up with a dot at the end. */
const LAYERS = {
  rule: ["export const RESOLVER_RULES = 'MAP * ~NOTFOUND'\n", "export const RESOLVER_RULES = 'MAP * ~NOTFOUND, EXCLUDE *.localhost, EXCLUDE *.localhost.'\n"],
  policy: ['  wc.setWebRTCIPHandlingPolicy(WEBRTC_POLICY)\n', ''],
  allowlist: ["  'connection-allowlist': '();webrtc=block',\n", '']
}
type Layer = keyof typeof LAYERS
const CHECK = ["  if (!(await isCutOff(ses, wc))) return end('refused')\n", '']

/** Builds the preview process into `dir`, without some protections. */
async function make(dir: string, without: Layer[]): Promise<void> {
  // Electron does not start with a sandbox as root.
  const left = [...without.map((l) => LAYERS[l]), ...(without.length ? [CHECK] : []), ...(isRoot ? [['  app.enableSandbox()\n', '']] : [])]
  await build({
    configFile: false,
    logLevel: 'error',
    plugins: [
      {
        name: 'without',
        enforce: 'pre',
        transform(code) {
          for (const change of left.filter(([text]) => code.includes(text))) {
            code = code.replace(change[0], change[1])
            left.splice(left.indexOf(change), 1)
          }
          return code
        }
      }
    ],
    build: { ssr: join(PREVIEW, 'entry.ts'), outDir: dir, minify: false, rollupOptions: { external: ['electron'], output: { format: 'cjs', entryFileNames: 'main.cjs' } } }
  })
  expect(left, 'not found in the source').toEqual([])
  writeFileSync(join(dir, 'package.json'), '{"main":"main.cjs"}')
}

interface Got {
  /** What the preview said. */
  words: string[]
  /** A lookup that a page asks for with a link. */
  lookup: boolean
  /** Packets to an address, and to a name, which takes a lookup too. */
  toAddress: number
  toName: number
}

/** Opens a page that tries to get out by WebRTC and by lookups. */
async function run(without: Layer[]): Promise<Got> {
  const dir = mkdtempSync(join(tmpdir(), 'preview-electron-'))
  const folder = mkdtempSync(join(tmpdir(), folderPrefix(process.pid)))
  const servers = [createSocket('udp4'), createSocket('udp4')]
  const packets = [0, 0]
  try {
    await make(dir, without)
    const [a, b] = await Promise.all(
      servers.map(async (s, i) => {
        s.on('message', () => packets[i]++)
        await new Promise<void>((resolve) => s.bind(0, '127.0.0.1', resolve))
        return (s.address() as AddressInfo).port
      })
    )
    const page = `<link rel="dns-prefetch" href="//rulzleak-hint.localhost"><script>
      const pc = new RTCPeerConnection({ iceServers: [{ urls: ['stun:127.0.0.1:${a}', 'stun:rulzleak-stun.localhost:${b}'] }] })
      pc.createDataChannel('x')
      pc.setLocalDescription()
    </script>`
    const log = join(dir, 'net.json')
    const exe = ASKED === '1' ? (createRequire(import.meta.url)('electron') as string) : ASKED!
    const child = spawn(exe, [...(isRoot ? ['--no-sandbox'] : []), `--log-net-log=${log}`, ...previewArgs(folder, dir)], { env: previewEnv(process.env), stdio: ['ignore', 'ignore', 'ignore', 'overlapped'] })
    const gone = new Promise((resolve) => child.on('close', resolve))
    const pipe = child.stdio[PIPE_FD] as Duplex
    let said = ''
    pipe.on('error', () => undefined)
    pipe.on('data', (d) => (said += String(d)))
    pipe.write(packPage(page))
    await new Promise((r) => setTimeout(r, 8000))
    pipe.end()
    await gone
    return { words: [...new Set(said.trim().split('\n'))], lookup: readFileSync(log, 'utf8').includes('rulzleak-hint.localhost'), toAddress: packets[0], toName: packets[1] }
  } finally {
    for (const s of servers) s.close()
    for (const d of [dir, folder]) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })
  }
}

describe.skipIf(!ASKED)('the preview process in real Electron', () => {
  const nothing: Got = { words: ['ready', 'alive', 'closed'], lookup: false, toAddress: 0, toName: 0 }

  it('is not cut off without its protections, or this test would show nothing', { timeout: 60_000 }, async () => {
    const r = await run(['rule', 'policy', 'allowlist'])
    expect(r).toMatchObject({ words: nothing.words, lookup: true })
    expect(r.toAddress).toBeGreaterThan(0)
    expect(r.toName).toBeGreaterThan(0)
  })

  it('is cut off by the connection allowlist alone', { timeout: 60_000 }, async () => {
    expect(await run(['rule', 'policy'])).toEqual(nothing)
  })

  it('sends no packets without the connection allowlist', { timeout: 60_000 }, async () => {
    expect(await run(['allowlist'])).toMatchObject({ toAddress: 0, toName: 0 })
  })

  it('is cut off as it is', { timeout: 60_000 }, async () => {
    expect(await run([])).toEqual(nothing)
  })
})
