import { readdirSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { PHONE_PROTOCOL } from '../src/shared/phone'
import { RemoteLink } from '../src/lib/remote'

// What stores/projectUse.ts rests on. What it does is tested in offline.test.ts, and in the two random tests.

const SRC = resolve(__dirname, '../src')
const files = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((f) => (f.isDirectory() ? files(join(dir, f.name)) : /\.tsx?$/.test(f.name) ? [join(dir, f.name)] : []))
/** Without whole-line comments, and what stands behind a line of code. */
const code = (text: string): string => text.replace(/\/\*[^]*?\*\//g, '').replace(/(^|\s)\/\/.*$/gm, '')

describe('opening and closing projects on the computer', () => {
  it('is asked for by stores/projectUse.ts only', () => {
    const named = files(SRC)
      .filter((f) => /novel:(open|close|create)Project/.test(code(readFileSync(f, 'utf8'))))
      .map((f) => f.slice(SRC.length + 1).replace(/\\/g, '/'))
    expect(named.sort()).toEqual(['shared/novel.ts', 'shared/phone.ts', 'stores/projectUse.ts'])
  })

  it('the link has one state object for as long as a connection lasts, and a new one for the next', () => {
    const sockets: { onmessage: ((ev: MessageEvent) => void) | null; onclose: ((ev: CloseEvent) => void) | null }[] = []
    const link = new RemoteLink(() => {
      const ws = { readyState: 1, send: () => undefined, close: () => undefined, onopen: null, onmessage: null, onclose: null, onerror: null }
      sockets.push(ws)
      return ws as never
    })
    const computer = { id: 'pc1', name: 'pc', host: '100.1.1.1', port: 7421, token: 't' }
    const say = (msg: object): void => sockets.at(-1)!.onmessage!({ data: JSON.stringify(msg) } as MessageEvent)
    const welcome = (): void => say({ t: 'welcome', protocol: PHONE_PROTOCOL, name: 'pc', version: '1' })
    link.connect(computer, 'Phone')
    welcome()
    const first = link.state
    expect(link.connected).toBe(true)
    say({ t: 'event', channel: 'novel:changed', payload: {} })
    say({ t: 'result', id: '1', ok: true })
    expect(link.state).toBe(first)
    link.connect(computer, 'Phone')
    welcome()
    expect(link.connected).toBe(true)
    expect(link.state).not.toBe(first)
    link.disconnect()
  })
})
