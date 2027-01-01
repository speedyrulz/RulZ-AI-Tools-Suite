import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { describe, expect, it, vi } from 'vitest'
import { PROD_CSP, productionCsp } from '../../electron.vite.config'
import { keepAwake } from '../../src/main/keepAwake'
import { COMMAND_CHANNEL, registerIpc, STATE_CHANNEL } from '../../src/main/ipc'
import { isTrustedSender, isTrustedUrl, type SenderEventLike } from '../../src/main/trust'
import { APP_DIR, startApp } from './helpers'

const page = { indexHtml: join(APP_DIR, 'out', 'renderer', 'index.html') }
const address = `${pathToFileURL(page.indexHtml).href}?theme=light`

describe('who may call', () => {
  it('is only the top frame of the app window', async () => {
    const top = { url: address, parent: null }
    const handlers = new Map<string, (event: unknown, ...args: unknown[]) => unknown>()
    const run = vi.fn(async (...args: unknown[]) => args)
    registerIpc({ handle: (channel, listener) => void handlers.set(channel, listener) }, { stop: run }, (event) => isTrustedSender(event as SenderEventLike, top, page))
    const call = (senderFrame: unknown): unknown => handlers.get('upscaler:stop')!({ senderFrame }, true)
    expect(await call(top)).toEqual([true])
    for (const other of [null, undefined, { ...top }, { url: address, parent: top }]) expect(() => call(other)).toThrow(/did not come from the app window/)
    top.url = 'https://example.com/index.html'
    expect(() => call(top)).toThrow()
    expect(run).toHaveBeenCalledTimes(1)
  })

  it('is known by its address', () => {
    expect(isTrustedUrl(address, page)).toBe(true)
    for (const url of ['', 'about:blank', pathToFileURL(join(APP_DIR, 'other.html')).href, 'upscaler-media://file/1', address.replace('file:///', 'file://server/')]) expect(isTrustedUrl(url, page), url).toBe(false)
    const dev = { ...page, devUrl: 'http://localhost:5173' }
    expect(isTrustedUrl('http://localhost:5173/?theme=dark', dev)).toBe(true)
    expect(isTrustedUrl('http://localhost:5174/', dev)).toBe(false)
    expect(isTrustedUrl(address, dev)).toBe(false)
  })
})

describe('window.upscaler', () => {
  it('has exactly the calls of the main process', async () => {
    const names = (text: string): string[] => [...text.matchAll(/^ {2}(\w+)[:(]/gm)].map((m) => m[1]).sort()
    const preload = readFileSync(join(APP_DIR, 'src', 'preload', 'index.ts'), 'utf8').replaceAll('\r\n', '\n')
    const types = readFileSync(join(APP_DIR, 'src', 'shared', 'types.ts'), 'utf8').replaceAll('\r\n', '\n')
    const api = names(/export interface Api \{\n([^]*?)\n\}/.exec(types)![1])
    expect(names(/const api: Api = \{\n([^]*?)\n\}/.exec(preload)![1])).toEqual(api)
    for (const [, channel] of preload.matchAll(/^ {2}\w+: .*call(?:<never>)?\('(\w+)'\)/gm)) expect(api).toContain(channel)
    expect(Object.keys((await startApp()).app.calls).sort()).toEqual(api.filter((n) => n !== 'onState' && n !== 'onCommand'))
    for (const channel of [STATE_CHANNEL, COMMAND_CHANNEL]) expect(preload).toContain(`'${channel}'`)
  })

  it('loads nothing from the web', () => {
    const html = (productionCsp().transformIndexHtml as (html: string) => string)('<head>')
    expect(html).toContain(PROD_CSP)
    expect(PROD_CSP).not.toMatch(/https?:|unsafe-eval|\*/)
  })
})

describe('keeping the PC awake', () => {
  it('lasts until the last reason ends', () => {
    const start = vi.fn(() => 7)
    const stop = vi.fn()
    const awake = keepAwake(start, stop)
    awake.set('render', true)
    awake.set('render', true)
    awake.set('install', true)
    awake.set('render', false)
    expect(start).toHaveBeenCalledTimes(1)
    expect(stop).not.toHaveBeenCalled()
    awake.set('install', false)
    expect(stop).toHaveBeenCalledExactlyOnceWith(7)
  })
})
