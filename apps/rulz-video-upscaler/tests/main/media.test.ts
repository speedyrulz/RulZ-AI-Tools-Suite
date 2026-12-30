import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { MediaFiles, parseRange } from '../../src/main/media'
import { put, tempFolder } from './helpers'

const ask = (media: MediaFiles, url: string, range?: string, method = 'GET'): Promise<Response> => media.answer({ url, method, headers: new Headers(range ? { Range: range } : {}) })

describe('ranges', () => {
  it('reads one range and refuses what does not fit the file', () => {
    expect(parseRange(null, 10)).toBeNull()
    expect(parseRange('bytes=0-', 10)).toEqual({ start: 0, end: 9 })
    expect(parseRange('bytes=2-4', 10)).toEqual({ start: 2, end: 4 })
    expect(parseRange('bytes=5-99', 10)).toEqual({ start: 5, end: 9 })
    expect(parseRange('bytes=-3', 10)).toEqual({ start: 7, end: 9 })
    expect(parseRange('bytes=0-1,4-5', 10)).toBeNull()
    for (const bad of ['bytes=10-', 'bytes=4-2', 'bytes=-', 'bytes=-0', 'lines=1-2', 'bytes=a-b']) expect(parseRange(bad, 10)).toBe('unsatisfiable')
    expect(parseRange('bytes=0-', 0)).toBe('unsatisfiable')
  })
})

describe('upscaler-media:', () => {
  it('sends a file whole, in parts, or says that the part is not there', async () => {
    const media = new MediaFiles()
    const url = media.add(put(join(tempFolder(), 'a.mp4'), '0123456789'), 'source')!
    expect(url).toMatch(/^upscaler-media:\/\/file\/[0-9a-f]{32}$/)

    const whole = await ask(media, url)
    expect(whole.status).toBe(200)
    expect(whole.headers.get('Content-Type')).toBe('video/mp4')
    expect(whole.headers.get('Accept-Ranges')).toBe('bytes')
    expect(whole.headers.get('Cache-Control')).toBe('no-store')
    expect(await whole.text()).toBe('0123456789')

    const part = await ask(media, url, 'bytes=2-5')
    expect(part.status).toBe(206)
    expect(part.headers.get('Content-Range')).toBe('bytes 2-5/10')
    expect(part.headers.get('Content-Length')).toBe('4')
    expect(await part.text()).toBe('2345')

    const outside = await ask(media, url, 'bytes=10-')
    expect(outside.status).toBe(416)
    expect(outside.headers.get('Content-Range')).toBe('bytes */10')

    const head = await ask(media, url, undefined, 'HEAD')
    expect([head.status, head.headers.get('Content-Length'), await head.text()]).toEqual([200, '10', ''])
  })

  it('knows the types, and gives no address for others', () => {
    const media = new MediaFiles()
    for (const type of ['mp4', 'm4v', 'mov', 'webm', 'png', 'JPG', 'jpeg', 'webp', 'bmp', 'gif']) expect(media.add(`/x/a.${type}`, 'g')).not.toBeNull()
    for (const name of ['a.mkv', 'a.exe', 'settings.json', 'mp4']) expect(media.add(`/x/${name}`, 'g')).toBeNull()
  })

  it('serves nothing that was not registered, and nothing by its path', async () => {
    const media = new MediaFiles()
    const path = put(join(tempFolder(), 'a.png'))
    const url = media.add(path, 'source')!
    const bad = [`upscaler-media://file/${encodeURIComponent(path)}`, 'upscaler-media://file/', `upscaler-media://other/${url.slice(-32)}`, `${url}?x=1`, `https://file/${url.slice(-32)}`, 'nonsense']
    for (const address of bad) expect((await ask(media, address)).status).toBe(404)
    expect((await ask(media, url, undefined, 'POST')).status).toBe(404)
    expect((await ask(media, media.add(join(tempFolder(), 'gone.png'), 'source')!)).status).toBe(404)
  })

  it('keeps the address of a file until its group ends', async () => {
    const media = new MediaFiles()
    const path = put(join(tempFolder(), 'a.jpg'), 'pic')
    const first = media.add(path, 'source', true)!
    const other = media.add(path, 'result:1')!
    expect(media.add(path, 'source', true)).toBe(first)
    expect(other).not.toBe(first)
    expect((await ask(media, first)).headers.get('Cache-Control')).toBe('max-age=86400')
    media.drop('source')
    expect((await ask(media, first)).status).toBe(404)
    expect((await ask(media, other)).status).toBe(200)
    expect(media.add(path, 'source')).not.toBe(first)
  })
})
