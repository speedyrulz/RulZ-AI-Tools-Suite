import { describe, expect, it, vi } from 'vitest'

// The answers of rulz://flow (flowWindow.ts pictureResponse) and the address check of the window's page in development.

vi.mock('electron', () => ({ app: {}, BrowserWindow: {}, dialog: {}, ipcMain: { handle: () => undefined }, nativeImage: {}, screen: {}, shell: {} }))
const { pictureResponse, sameOrigin } = await import('../src/main/flowWindow')

describe('rulz://flow answers', () => {
  it('never keep a 404: the picture may be there a moment later', async () => {
    const r = pictureResponse({ status: 404 })
    expect(r.status).toBe(404)
    expect(r.headers.get('Cache-Control')).toBe('no-store')
    expect(r.headers.get('X-Content-Type-Options')).toBe('nosniff')
    expect(r.headers.get('Content-Type')).toBe('text/plain')
  })

  it('keep a picture for an hour, for this PC only', async () => {
    const r = pictureResponse({ status: 200, type: 'image/png', file: 'unused', body: Buffer.from('x') })
    expect(r.headers.get('Cache-Control')).toBe('private, max-age=3600')
    expect(r.headers.get('Content-Type')).toBe('image/png')
    expect(Buffer.from(await r.arrayBuffer()).toString()).toBe('x')
  })
})

describe('the page address in development', () => {
  it('is of the dev server only, not a host that begins the same', () => {
    const base = 'http://localhost:5173'
    expect(sameOrigin('http://localhost:5173/flow.html?theme=dark', base)).toBe(true)
    expect(sameOrigin('http://localhost:5173/', `${base}/`)).toBe(true)
    expect(sameOrigin('http://localhost:51739/flow.html', base)).toBe(false)
    expect(sameOrigin('http://localhost:5173.example.com/flow.html', base)).toBe(false)
    expect(sameOrigin('https://localhost:5173/flow.html', base)).toBe(false)
    expect(sameOrigin('not an address', base)).toBe(false)
    expect(sameOrigin('http://localhost:5173/', 'undefined')).toBe(false)
  })
})
