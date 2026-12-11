import { describe, expect, it } from 'vitest'
import { PROD_CSP, productionCsp } from '../electron.vite.config'

function directive(csp: string, name: string): string[] {
  const part = csp.split(';').map((s) => s.trim()).find((s) => s.startsWith(`${name} `))
  return part ? part.split(/\s+/).slice(1) : []
}

describe('production CSP', () => {
  it('lets the grid drawing fetch studio-media: pictures, and still shows them', () => {
    expect(directive(PROD_CSP, 'connect-src')).toEqual(["'self'", 'studio-media:'])
    expect(directive(PROD_CSP, 'img-src')).toContain('studio-media:')
    expect(directive(PROD_CSP, 'script-src')).toEqual(["'self'"])
  })

  it('lets a <video> play studio-media: files (media-src), and nothing else beyond its own files and blobs', () => {
    expect(directive(PROD_CSP, 'media-src')).toEqual(["'self'", 'blob:', 'studio-media:'])
    // the rest stays as strict as before
    expect(directive(PROD_CSP, 'default-src')).toEqual(["'self'"])
    expect(PROD_CSP).not.toMatch(/https?:|\*/)
  })

  it('is what the built index.html gets', () => {
    const plugin = productionCsp() as unknown as { transformIndexHtml: (html: string) => string }
    const html = plugin.transformIndexHtml('<html><head></head></html>')
    expect(html).toContain("connect-src 'self' studio-media:")
  })
})
