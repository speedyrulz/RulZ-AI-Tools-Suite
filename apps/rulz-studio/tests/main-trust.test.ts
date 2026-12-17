import { pathToFileURL } from 'node:url'
import { describe, expect, it } from 'vitest'
import { isAllowedExternal, isTrustedSender, isTrustedUrl, mediaCorsOrigin } from '../src/main/trust'

const index = process.platform === 'win32' ? 'C:\\app\\out\\renderer\\index.html' : '/app/out/renderer/index.html'
const prod = { indexHtml: index }
const dev = { indexHtml: index, devUrl: 'http://localhost:5173/' }

describe('trusted pages', () => {
  it('compares parsed origins in dev', () => {
    expect(isTrustedUrl('http://localhost:5173/', dev)).toBe(true)
    expect(isTrustedUrl('http://localhost:5173/#/x', dev)).toBe(true)
    expect(isTrustedUrl('http://localhost:5173.evil.example/', dev)).toBe(false)
    expect(isTrustedUrl('http://localhost:5173@evil.example/', dev)).toBe(false)
    expect(isTrustedUrl('https://localhost:5173/', dev)).toBe(false)
    expect(isTrustedUrl(pathToFileURL(index).href, dev)).toBe(false)
  })
  it('accepts only the exact index.html in production', () => {
    const url = pathToFileURL(index).href
    expect(isTrustedUrl(url, prod)).toBe(true)
    expect(isTrustedUrl(`${url}?x=1#a`, prod)).toBe(true)
    expect(isTrustedUrl(url.replace('index.html', 'other.html'), prod)).toBe(false)
    expect(isTrustedUrl('http://localhost:5173/', prod)).toBe(false)
    expect(isTrustedUrl('not a url', prod)).toBe(false)
  })
  it('checks the sender frame', () => {
    const top = { url: pathToFileURL(index).href, parent: null }
    expect(isTrustedSender({ senderFrame: top }, top, prod)).toBe(true)
    expect(isTrustedSender({ senderFrame: { ...top } }, top, prod)).toBe(false) // another frame object
    expect(isTrustedSender({ senderFrame: { ...top, parent: {} } }, top, prod)).toBe(false)
    expect(isTrustedSender({ senderFrame: null }, top, prod)).toBe(false)
    const evil = { url: 'https://evil.example/', parent: null }
    expect(isTrustedSender({ senderFrame: evil }, evil, prod)).toBe(false)
  })
})

describe('external addresses', () => {
  const servers = ['http://127.0.0.1:8188']
  it('allows server origins and the RulZ GitHub pages only', () => {
    expect(isAllowedExternal('http://127.0.0.1:8188/', servers)).toBe(true)
    expect(isAllowedExternal('http://127.0.0.1:8188/any/path?x=1', servers)).toBe(true)
    expect(isAllowedExternal('http://127.0.0.1:8189/', servers)).toBe(false)
    expect(isAllowedExternal('https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki', servers)).toBe(true)
    expect(isAllowedExternal('https://github.com/speedyrulz', servers)).toBe(true)
    expect(isAllowedExternal('https://github.com/other/repo', servers)).toBe(false)
    expect(isAllowedExternal('http://github.com/speedyrulz/x', servers)).toBe(false)
    expect(isAllowedExternal('https://github.com@evil.example/speedyrulz/', servers)).toBe(false)
    expect(isAllowedExternal('file:///C:/x.exe', servers)).toBe(false)
    expect(isAllowedExternal('https://cloud.vast.ai/instances/', servers)).toBe(true)
    expect(isAllowedExternal('https://huggingface.co/some/model', servers)).toBe(true)
    expect(isAllowedExternal('http://cloud.vast.ai/', servers)).toBe(false)
    expect(isAllowedExternal('https://huggingface.co.evil.example/', servers)).toBe(false)
  })
})

describe('who may read studio-media pictures', () => {
  it('in a built app only the file: page, whose Origin is the string null', () => {
    expect(mediaCorsOrigin('null', prod)).toBe('null')
    expect(mediaCorsOrigin('http://localhost:5173', prod)).toBeUndefined()
    expect(mediaCorsOrigin('https://evil.example', prod)).toBeUndefined()
    expect(mediaCorsOrigin('file://', prod)).toBeUndefined()
  })

  it('in dev only the dev server origin, echoed back', () => {
    expect(mediaCorsOrigin('http://localhost:5173', dev)).toBe('http://localhost:5173')
    expect(mediaCorsOrigin('null', dev)).toBeUndefined()
    expect(mediaCorsOrigin('http://localhost:5173.evil.example', dev)).toBeUndefined()
    expect(mediaCorsOrigin('http://localhost:5174', dev)).toBeUndefined()
  })

  it('sends nothing for a request without an Origin, and never a wildcard', () => {
    for (const page of [prod, dev]) {
      expect(mediaCorsOrigin(null, page)).toBeUndefined()
      expect(mediaCorsOrigin(undefined, page)).toBeUndefined()
      expect(mediaCorsOrigin('', page)).toBeUndefined()
      expect(mediaCorsOrigin('*', page)).toBeUndefined()
    }
  })
})
