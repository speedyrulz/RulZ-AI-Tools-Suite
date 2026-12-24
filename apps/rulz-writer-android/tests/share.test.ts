import { beforeEach, describe, expect, it, vi } from 'vitest'

// Handing text to another app (src/lib/share.ts): the phone's share sheet, or the browser's own.

const h = vi.hoisted(() => ({ native: true, shareFile: vi.fn(async () => undefined), shareText: vi.fn(async () => undefined) }))
vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => h.native },
  registerPlugin: () => ({ shareFile: h.shareFile, shareText: h.shareText })
}))

const { SHARE_AS_FILE_OVER, shareFile, shareText } = await import('../src/lib/share')

const doc = { title: 'Ferry', name: 'Ferry.md', mime: 'text/markdown' }

beforeEach(() => {
  h.native = true
  h.shareFile.mockClear()
  h.shareText.mockClear()
  vi.unstubAllGlobals()
})

describe('share on the phone', () => {
  it('sends short text as text and long text as a file', async () => {
    expect(await shareText({ ...doc, text: 'x'.repeat(SHARE_AS_FILE_OVER) })).toBe('shared')
    expect(h.shareText).toHaveBeenCalledWith({ title: 'Ferry', text: 'x'.repeat(SHARE_AS_FILE_OVER) })
    expect(h.shareFile).not.toHaveBeenCalled()
    await shareText({ ...doc, text: 'x'.repeat(SHARE_AS_FILE_OVER + 1) })
    expect(h.shareFile).toHaveBeenCalledWith({ ...doc, text: 'x'.repeat(SHARE_AS_FILE_OVER + 1) })
  })

  it('makes a file name without path separators', async () => {
    await shareFile({ ...doc, name: '../a/b.md', text: 'x' })
    expect(h.shareFile).toHaveBeenCalledWith({ ...doc, name: 'a b.md', text: 'x' })
  })

  it('passes on a failure, so the caller can tell', async () => {
    h.shareFile.mockRejectedValueOnce(new Error('No app can take this.'))
    await expect(shareFile({ ...doc, text: 'x' })).rejects.toThrow('No app can take this.')
  })
})

describe('share in a browser', () => {
  beforeEach(() => void (h.native = false))

  it('uses the browser’s share, and says when it was cancelled', async () => {
    const share = vi.fn(async () => undefined)
    vi.stubGlobal('navigator', { share })
    expect(await shareFile({ ...doc, text: 'x' })).toBe('shared')
    expect(share).toHaveBeenCalledWith({ title: 'Ferry', text: 'x' })
    share.mockRejectedValueOnce(Object.assign(new Error('no'), { name: 'AbortError' }))
    expect(await shareText({ ...doc, text: 'x' })).toBe('cancelled')
    expect(h.shareFile).not.toHaveBeenCalled()
  })

  it('copies where there is no share', async () => {
    const writeText = vi.fn(async () => undefined)
    vi.stubGlobal('navigator', { clipboard: { writeText } })
    expect(await shareText({ ...doc, text: 'x' })).toBe('copied')
    expect(writeText).toHaveBeenCalledWith('x')
  })
})
