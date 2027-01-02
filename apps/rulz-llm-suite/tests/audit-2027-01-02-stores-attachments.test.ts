// Text files that are not UTF-8 attached to a chat: UTF-16 (PowerShell's ">" and Notepad's "Unicode") and Windows-1252.
import { expect, it, vi } from 'vitest'

vi.stubGlobal('window', { rulz: { invoke: async () => null, on: () => () => undefined } })

it('a UTF-16 text file is attached as readable text', async () => {
  const { filesToAttachments } = await import('../src/renderer/src/lib/attachments')
  const bytes = Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('Get-Process output: café', 'utf16le')])
  const r = await filesToAttachments([new File([new Uint8Array(bytes)], 'out.txt', { type: 'text/plain' })])
  expect(r.errors).toEqual([])
  expect(r.attachments[0].text).toBe('Get-Process output: café')
})

it('a Windows-1252 text file keeps its accents', async () => {
  const { filesToAttachments } = await import('../src/renderer/src/lib/attachments')
  const r = await filesToAttachments([new File([new Uint8Array(Buffer.from('café', 'latin1'))], 'old.txt', { type: 'text/plain' })])
  expect(r.attachments[0].text).toBe('café')
})

it('UTF-8 with a mark at the start and damaged letters stays UTF-8, and a binary file is refused', async () => {
  const { filesToAttachments } = await import('../src/renderer/src/lib/attachments')
  const utf8 = Buffer.concat([Buffer.from('\uFEFFnaïve café', 'utf8'), Buffer.from([0xff])])
  const r = await filesToAttachments([new File([new Uint8Array(utf8)], 'a.txt'), new File([new Uint8Array([1, 0, 2])], 'b.log')])
  expect(r.attachments.map((a) => a.text)).toEqual(['naïve café\uFFFD'])
  expect(r.errors).toEqual(['b.log is not a text file, so it was not attached'])
})
