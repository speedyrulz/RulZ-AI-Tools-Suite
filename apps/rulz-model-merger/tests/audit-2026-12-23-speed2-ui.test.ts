// Second speed audit of 2026-12-23, the pages: saving a sweep as one image must not block the window.
import { afterEach, expect, it, vi } from 'vitest'
import type { GridJob } from '../src/shared/grid'
import { DEFAULT_RECIPE } from '../src/shared/merge'

const COMPOSE = '../src/renderer/src/components/grid/compose'

afterEach(() => {
  vi.unstubAllGlobals()
})

/** 2 x 1 cells: the first is done, the second failed. */
const job = {
  id: 'g',
  status: 'done',
  request: {
    recipe: { ...DEFAULT_RECIPE, a: 'a', b: 'b' },
    axis: { kind: 'ratio', loraIndex: null, values: [0, 1] },
    axisY: null,
    prompts: ['p'],
    seed: 1,
    templatePath: 't'
  },
  cells: [
    { col: 0, row: 0, status: 'done', file: 'c0.png', error: null, seconds: 1 },
    { col: 1, row: 0, status: 'error', file: null, error: 'x', seconds: null }
  ]
} as unknown as GridJob

/** A canvas without toDataURL, which would compress the whole image on the page's own thread. */
function stubPage(o: { blob: Blob | null; decodes?: boolean }): string[] {
  const log: string[] = []
  const ctx = {
    fillRect: () => undefined,
    fillText: (t: string) => void log.push(`text ${t}`),
    measureText: (t: string) => ({ width: t.length }),
    drawImage: () => void log.push('draw')
  }
  vi.stubGlobal('document', {
    createElement: () => ({
      getContext: () => ctx,
      toBlob: (done: (b: Blob | null) => void, type: string) => {
        log.push(`blob ${type}`)
        setTimeout(() => done(o.blob), 0)
      }
    })
  })
  vi.stubGlobal(
    'Image',
    class {
      naturalWidth = 64
      naturalHeight = 64
      onload = (): void => undefined
      set src(_: string) {
        setTimeout(() => this.onload(), 0)
      }
      async decode(): Promise<void> {
        await new Promise((r) => setTimeout(r, 0))
        log.push('decoded')
        if (o.decodes === false) throw new Error('decode')
      }
    }
  )
  vi.stubGlobal(
    'FileReader',
    class {
      result = ''
      onload = (): void => undefined
      readAsDataURL(b: Blob): void {
        void b.arrayBuffer().then((a) => {
          this.result = `data:${b.type};base64,${Buffer.from(a).toString('base64')}`
          this.onload()
        })
      }
    }
  )
  return log
}

async function compose(): Promise<string> {
  const { composeGridPng } = await import(/* @vite-ignore */ COMPOSE)
  return composeGridPng(job, { 'g/c0.png': 'data:x' })
}

it('decodes each image before it is drawn and compresses with toBlob', async () => {
  const log = stubPage({ blob: new Blob(['png'], { type: 'image/png' }) })
  expect(await compose()).toBe(`data:image/png;base64,${Buffer.from('png').toString('base64')}`)
  expect(log.slice(-4)).toEqual(['decoded', 'draw', 'text Failed', 'blob image/png'])
})

it('still draws an image whose decode() fails', async () => {
  const log = stubPage({ blob: new Blob(['png'], { type: 'image/png' }), decodes: false })
  await compose()
  expect(log).toContain('draw')
})

it('says so when the browser gives no image', async () => {
  stubPage({ blob: null })
  await expect(compose()).rejects.toThrow('The image could not be drawn.')
})
