import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { createExportStore, ExportDatasetBody, ExportDatasetDialog, ExportDatasetFooter } from '@renderer/components/gallery/ExportDataset'
import { TooltipProvider } from '@renderer/components/ui'
import { api } from '@renderer/lib/api'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
beforeEach(async () => {
  h = await boot()
})
afterEach(teardown)

const settle = () => new Promise((r) => setTimeout(r, 0))
const html = (el: ReturnType<typeof createElement>): string => renderToString(createElement(TooltipProvider, null, el)).replaceAll('<!-- -->', '')
const state = () => h.fake.fake.state
const ids = () => state().items.slice(0, 3).map((i) => i.id)

describe('the Export for training dialog', () => {
  it('shows the preview, needs a folder, then the result', async () => {
    const store = createExportStore(ids())
    await store.getState().refresh()
    const body = () => html(createElement(ExportDatasetBody, { state: store.getState() }))
    const footer = () => html(createElement(ExportDatasetFooter, { state: store.getState(), onClose: () => undefined }))
    expect(body()).toContain('3 pictures')
    expect(body()).toContain('No folder chosen yet')
    expect(footer()).toMatch(/disabled=""[^>]*>.*Export/)
    await store.getState().chooseFolder()
    expect(body()).toContain('gets number 001')
    expect(footer()).not.toContain('disabled=""')
    await store.getState().run()
    expect(body()).toContain('3 pictures and')
    expect(footer()).toContain('Open folder')
    expect(state().datasetRuns).toEqual([{ ids: ids(), removeWord: '', keepText: false }])
  })

  it('drops the late answer for a word typed over, and starts fresh each time', async () => {
    const answers: (() => void)[] = []
    const real = api().datasets.preview
    api().datasets.preview = (i, o) =>
      new Promise((done) => answers.push(() => void real(i, o).then((p) => done({ ...p, skipped: [{ id: o.removeWord, reason: 'grid' }] }))))
    const store = createExportStore(ids())
    store.getState().setRemoveWord('a')
    store.getState().setRemoveWord('ab')
    answers[1]()
    await settle()
    answers[0]()
    await settle()
    expect(store.getState().preview?.skipped[0].id).toBe('ab')
    expect(createExportStore(ids()).getState()).toMatchObject({ removeWord: '', folder: null, result: null, preview: null })
  })

  it('shows why a folder was refused', async () => {
    api().datasets.chooseFolder = async () => {
      throw new Error('Not there.')
    }
    const store = createExportStore(ids())
    await store.getState().chooseFolder()
    expect(html(createElement(ExportDatasetBody, { state: store.getState() }))).toContain('Not there.')
  })

  it('draws nothing while it is closed', () => {
    expect(html(createElement(ExportDatasetDialog, { ids: ids(), open: false, onOpenChange: () => undefined }))).not.toContain('Export for training')
  })
})
