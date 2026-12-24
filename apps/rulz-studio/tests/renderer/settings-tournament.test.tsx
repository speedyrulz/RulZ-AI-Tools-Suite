import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { TooltipProvider } from '@renderer/components/ui'
import { SettingsPage, TournamentCopiesRow } from '@renderer/pages/SettingsPage'
import { boot, teardown } from './helpers'

beforeEach(async () => {
  await boot()
})
afterEach(teardown)

const row = (info: Parameters<typeof TournamentCopiesRow>[0]['info']): string =>
  renderToString(createElement(TournamentCopiesRow, { info, onOpen: () => undefined })).replaceAll('<!-- -->', '')

describe('the Image Tournament copies on the Settings page', () => {
  it('is on the page at once, before anything is counted', () => {
    const out = renderToString(createElement(TooltipProvider, null, createElement(SettingsPage))).replaceAll('<!-- -->', '')
    expect(out).toContain('Copies for Image Tournament: counting')
    expect(out).toContain('Open folder')
  })

  it('says how many files and how large, and that the app never deletes them', () => {
    const out = row({ path: 'D:\\x\\Tournament', files: 12, bytes: 25 * 1024 * 1024 })
    expect(out).toContain('Copies for Image Tournament: 12 files, 25 MiB')
    expect(out).toContain('never deletes them')
    expect(row({ path: 'x', files: 1, bytes: 1024 * 1024 })).toContain('1 file, 1 MiB')
    expect(row({ path: 'x', files: 0, bytes: 0 })).toContain('0 files, 0 MiB')
    expect(row(false)).toContain('size not known')
  })
})
