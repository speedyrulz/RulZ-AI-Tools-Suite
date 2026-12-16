import { describe, expect, it } from 'vitest'
import type { RentalView } from '@shared/rental'
import { diskPriceUnknown, headerState, headerText } from '@renderer/lib/rental'

const view = (v: Partial<RentalView>): RentalView =>
  ({ phase: 'ready', connected: true, error: null, ask: null, dollarsPerHour: 0.3, storageDollarsPerHour: 0.01, spentDollars: 1, ...v }) as RentalView

describe('the rental in the window header', () => {
  it('says on every page that something is wrong with it', () => {
    expect(headerState(view({}))).toMatchObject({ label: 'ready', tone: 'ok' })
    expect(headerState(view({ error: 'It reached its limit, but could not be stopped.' }))).toMatchObject({ label: 'needs a look', tone: 'danger' })
  })

  it('never calls an unknown disk price free', () => {
    const r = view({ phase: 'stopped', dollarsPerHour: 0, storageDollarsPerHour: null })
    expect(diskPriceUnknown(r)).toBe(true)
    expect(headerText(r)).toContain('price unknown')
    expect(headerText(r)).not.toContain('$0.00/h')
    expect(headerText(view({ phase: 'stopped', dollarsPerHour: 0.01 }))).toContain('$0.01/h')
  })
})
