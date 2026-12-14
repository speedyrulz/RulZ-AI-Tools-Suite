import { describe, expect, it } from 'vitest'
import { CLOUD_NOTE, RENTAL_NOTE } from '../src/shared/modes'
import type { PendingPrompt, StuckRequest } from '../src/shared/types'
import { helperAnswer, helperChoices, helperMarker, helperWarning } from '../src/lib/stuckHelp'
import { checkPress, type NotificationPress, type PressContext } from '../src/lib/notificationAnswer'

const stuck = (over: Partial<StuckRequest> = {}): StuckRequest => ({ id: 's1', kind: 'stuck', message: 'I keep failing.', reason: 'errors', ...over })
const others: StuckRequest['others'] = [
  { id: 'local-7b', label: 'local-7b', where: 'local' },
  { id: 'vast/big', label: 'big', where: 'rental' },
  { id: 'openrouter/x', label: 'x', where: 'cloud' }
]

describe('Get help from another model (phone)', () => {
  it('is offered only when the computer sent other models', () => {
    // A computer older than 0.29.0 never sends `others`: no button, so the phone never sends it a choice it cannot follow.
    expect(helperChoices(stuck())).toEqual([])
    expect(helperChoices(stuck({ others: [] }))).toEqual([])
    expect(helperChoices(stuck({ reason: 'limit' }))).toEqual([])
    expect(helperChoices(stuck({ others }))).toEqual(others)
    expect(helperChoices(null)).toEqual([])
    const question: PendingPrompt = { id: 'q1', kind: 'question', question: 'Which colour?' }
    expect(helperChoices(question)).toEqual([])
  })

  it('drops entries it cannot show', () => {
    const odd = [{ id: '', label: 'none', where: 'local' }, { id: 'a', label: 'a', where: 'moon' }, null, { id: 'b', label: 'b', where: 'local' }] as never
    expect(helperChoices(stuck({ others: odd })).map((m) => m.id)).toEqual(['b'])
  })

  it('marks and warns about models off the computer, and sends their yes', () => {
    expect(others!.map(helperMarker)).toEqual(['', 'Rented computer', 'OpenRouter, costs money'])
    expect(others!.map(helperWarning)).toEqual(['', RENTAL_NOTE, CLOUD_NOTE])
    expect(helperAnswer(others![0])).toEqual({ kind: 'stuck', decision: 'helper', model: 'local-7b' })
    expect(helperAnswer(others![1])).toEqual({ kind: 'stuck', decision: 'helper', model: 'vast/big', offMachineOk: true })
    expect(helperAnswer(others![2])).toEqual({ kind: 'stuck', decision: 'helper', model: 'openrouter/x', offMachineOk: true })
  })

  it('is never answered from a notification: only Keep going and Stop are', () => {
    const prompt = stuck({ others })
    const press = (decision: string): NotificationPress => ({ computerId: 'c1', projectPath: 'C:\\Code\\App', promptId: 's1', kind: 'stuck', decision }) as NotificationPress
    const ctx: PressContext = { computerId: 'c1', computerName: 'PC', connected: true, projectPath: 'C:\\Code\\App', prompt } as PressContext
    expect(checkPress(press('continue'), ctx)).toEqual({ ok: true, answer: { kind: 'stuck', decision: 'continue' } })
    expect(checkPress(press('stop'), ctx)).toEqual({ ok: true, answer: { kind: 'stuck', decision: 'stop' } })
    expect(checkPress(press('helper'), ctx)).toMatchObject({ ok: false })
  })
})
