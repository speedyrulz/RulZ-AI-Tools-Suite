import { describe, expect, it } from 'vitest'
import { approvedLimit, approveRent, endOf, LIMIT_MAX, withoutCost, worstOfAll } from '@shared/flow/approval'
import { jobOk, type Rental } from '@shared/flow/contract'
import {
  costOf, foldNotes, joinNotes, noteOk, notesOfSpend, openNote, perDay, totalsOf, whichCounts, worstOf, type RentalFile, type RentalNote, type Renter
} from '@shared/flow/rentals'
import { answerRequest, newState, readRequest, readState, readWorkflow, type Around, type FlowRequest, type RunState, type Workflow } from '@shared/flow/run'
import { jobOpen, stepOfOut } from '../../src/runner/ledger'
import { CUT, spendWhole } from '@shared/flow/rentals'
import { CAPTION_RENTAL, RENTAL, rented, rentsTwice } from './world'

const AT = 1_797_780_000_000
const HOUR = 3_600_000
const KEY = 'rulz-flow-9f3a51c27be04d18'
const OTHER = 'rulz-flow-0000000000000001'
const rental = (state: Rental['state'], more: Partial<Rental> = {}): Rental => ({
  key: KEY, label: 'rulz-trainer-1a2b3c4d', state, instance: ['asked', 'unclear', 'none'].includes(state) ? null : 5, gpu: 'RTX 4090', pricePerHour: 0.7,
  diskPerDay: 0.5, mostTraffic: 0.5, startedAt: AT, timerEndsAt: state === 'running' ? AT + 4.5 * HOUR : null, ...more
})
const file = (at: number, r: Rental, step: string | null = '7-train', out = 'steps/7-train'): RentalFile => ({ at, out, step, rentals: [r] })
const flow = (...a: Parameters<typeof rented>): Workflow => withoutCost(readWorkflow(rented(...a))!)
const renter: Renter = { of: (id) => (id === '8-test' ? '7-train' : id), hours: () => 4 }
const fold = (files: RentalFile[], old: RentalNote[] = [], now = AT + HOUR): RentalNote[] => foldNotes(old, files, renter, now)

describe('which file counts', () => {
  const state = (...files: RentalFile[]): string => whichCounts(files).get(KEY)!.rental.state

  it('is the one written last', () => {
    expect(state(file(1, rental('running')), file(2, rental('stopped')))).toBe('stopped')
    expect(state(file(2, rental('running')), file(1, rental('stopped')))).toBe('running')
  })

  it('but deleted and none are final, whenever they were written', () => {
    for (const s of ['deleted', 'none'] as const) {
      expect(state(file(1, rental(s)), file(2, rental('running')))).toBe(s)
      expect(state(file(2, rental('running')), file(1, rental(s)))).toBe(s)
    }
  })

  it('and of two written at the same moment the one with something left to end', () => {
    expect(state(file(1, rental('stopped')), file(1, rental('running')))).toBe('running')
    expect(state(file(1, rental('running')), file(1, rental('stopped')))).toBe('running')
  })

  it('keeps each machine apart', () => {
    const both = whichCounts([{ at: 1, out: null, step: null, rentals: [rental('running'), rental('stopped', { key: OTHER })] }])
    expect([both.get(KEY)!.rental.state, both.get(OTHER)!.rental.state]).toEqual(['running', 'stopped'])
  })
})

describe('the record of the rentals', () => {
  it('forgets none whose file is gone, and knows its step, its folders and its highest price', () => {
    const one = fold([file(1, rental('running', { held: true }))])
    expect(one).toMatchObject([{ step: '7-train', outs: ['steps/7-train'], hours: 4, price: 0.7, settledAt: null }])
    const two = fold([file(2, rental('running', { pricePerHour: 0.75 }), '8-test', 'steps/8-test')], one)
    expect(two).toMatchObject([{ step: '7-train', outs: ['steps/7-train', 'steps/8-test'], price: 0.75, rental: { state: 'running' } }])
    expect(two[0].rental).not.toHaveProperty('held')
    const three = fold([], two)
    expect(three).toEqual(two)
    expect(three.every(noteOk)).toBe(true)
    // the time it ended is noted once
    const over = fold([file(3, rental('deleted'), null, 'ends/1')], three, AT + 2 * HOUR)
    expect(fold([], over, AT + 9 * HOUR)[0].settledAt).toBe(AT + 2 * HOUR)
  })

  it('is found again in the spending record, up to a line that was cut off', () => {
    const [n] = fold([file(1, rental('running'))])
    const text = `${JSON.stringify({ at: 1, note: { ...n, at: 0 } })}\nrubbish\n${JSON.stringify({ at: 2, note: n })}\n{"at":3,"note":{"ren`
    expect(notesOfSpend(text)).toEqual([n])
    expect(joinNotes([], notesOfSpend(text))).toEqual([n])
    expect(joinNotes([{ ...n, price: 9 }], [n])).toMatchObject([{ price: 9 }])
  })

  it('of two notes the newer one counts, whichever record has it, with the higher price', () => {
    const [n] = fold([file(5, rental('running'))])
    const later = { ...n, at: 9, price: 0.6, rental: rental('stopped'), settledAt: AT + 2 * HOUR }
    for (const [saved, spend] of [[n, later], [later, n]]) {
      expect(joinNotes([saved], [spend])).toMatchObject([{ at: 9, price: 0.7, settledAt: AT + 2 * HOUR, rental: { state: 'stopped' } }])
    }
    // of two equally new ones the state's, which alone has the files that are missing
    const missing = { ...n, missing: ['a'], missingCount: 1 }
    expect(joinNotes([missing], [{ ...n, price: 0.9 }])).toEqual([{ ...missing, price: 0.9 }])
    expect(joinNotes([n], [missing])).toEqual([n])
    // gone is final, whenever it was written
    const over = { ...n, at: 1, rental: rental('deleted'), settledAt: AT + HOUR }
    for (const [saved, spend] of [[n, over], [over, n]]) expect(joinNotes([saved], [spend])).toMatchObject([{ rental: { state: 'deleted' } }])
    // and what was counted for either stays counted
    const most = { ...n, at: 1, last: { at: AT + 3 * HOUR, spent: 2.6 } }
    for (const [saved, spend] of [[n, most], [most, n]]) expect(joinNotes([saved], [spend])[0].last).toEqual(most.last)
  })

  it('is whole only when every line can be read, besides one that a runner did not get to finish', () => {
    const line = JSON.stringify({ at: 1, note: fold([file(1, rental('running'))])[0] })
    for (const good of ['', `${line}\n`, `${line}\n{"at":3,"no`, `${line}\n{"at":3,"no${CUT}${line}\n`]) expect(spendWhole(good), good).toBe(true)
    for (const bad of [`${line}\nrubbish\n${line}\n`, `{"at":3,"no\n${line}\n`, `{"at":1}\n${line}\n`]) expect(spendWhole(bad), bad).toBe(false)
  })

  it('knows the step of a folder, also of a later attempt', () => {
    const w = flow()
    expect(['7-train', '7-train-2', '7-train-12', '9-x', '7-train-b'].map((n) => stepOfOut(w, n)?.id ?? null)).toEqual(['7-train', '7-train', '7-train', null, null])
  })
})

describe('what they cost', () => {
  const cost = (r: Rental, now = AT + HOUR, more: Partial<RentalNote> = {}): ReturnType<typeof costOf> => costOf({ ...fold([file(1, r)], [], now)[0], ...more }, now)

  it('at most the hours, the 30 minutes for the files, and all of the traffic', () => {
    expect(worstOf({ pricePerHour: 0.8, hours: 4, mostTraffic: 0.5 })).toBe(4.1)
    expect(cost(rental('running'))).toEqual({ spent: 1.2, committed: 2.45 })
    // (a price that the contract raised)
    expect(cost(rental('running', { pricePerHour: 0.8 }))!.committed).toBeCloseTo(0.8 * 3.5, 6)
    // never above that, however late it is seen
    expect(cost(rental('running'), AT + 99 * HOUR)).toEqual({ spent: 3.65, committed: 0 })
    // a timer that runs longer than was approved counts
    expect(cost(rental('running', { timerEndsAt: AT + 10 * HOUR }))!.committed).toBeCloseTo(0.7 * 9, 6)
  })

  it('counts a rent without an answer in full, a stopped machine up to its end, and one that never was as nothing', () => {
    for (const s of ['asked', 'unclear'] as const) expect(cost(rental(s))).toEqual({ spent: 0, committed: 3.65 })
    expect(cost(rental('stopped'))).toEqual({ spent: 1.2, committed: 0 })
    // (first seen to be over after an hour, and looked at again much later)
    expect(costOf(fold([file(1, rental('deleted'))], [], AT + HOUR)[0], AT + 9 * HOUR)).toEqual({ spent: 1.2, committed: 0 })
    expect(cost(rental('none', { startedAt: null }))).toEqual({ spent: 0, committed: 0 })
  })

  it('never less than was counted before, and all it can cost when the clock contradicts itself', () => {
    const [ran] = fold([file(1, rental('running'))], [], AT + 4 * HOUR)
    expect(costOf(ran, AT + 4 * HOUR)).toMatchObject({ spent: 3.3 })
    // set back by three hours: nobody knows how long it runs
    expect(costOf(ran, AT + HOUR)).toEqual({ spent: 3.65, committed: 0 })
    const [over] = fold([file(2, rental('stopped'))], [ran], AT + HOUR)
    expect(costOf(over, AT + 9 * HOUR)).toEqual({ spent: 3.65, committed: 0 })
    // a clock that is set right by a minute is no contradiction, and lowers nothing
    expect(costOf(ran, AT + 4 * HOUR - 60_000)).toEqual({ spent: 3.3, committed: 0.35 })
    // it ended before it began, or its timer did
    expect(costOf({ ...over, last: undefined, settledAt: AT - HOUR }, AT + HOUR)).toEqual({ spent: 3.65, committed: 0 })
    expect(cost(rental('running', { timerEndsAt: AT - HOUR }))).toEqual({ spent: 1.2, committed: 2.45 })
    // a price that is lower now changes nothing of what was spent
    expect(costOf({ ...ran, price: 0.1 }, AT + 4 * HOUR)!.spent).toBe(3.3)
  })

  it('never takes unknown for nothing', () => {
    const n = fold([file(1, rental('starting'))])[0]
    expect(costOf({ ...n, hours: null }, AT)).toBeNull()
    expect(totalsOf([n, { ...n, hours: null }], AT + HOUR)).toMatchObject({ known: false })
    expect(totalsOf([n, { ...n, rental: rental('deleted') }], AT + HOUR)).toMatchObject({ known: true })
    expect(perDay(rental('stopped', { diskPerDay: null }))).toBeNull()
    expect([perDay(rental('running')), perDay(rental('stopped')), perDay(rental('deleted'))]).toEqual([16.8, 0.5, 0])
  })
})

describe('the approval', () => {
  it('needs a limit that each machine fits into, and numbers that fit the contract', () => {
    const w = flow()
    expect(approveRent(w, 5)).toEqual({ limit: 5, rentals: { '7-train': RENTAL, '8-test': { use: 'step:7-train', then: 'delete' } } })
    for (const no of [undefined, null, '5', NaN, Infinity, 0, -1]) expect(approveRent(w, no)).toMatch(/^Type how much/)
    expect(approveRent(w, LIMIT_MAX + 1)).toMatch(/at most/)
    expect(approveRent(w, 4.1)).toMatchObject({ limit: 4.1 })
    expect(approveRent(w, 4.09)).toMatch(/may cost \$4\.10, which is more than the limit of \$4\.09/)
    for (const more of [{ pricePerHour: 0 }, { pricePerHour: '1' }, { hours: 200 }, { gpus: [] }, { mostTraffic: -1 }, { diskGb: 0.5 }, { extra: 1 }]) {
      expect(approveRent(flow('delete', 'delete', more), 500), JSON.stringify(more)).toMatch(/numbers for the machine of step 7-train do not fit/)
    }
    const local = readWorkflow({ version: 1, name: 'a', steps: [(rented() as { steps: object[] }).steps[0]] })!
    expect(approveRent(local, 5)).toBeNull()
  })

  it('needs a limit that all machines fit into together, and says their sum', () => {
    const w = withoutCost(readWorkflow(rentsTwice())!)
    // (1.70 for captioning, 4.10 for the training; its test rents nothing)
    expect(worstOfAll(w)).toBe(5.8)
    expect(approveRent(w, 5.8)).toMatchObject({ limit: 5.8, rentals: { '4-caption': CAPTION_RENTAL, '7-train': RENTAL, '8-test': { use: 'step:7-train', then: 'delete' } } })
    expect(approveRent(w, 5.79)).toBe('The machines of this workflow may cost $5.80 together, which is more than the limit of $5.79.')
    expect(approveRent(w, 4.09)).toMatch(/machine of step 7-train may cost \$4\.10/)
    // two prices that add up to a hair more than their sum
    const thirds = withoutCost(readWorkflow(rentsTwice({ pricePerHour: 0.1, hours: 0.5, mostTraffic: 0 }, { pricePerHour: 0.2, hours: 0.5, mostTraffic: 0 }))!)
    expect(approveRent(thirds, 0.3)).toMatchObject({ limit: 0.3 })
    expect(worstOfAll(readWorkflow({ version: 1, name: 'a', steps: [(rented() as { steps: object[] }).steps[0]] })!)).toBeNull()
  })

  it('needs the model of the captions, and compares it with the rest', () => {
    const { model: _, ...none } = CAPTION_RENTAL
    const of = (rental: object): Workflow => {
      const w = readWorkflow(rentsTwice())!
      return withoutCost({ ...w, steps: w.steps.map((s) => (s.id === '4-caption' ? { ...s, where: { place: 'vast', rental } } as typeof s : s)) })
    }
    for (const bad of [none, { ...none, model: 'a' }, { ...none, model: { name: 'a' } }, { ...none, model: { name: '', value: 'a' } }, { ...CAPTION_RENTAL, then: 'hold' }]) {
      const w = of(bad)
      expect(approveRent(w, 500), JSON.stringify(bad)).toMatch(/numbers for the machine of step 4-caption do not fit/)
    }
    // no other step has one
    expect(approveRent(flow('delete', 'delete', { model: CAPTION_RENTAL.model }), 500)).toMatch(/step 7-train do not fit/)
    const w = of(CAPTION_RENTAL)
    const a = { version: 1, at: 5, apps: {}, rent: approveRent(w, 6) }
    expect(approvedLimit(w, a, a)).toEqual({ limit: 6 })
    const other = of({ ...CAPTION_RENTAL, model: { name: CAPTION_RENTAL.model.name, value: 'another' } })
    expect(approvedLimit(other, a, a)).toMatch(/not the one you approved/)
    expect(approvedLimit(w, { ...a, rent: approveRent(other, 6) }, a)).toMatch(/not the one you approved/)
  })

  it('stays what it was for a workflow that was approved before the sum was asked for', () => {
    const w = withoutCost(readWorkflow(rentsTwice())!)
    const rent = { ...(approveRent(w, 6) as object), limit: 5 }
    expect(approveRent(w, 5)).toMatch(/together/)
    expect(approvedLimit(w, { at: 5, rent }, { at: 5, rent })).toEqual({ limit: 5 })
    // (each machine alone must still fit)
    const low = { ...rent, limit: 4 }
    expect(approvedLimit(w, { at: 5, rent: low }, { at: 5, rent: low })).toMatch(/not the one you approved/)
  })

  it('never leaves the limit in the workflow', () => {
    const w = readWorkflow(rented('delete', 'delete', { mostCost: 77 }))!
    expect(JSON.stringify(withoutCost(w))).not.toMatch(/77/)
    expect(JSON.stringify(approveRent(w, 5))).not.toMatch(/77/)
  })

  it('counts only when both records and the workflow are the same', () => {
    const w = flow()
    const a = { version: 1, at: 5, apps: {}, rent: approveRent(w, 5) }
    const copy = { version: 1, folder: 'D:\\x', at: 5, rent: approveRent(w, 5) }
    expect(approvedLimit(w, a, copy)).toEqual({ limit: 5 })
    for (const [x, y, z] of [[w, undefined, copy], [w, a, undefined], [w, { ...a, at: 6 }, copy], [w, { ...a, rent: approveRent(w, 6) }, copy], [flow('hold', 'stop'), a, copy], [flow('delete'), a, copy]] as const) {
      expect(approvedLimit(x, y, z)).toMatch(/nothing is rented/)
    }
  })

  it('says what becomes of a machine: what its last step was approved to do', () => {
    expect([endOf(flow('hold', 'delete'), '7-train'), endOf(flow('hold', 'stop'), '7-train'), endOf(flow('delete'), '7-train'), endOf(flow('stop'), '7-train'), endOf(flow(), null)]).toEqual(['delete', 'stop', 'delete', 'stop', 'stop'])
  })
})

describe('the job of a step on vast.ai', () => {
  const w = flow()
  const job = { key: KEY, state: 'started' as const, programs: [], rentals: [rental('running')] }
  const notes = (s: Rental['state']): RentalNote[] => fold([file(2, rental(s), null, 'ends/1')])

  it('is over when its machine is, whatever its own file still says', () => {
    expect(jobOpen(job, w.steps[1], notes('running'))).toBe(true)
    for (const s of ['stopped', 'deleted', 'none'] as const) expect(jobOpen(job, w.steps[1], notes(s))).toBe(false)
    expect(jobOpen(job, w.steps[1], [])).toBe(true)
    expect(jobOpen({ ...job, rentals: [] }, w.steps[1], notes('deleted'))).toBe(true)
    expect(jobOpen({ ...job, programs: [{ pid: 1, startedAt: AT, exe: 'x' }] }, w.steps[1], notes('deleted'))).toBe(true)
    expect(jobOpen(job, w.steps[0], notes('deleted'))).toBe(true)
    expect(jobOpen('damaged', w.steps[1], notes('deleted'))).toBe(true)
    expect(jobOpen('none', w.steps[1], [])).toBe(false)
  })

  it('may hold its machine only with the approval of its step', () => {
    const held = { contract: 1, ...job, state: 'ended', rentals: [rental('running', { held: true })] }
    expect([jobOk(held), jobOk(held, w.steps[1]), jobOk(held, flow('delete').steps[1])]).toEqual([false, true, false])
  })
})

describe('what the user asks for one machine', () => {
  const w = flow()
  const around: Around = { live: false, openJob: () => false, items: () => null, settingsOk: () => true }
  const at = (status: RunState['status'], state: Rental['state']): RunState => ({ ...newState(w), status, rentals: fold([file(1, rental(state))]) })
  const ask = (more: object = {}): FlowRequest => ({ request: 'rental', how: 'delete-anyway', key: KEY, label: 'rulz-trainer-1a2b3c4d', instance: 5, ...more }) as FlowRequest
  const answer = (s: RunState, r: FlowRequest, more: Partial<Around> = {}): unknown => {
    const a = answerRequest(w, s, r, { ...around, ...more })
    return 'no' in a ? a.no : a.state.asked
  }

  it('names it as it was shown', () => {
    expect(readRequest(ask())).toEqual(ask())
    for (const bad of [{ how: 'delete' }, { key: 'x' }, { label: '' }, { instance: null }, { instance: 'a' }, { how: 'dismiss' }]) {
      const read = readRequest(ask(bad))
      expect(read === null || (bad as { label?: string }).label === '', JSON.stringify(bad)).toBe(true)
    }
    expect(readRequest(ask({ how: 'dismiss', instance: null }))).not.toBeNull()
    expect(answer(at('closed', 'stopped'), ask())).toEqual({ key: KEY, how: 'delete-anyway' })
    for (const wrong of [{ instance: 6 }, { label: 'x' }, { key: OTHER }]) expect(answer(at('closed', 'stopped'), ask(wrong))).toMatch(/not the one that was shown/)
    expect(answer(at('done', 'deleted'), ask())).toMatch(/not the one that was shown/)
  })

  it('is for a workflow that rests', () => {
    expect(answer(at('failed', 'running'), ask(), { live: true })).toMatch(/is at work/)
    expect(answer(at('working', 'running'), ask())).toMatch(/was interrupted/)
    expect(answer(at('failed', 'unclear'), ask({ how: 'dismiss', instance: null }))).toEqual({ key: KEY, how: 'dismiss' })
  })
})

describe('state.json with rentals', () => {
  it('is read again whole, and is damaged when a rental is', () => {
    const w = flow()
    const s: RunState = {
      ...newState(w), rentals: fold([file(1, rental('running'))]), unread: ['steps/7-train'], after: 'done', rentalError: 'x', asked: { key: KEY, how: 'end' },
      end: { n: 1, keys: [KEY], how: 'delete', command: { pid: 1, startedAt: 1, startedBy: 1, program: 'x' } },
      look: { at: 1, sure: false, left: [{ key: KEY, instance: 5, label: 'a', gpu: 'b', status: 'running', billing: true, perDay: null }], why: 'x' }
    }
    const read = (x: object): unknown => readState(JSON.parse(JSON.stringify(x)), w)
    expect(read(s)).toEqual(s)
    expect(openNote((read(s) as RunState).rentals![0])).toBe(true)
    for (const bad of [{ rentals: [{}] }, { rentals: [{ ...s.rentals![0], rental: { ...rental('running'), instance: null } }] }, { end: { ...s.end, keys: [] } }, { asked: { key: KEY, how: 'rent' } }, { after: 'x' }, { look: { at: 1 } }]) {
      expect(read({ ...s, ...bad }), JSON.stringify(bad)).toBe('damaged')
    }
  })
})
