// What the Workflows window says and offers about rented machines (docs/workflow-screens, 9 to 17). Nothing here rents anything
// or reaches a network.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { approveRent, rentalAsk } from '@shared/flow/approval'
import { requestOk } from '@shared/flow/contract'
import { NO_ANSWER, usd } from '@shared/flow/rentals'
import { answerRequest, readRequest, readWorkflow, type JobStep, type Workflow } from '@shared/flow/run'
import { groupOf, offersOf } from '@shared/flow/view'
import type { Facts, FlowApi, MoneyView, RentalQuestion, RentalView, RunRow, RunView, StepStateV } from '@shared/flow/window'
import { makeFakeFlow, type FakeOptions } from '../src/renderer/src/flow/fake'
import { LIVE_PHASES } from '../src/renderer/src/flow/fake/rented'
import { howItWent, needsUser, rentedBand, rentedTiles, rowBadge, runBadge, runCardRow, runProgressText, stepBadgeIn, stepMeta, stepValue } from '../src/renderer/src/flow/model'
import {
  answerer, answerLocked, askedOf, boxFor, costPerDay, deleteWords, leftLine, leftMachines, lineHasCost, machineLine, missingList, rentalRequest, rentedNow, rentedRows, requestMark, rowMachine, saveWords, settledSince, spentTile, unreadText, whenText
} from '../src/renderer/src/flow/rent'
import {
  answersFromWorkflow, buildWorkflow, defaultAnswers, fieldProblems, gpusText, GPU_CHOICES, mostItCosts, noVast, problemsOf, readLimit, setupSteps, trainAsk, usdUp, type Answers, type RentAnswers
} from '../src/renderer/src/flow/workflow'

const NOW = new Date(2026, 11, 25, 15, 11).getTime()
const HOUR = 3_600_000
// The screens ask the clock themselves, and a time of another day is written with its date.
beforeAll(() => void vi.useFakeTimers({ toFake: ['Date'], now: NOW }))
afterAll(() => void vi.useRealTimers())
const saved = (name: string): { name: string; value: unknown } => ({ name, value: { name } })
const RENT = defaultAnswers().rent
function answers(rent: Partial<RentAnswers> = {}, over: Partial<Answers> = {}): Answers {
  return {
    ...defaultAnswers(), name: 'mira_v1', trigger: 'mira_v1', website: 'https://example.com/gallery', gpu: 'GPU-1', prompt: saved('a'), config: saved('b'), prompts: saved('c'),
    trainOn: 'vast', rent: { ...RENT, ...rent }, ...over
  }
}
const step = (w: Workflow, id: string): JobStep => w.steps.find((s) => s.id === id) as JobStep
const plain = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T

const APPS = { 'rulz-trainer': { installed: true, version: '5.3.0', kinds: ['dataset-check', 'train', 'lora-test', 'rental-end'] } }
const facts = (over: Partial<Facts> = {}): Facts => ({ apps: APPS, gpus: [], diskFreeMb: 1, runsFolder: 'D:\\workflows', noRent: null, ...over })

const fake = (o: FakeOptions = {}): FlowApi => makeFakeFlow({ now: NOW, ...o })
async function view(flow: FlowApi, name: string): Promise<RunView> {
  const row = (await flow.overview()).runs.find((r) => r.name === name)!
  const r = await flow.run(row.id)
  if ('error' in r) throw new Error(r.error)
  return r.ok
}
const rental = (over: Partial<RentalView> = {}): RentalView => ({
  key: 'rulz-flow-0000000000000001', step: 'train', label: 'rulz-trainer-00000001', state: 'stopped', instance: 5, gpu: 'RTX 4090', pricePerHour: 0.74, diskPerDay: 0.5, perDay: 0.5,
  spent: 6.44, worst: 6.44, startedAt: NOW - 9 * HOUR, timerEndsAt: NOW - 1.5 * HOUR, endedAt: NOW - 0.5 * HOUR, deletedAt: null, held: false, vanished: false, ...over
})
const money = (over: Partial<MoneyView> = {}): MoneyView => ({
  limit: 8, limitError: null, spent: 6.44, committed: 0, known: true, rentals: [rental()], unread: [], look: null, ending: false, error: null, questions: [], ...over
})
const question = (over: Partial<RentalQuestion> = {}): RentalQuestion => ({
  ask: 'delete-anyway', key: rental().key, label: rental().label, instance: 5, gpu: 'RTX 4090', perDay: 0.5, missing: ['a', 'b'], missingCount: 2, ...over
})

describe('the workflow with a rented machine', () => {
  it('is one the launcher takes: the training holds its machine, the test uses it and ends it', () => {
    const w = buildWorkflow(answers())
    expect(step(w, 'train').where).toEqual({
      place: 'vast', rental: { gpus: ['RTX 4090', 'RTX 5090'], pricePerHour: 0.8, hours: 8, diskGb: 100, mostTraffic: 1, lookHours: 6, mostCost: 0, then: 'hold' }
    })
    expect(step(w, 'test').where).toEqual({ place: 'vast', rental: { use: 'step:train', then: 'delete' } })
    expect(readWorkflow(plain(w))).toEqual(plain(w))
    expect(approveRent(w, 8)).toMatchObject({ limit: 8 })
    // everything else stays on this PC
    for (const s of w.steps) if (s.type === 'job' && !['train', 'test'].includes(s.id)) expect(s.where.place).toBe('this-pc')
  })
  it('without a test the training ends its machine itself', () => {
    const w = buildWorkflow(answers(), false)
    expect(w.steps.map((s) => s.id)).not.toContain('test')
    expect(rentalAsk(step(w, 'train'))!.then).toBe('delete')
    expect(readWorkflow(plain(w))).not.toBeNull()
    expect(approveRent(w, 8)).toMatchObject({ limit: 8 })
  })
  it('every GPU that can be chosen fits the contract', () => {
    for (const gpus of GPU_CHOICES) {
      const w = buildWorkflow(answers({ gpus: [...gpus] }))
      expect(readWorkflow(plain(w)), gpus.join()).not.toBeNull()
      expect(approveRent(w, 8), gpus.join()).toMatchObject({ limit: 8 })
    }
    expect(gpusText(['RTX 4090', 'RTX 5090'])).toBe('RTX 4090 or 5090')
    expect(gpusText(['RTX 3090', 'RTX 4090', 'RTX 5090'])).toBe('RTX 3090, 4090 or 5090')
    expect(gpusText(['RTX 6000Ada', 'L40S'])).toBe('RTX 6000Ada or L40S')
  })
  it('what is typed wrong is named at its box and stops the start; on this PC the boxes do not count', () => {
    const bad: [Partial<RentAnswers>, string][] = [
      [{ price: '' }, 'rentPrice'], [{ price: '0' }, 'rentPrice'], [{ price: '101' }, 'rentPrice'], [{ hours: '0' }, 'rentHours'], [{ hours: '169' }, 'rentHours'],
      [{ disk: '0' }, 'rentDisk'], [{ disk: '1.5' }, 'rentDisk'], [{ data: '-1' }, 'rentData'], [{ data: '1001' }, 'rentData'], [{ look: 'x' }, 'rentLook'], [{ look: '169' }, 'rentLook']
    ]
    for (const [rent, id] of bad) {
      expect(Object.keys(fieldProblems(answers(rent))), JSON.stringify(rent)).toEqual([id])
      expect(Object.keys(fieldProblems(answers(rent, { trainOn: 'this-pc' })))).toEqual([])
    }
    // what the boxes take, the contract takes
    for (const rent of [{ price: '100', hours: '168', disk: '10000', data: '1000', look: '168' }, { price: '0.01', hours: '0.5', disk: '1', data: '0', look: '0' }]) {
      const a = answers(rent)
      expect(fieldProblems(a)).toEqual({})
      const s = step(buildWorkflow(a), 'train')
      expect(requestOk('check', { contract: 1, kind: 'train', workflow: 'a', input: 'later', where: s.where, settings: s.settings })).toBe(true)
    }
  })
  it('says vast.ai where the training and its test run', () => {
    const at = (a: Answers): string[] => setupSteps(a, []).filter((s) => ['caption', 'train', 'test'].includes(s.id)).map((s) => s.ticket)
    expect(at(answers())).toEqual(['This PC', 'vast.ai', 'vast.ai'])
    expect(at(answers({}, { trainOn: 'this-pc' }))).toEqual(['This PC', 'This PC', 'This PC'])
  })
})

describe('the most it can cost', () => {
  it('is the price for the hours and half an hour more, and the data, one machine for both steps', () => {
    expect(usdUp(mostItCosts(buildWorkflow(answers()))!)).toBe('$7.80')
    expect(usdUp(mostItCosts(buildWorkflow(answers({ price: '0.74' })))!)).toBe('$7.29')
    expect(mostItCosts(buildWorkflow(answers({}, { trainOn: 'this-pc' })))).toBeNull()
  })
  it('is never shown lower than it is: typing the shown amount is always enough', () => {
    expect(usdUp(7.8)).toBe('$7.80')
    expect(usdUp(7.804)).toBe('$7.81')
    expect(usdUp(0.1 + 0.2)).toBe('$0.30')
    expect(usdUp(0)).toBe('$0.00')
    for (let cents = 1; cents <= 300; cents += 7) for (const hours of ['0.3', '1', '3.7', '8', '24']) for (const data of ['0', '0.333', '1']) {
      const w = buildWorkflow(answers({ price: `0.${String(cents).padStart(3, '0')}`, hours, data }))
      const shown = usdUp(mostItCosts(w)!).slice(1)
      expect(readLimit(w, shown), `${cents} ${hours} ${data}`).toEqual({ limit: Number(shown), reason: null })
    }
  })
})

describe('the spending limit', () => {
  const w = buildWorkflow(answers())
  it('is approved only when it is an amount that is at least the most it can cost', () => {
    for (const ok of ['7.80', '7.8', '8', ' 8.00 ', '10000']) expect(readLimit(w, ok).reason, ok).toBeNull()
    expect(readLimit(w, '')).toEqual({ limit: null, reason: 'Type your spending limit.' })
    expect(readLimit(w, '7.79').reason).toMatch(/less than the \$7\.80/)
    for (const no of [' ', '0', '7', '-8', '8,00', '8.001', '1e3', '$8', '0x10', 'Infinity', '10000.01']) expect(readLimit(w, no), no).toMatchObject({ limit: null, reason: expect.stringMatching(/\.$/) as string })
  })
  it('what the box takes is what the launcher takes, to the cent', () => {
    for (const r of [{}, { price: '0.33', hours: '7.7', data: '0' }, { price: '1.01', hours: '0.3', data: '0.07' }, { price: '0.79', hours: '12.9', data: '2.5' }]) {
      const v = buildWorkflow(answers(r))
      const enough = Math.round(Number(usdUp(mostItCosts(v)!).slice(1)) * 100)
      for (const [cents, ok] of [[enough - 1, false], [enough, true], [enough + 1, true]] as const) {
        expect(typeof approveRent(v, cents / 100) !== 'string', `${JSON.stringify(r)} ${cents}`).toBe(ok)
        expect(readLimit(v, (cents / 100).toFixed(2)).reason === null, `${JSON.stringify(r)} ${cents}`).toBe(ok)
      }
    }
  })
  it('is in no draft, and not in the answers of an earlier workflow', async () => {
    const a = answers({ gpus: ['RTX 3090'], price: '1.25', hours: '3.5', disk: '60', data: '0', look: '2' })
    const back = answersFromWorkflow(buildWorkflow(a))
    expect(back.rent).toEqual({ gpus: ['RTX 3090'], price: '1.25', hours: '3.5', disk: '60', data: '0.00', look: '2' })
    expect(back.trainOn).toBe('vast')
    expect(JSON.stringify(back)).not.toMatch(/limit/i)
    const flow = fake()
    const draft = await flow.draftFrom((await view(flow, 'lena_v1')).id)
    expect(draft).not.toHaveProperty('ok.limit')
    expect(JSON.stringify(draft)).not.toMatch(/"limit"/)
  })
  it('without it nothing is made', async () => {
    const flow = fake()
    expect(await flow.create({ workflow: w })).toHaveProperty('error')
    expect(await flow.create({ workflow: w, limit: 7 })).toHaveProperty('error')
    expect(await flow.create({ workflow: w, limit: 8 })).toHaveProperty('ok')
  })
})

describe('where vast.ai cannot be used', () => {
  const lists = { caption: { state: 'loading' }, train: { state: 'loading' }, test: { state: 'loading' } } as never
  const old = facts({ apps: { 'rulz-trainer': { ...APPS['rulz-trainer'], kinds: ['train', 'lora-test'] } } })
  it('says why, in one sentence for each', () => {
    expect(noVast(facts())).toBeNull()
    expect(noVast(facts({ noRent: 'Only the installed launcher.' }))).toBe('Only the installed launcher.')
    expect(noVast(old)).toMatch(/cannot rent a machine/)
    expect(noVast(facts({ apps: {} }))).toMatch(/^Install RulZ AI Trainer first/)
  })
  it('an earlier workflow that rented is stopped there, with the reason', () => {
    const stops = (f: Facts, a: Answers): string[] => problemsOf(a, f, lists).filter((p) => p.step === 'train').map((p) => p.text)
    expect(stops(old, answers()).join()).toMatch(/cannot rent a machine.*Or choose This PC/)
    expect(stops(facts(), answers()).join()).not.toMatch(/vast|rent/)
    expect(stops(old, answers({}, { trainOn: 'this-pc' })).join()).not.toMatch(/rent/)
  })
})

describe('what was spent, and whether a rental is left', () => {
  it('a sum that is too low is never a bare number, and unknown is never $0.00', () => {
    expect(spentTile(money())).toEqual({ value: '$6.44', sub: 'at most · limit $8.00' })
    expect(spentTile(money({ known: false, spent: 1.93 }))).toEqual({ value: 'At least $1.93', sub: 'not fully known · limit $8.00' })
    expect(spentTile(money({ known: false, spent: 0 })).value).toBe('Not known')
    expect(spentTile(money({ limit: null })).sub).toMatch(/limit not known/)
    expect(spentTile(money({ spent: 0 }))).toEqual({ value: '$0.00', sub: 'limit $8.00' })
  })
  it('"No rentals left" only when vast.ai was sure and named none', () => {
    const none = (m: MoneyView): boolean => /No rentals left/.test(leftLine(m, NOW).text)
    const gone = rental({ state: 'deleted', perDay: 0, deletedAt: NOW - 0.5 * HOUR })
    const left = [{ key: 'k', instance: 7, label: 'x', gpu: 'RTX 5090', status: 'running', billing: null, perDay: null }]
    expect(leftLine(money({ rentals: [gone], look: { at: NOW, sure: true, left: [], why: null } }), NOW)).toEqual({ tone: 'ok', text: 'No rentals left. vast.ai was asked at 15:11.', rentals: false })
    for (const look of [null, { at: NOW, sure: false, left: [], why: NO_ANSWER }, { at: NOW, sure: false, left: [], why: 'The list was cut off.' }, { at: NOW, sure: true, left, why: null }]) {
      const m = money({ rentals: [gone], look })
      expect(none(m)).toBe(false)
      expect(leftLine(m, NOW).tone).toBe('warn')
    }
    expect(leftLine(money({ rentals: [gone] }), NOW).text).toMatch(/not known yet/)
    expect(leftLine(money({ rentals: [gone], look: { at: NOW, sure: false, left: [], why: NO_ANSWER } }), NOW).text).toBe('The machine was deleted at 14:41, but vast.ai did not answer afterwards, so it is not certain that no rental is left.')
    const listed = leftLine(money({ rentals: [gone], look: { at: NOW, sure: true, left, why: null } }), NOW).text
    expect(listed).toMatch(/RTX 5090, number 7/)
    expect(listed).toMatch(/not known/)
    expect(listed).not.toMatch(/\$0/)
  })
  it('the time of a deletion only where it is known: a machine may have been stopped long before', () => {
    const look = { at: NOW, sure: false, left: [], why: NO_ANSWER }
    // stopped at 14:41, deleted nobody knows when
    const gone = rental({ state: 'deleted', perDay: 0 })
    expect(leftLine(money({ rentals: [gone], look }), NOW).text).toMatch(/^The machine was deleted, but/)
    expect(leftLine(money({ rentals: [gone] }), NOW).text).not.toMatch(/14:41/)
    expect(rentedRows(money({ rentals: [gone] }), NOW, String)[0]).toMatch(/^One RTX 4090, at most \d+, deleted$/)
    // two of them have two times
    expect(leftLine(money({ rentals: [gone, rental({ state: 'deleted', perDay: 0, deletedAt: NOW })], look }), NOW).text).toMatch(/^Its machines were deleted, but/)
    // one that is still there: nothing is said to be deleted
    expect(leftLine(money({ rentals: [rental(), gone], look }), NOW).text).toBe('RTX 4090, number 5, is stopped and costs $0.50 per day until you delete it.')
    expect(rentedRows(money(), NOW, String)[0]).toMatch(/, stopped by 14:41$/)
  })
  it('names what cannot be read', () => {
    expect(unreadText(money())).toBeNull()
    expect(unreadText(money({ unread: ['steps/7-train', 'ends'] }))).toMatch(/steps\/7-train, something in the folder ends/)
  })
  it('a price that is not known is said to be not known, never $0', () => {
    for (const text of [costPerDay(rental({ perDay: null })), leftMachines(money({ rentals: [rental({ perDay: null })] }))[0].detail, deleteWords(askedOf(money({ rentals: [rental({ perDay: null })], questions: [question()] }))[0]).desc]) {
      expect(text).toMatch(/not known/)
      expect(text).not.toMatch(/\$/)
    }
  })
  it('a time of another day has its day', () => {
    expect(whenText(NOW, NOW)).toBe('15:11')
    expect(whenText(NOW - 24 * HOUR, NOW)).toBe('15:11 on 24 Dec')
  })
})

describe('the questions about a machine', () => {
  it('are answered with their own values, as the runner takes them', async () => {
    for (const name of ['noor_v1', 'ivo_v1', 'sana_v1']) {
      const v = await view(fake(), name)
      expect(v.money!.questions.length).toBe(2)
      for (const q of v.money!.questions) {
        const r = rentalRequest(q)
        expect(r).toEqual({ request: 'rental', how: q.ask, key: q.key, label: q.label, instance: q.instance })
        expect(readRequest(plain(r))).toEqual(r)
        expect(answerRequest(v.workflow, v.state, r, { live: false, openJob: () => false, items: () => null, settingsOk: () => true })).toHaveProperty('state')
      }
    }
  })
  it('one that was answered is locked until the runner took the answer', async () => {
    const flow = fake()
    const v = await view(flow, 'ivo_v1')
    const locked = { [v.id]: requestMark(v) }
    expect(answerLocked({}, v)).toBe(false)
    expect(answerLocked(locked, v)).toBe(true)
    expect(answerLocked(locked, await view(flow, 'noor_v1'))).toBe(false)
    // read again with no change: still locked
    expect(answerLocked(locked, await view(flow, 'ivo_v1'))).toBe(true)
    expect(await flow.send(v.id, rentalRequest(v.money!.questions[0]))).toBeNull()
    expect(answerLocked(locked, await view(flow, 'ivo_v1'))).toBe(false)
    // (the runner keeps the last 50 names only: the count alone would not change)
    const many = { ...v, state: { ...v.state, handled: Array.from({ length: 50 }, (_, i) => `r${i}`) } }
    const next = { ...v, state: { ...v.state, handled: Array.from({ length: 50 }, (_, i) => `r${i + 1}`) } }
    expect(answerLocked({ [v.id]: requestMark(many) }, next)).toBe(false)
  })
  it('what cannot be undone, and a machine only the user can start, ask in a box first', () => {
    for (const state of ['running', 'stopped', 'unclear'] as const) {
      expect(boxFor({ ask: 'delete-anyway' }, { state })).toBe('delete')
      expect(boxFor({ ask: 'dismiss' }, { state })).toBe('dismiss')
      expect(boxFor({ ask: 'end' }, { state })).toBe(state === 'stopped' ? 'save' : null)
    }
  })
  it('are sent once, however often they are pressed, and again only when they were refused', async () => {
    const v = await view(fake(), 'ivo_v1')
    const [end, del] = v.money!.questions
    const answers: ((no: string | null) => void)[] = []
    const send = vi.fn(() => new Promise<string | null>((r) => answers.push(r)))
    const fail = vi.fn()
    const a = answerer(send, fail, () => undefined)
    const first = a.answer(v, end)
    // in the same moment, and the other question of the same machine
    expect(await a.answer(v, end)).toBe(false)
    expect(await a.answer(v, del)).toBe(false)
    expect(send).toHaveBeenCalledTimes(1)
    answers[0](null)
    expect(await first).toBe(true)
    expect(await a.answer(v, end)).toBe(false)
    expect(send).toHaveBeenCalledTimes(1)
    // its runner broke off before it took the answer
    a.release(v.id, 'another')
    expect(answerLocked(a.locks(), v)).toBe(true)
    a.release(v.id, requestMark(v))
    const second = a.answer(v, end)
    answers[1]('No.')
    expect(await second).toBe(false)
    expect(fail).toHaveBeenCalledWith('No.')
    expect(answerLocked(a.locks(), v)).toBe(false)
    const broken = answerer(() => Promise.reject(new Error('x')), fail, () => undefined)
    expect(await broken.answer(v, end)).toBe(false)
    expect(broken.locks()).toEqual({})
  })
  it('name the files that are lost, their count when there are more, and say when nobody knows', () => {
    const of = (q: Partial<RentalQuestion>): ReturnType<typeof askedOf>[0] => askedOf(money({ questions: [question(q)] }))[0]
    expect(deleteWords(of({})).title).toBe('Delete the machine and lose 2 files?')
    expect(missingList(question())).toEqual({ names: ['a', 'b'], more: null })
    const hundred = Array.from({ length: 100 }, (_, i) => `f${i}`)
    expect(missingList(question({ missing: hundred, missingCount: 1240 })).more).toBe('and 1,140 files more')
    expect(deleteWords(of({ missing: hundred, missingCount: 1240 })).title).toMatch(/1,240 files/)
    expect(deleteWords(of({ missing: null, missingCount: null })).lead).toMatch(/^Nobody could say which files/)
    expect(deleteWords(of({})).desc).toBe('RTX 4090, number 5, $0.50 per day.')
  })
  it('saving the files says what a start costs, and that it may go past the limit', () => {
    const of = (r: Partial<RentalView>, m: Partial<MoneyView> = {}): ReturnType<typeof saveWords> => {
      const all = money({ rentals: [rental(r)], questions: [question({ ask: 'end' }), question()], ...m })
      return saveWords(askedOf(all)[0], all)
    }
    expect(of({}).costs).toMatch(/^At most \$0\.37 per start, plus the data/)
    expect(of({}).runs).toMatch(/^Up to 30 minutes/)
    expect(of({}).warn).toBe('This comes on top of the $6.44 and may go past your limit of $8.00.')
    expect(of({ pricePerHour: 0 }).costs).toMatch(/not known/)
    expect(of({ pricePerHour: 0 }).costs).not.toMatch(/\$/)
    expect(of({}, { known: false }).warn).toMatch(/not fully known/)
    // stopped long before its timer, or so near to it that the clocks may differ: a start goes on with its hours
    for (const endedAt of [NOW - 6 * HOUR, NOW - 1.5 * HOUR, NOW - 1.5 * HOUR + 9 * 60_000, null]) {
      const early = of({ endedAt })
      expect(early.runs).toMatch(/may run longer than 30 minutes/)
      expect(early.costs).toMatch(/for each half hour/)
    }
    expect(of({ endedAt: NOW - 1.5 * HOUR + 10 * 60_000 }).runs).toMatch(/^Up to 30 minutes/)
    // its own timer is not known to run, so nothing says that it stops by itself
    const none = of({ timerEndsAt: null })
    expect(none.runs).toMatch(/^It is not known whether its own timer runs/)
    expect(none.runs).not.toMatch(/stops by itself/)
    expect(none.costs).not.toMatch(/At most/)
  })
})

describe('the pretend runs', () => {
  it('are workflows the launcher reads, with the money the shared rules give', async () => {
    for (const machine of LIVE_PHASES) {
      const flow = fake({ machine })
      for (const r of (await flow.overview()).runs) {
        const v = await view(flow, r.name)
        expect(readWorkflow(plain(v.workflow)), r.name).not.toBeNull()
      }
    }
  })
  it('there is one for every state, and the page finds it', async () => {
    const flow = fake()
    const phase = async (name: string, f = flow): Promise<string> => rentedNow(await view(f, name)).phase
    expect(await phase('lena_v1')).toBe('none-found')
    expect(await phase('noor_v1')).toBe('unclear')
    expect(await phase('ivo_v1')).toBe('left')
    expect(await phase('sana_v1')).toBe('left')
    expect(await phase('tomas_v1')).toBe('none')
    for (const machine of LIVE_PHASES) expect(await phase('mira_v1', fake({ machine })), machine).toBe(machine)
  })
  it('while it runs: until when it looks, the machine, its price, its timer, and to keep this PC on until that is known', async () => {
    const line = async (machine: (typeof LIVE_PHASES)[number]): Promise<string> => {
      const v = await view(fake({ machine }), 'mira_v1')
      return machineLine(v, rentedNow(v), NOW)!.text
    }
    expect(await line('before')).toBe('Nothing is rented yet. A machine is rented when step 7 starts.')
    expect(await line('looking')).toMatch(/RTX 4090 or 5090 at \$0\.80 per hour at most, for up to 6 hours, then stops and asks you\. Keep this PC on/)
    expect(await line('looking')).not.toMatch(/until about|\d\d:\d\d/)
    expect(await line('asked')).toMatch(/not known yet whether it was rented\. Keep this PC on/)
    expect(await line('starting')).toMatch(/number 31415926, costs \$0\.74 per hour\. Keep this PC on/)
    for (const p of ['running', 'held'] as const) {
      expect(await line(p)).toMatch(/Its own timer stops it at 21:16 at the latest, even when this PC is off/)
      expect(await line(p)).not.toMatch(/Keep this PC on/)
    }
    expect(await line('held')).toMatch(/kept for the test/)
    expect(await line('ending')).toMatch(/still costs \$0\.74 per hour/)
  })
  it('say what was spent in the tiles, or what it could cost', async () => {
    const tile = async (name: string, o: FakeOptions = {}): Promise<unknown> => {
      const v = await view(fake(o), name)
      return rentedTiles(v, rentedNow(v))!.money
    }
    expect(await tile('mira_v1')).toMatchObject({ value: '$0.00', sub: 'limit $8.00' })
    expect(await tile('mira_v1', { machine: 'ending' })).toMatchObject({ label: 'Spent', value: '$1.93' })
    expect(await tile('noor_v1')).toEqual({ label: 'Could cost', value: '$7.29', sub: 'at most, if it is there' })
    expect(await tile('mira_v1', { machine: 'asked' })).toMatchObject({ label: 'Could cost', value: '$7.29' })
    expect(await tile('ivo_v1')).toMatchObject({ value: '$6.44' })
    expect(await tile('tomas_v2')).toMatchObject({ value: '$4.12' })
  })
  it('no machine: a band that says nothing was spent, unless something was', async () => {
    const v = await view(fake(), 'lena_v1')
    expect(rentedBand(v, rentedNow(v), NOW)).toEqual({ heading: 'No machine was found in 6 hours', text: 'Nothing was rented and nothing was spent. The steps before this one are done and stay as they are.' })
    const before = { ...v, money: { ...v.money!, spent: 2, rentals: [rental({ state: 'deleted', perDay: 0 })] } }
    expect(rentedBand(before, rentedNow(before), NOW)!.text).not.toMatch(/nothing was spent/)
  })
  it('the steps say vast.ai, and what became of the machine', async () => {
    const flow = fake()
    const of = async (name: string, id: string): Promise<string[]> => {
      const v = await view(flow, name)
      const i = v.workflow.steps.findIndex((s) => s.id === id)
      return [stepValue(v, v.workflow.steps[i], i), stepMeta(v, v.workflow.steps[i]), stepBadgeIn(v, v.workflow.steps[i]).label]
    }
    expect(await of('mira_v1', 'train')).toEqual(['vast.ai', 'On vast.ai, at most $0.80 per hour', 'Waiting'])
    expect(await of('mira_v1', 'test')).toEqual(['vast.ai', '5 prompts at 3 strengths, on the same machine', 'Waiting'])
    expect(await of('lena_v1', 'train')).toEqual(['No machine', 'On vast.ai, at most $0.80 per hour', 'No machine'])
    expect(await of('noor_v1', 'train')).toEqual(['Not known', 'On vast.ai · asked for one RTX 4090 at 15:02', 'Not known'])
    expect(await of('ivo_v1', 'train')).toEqual(['Failed', 'On vast.ai · last seen at 2,100 of 3,000', 'Files missing'])
    expect((await of('ivo_v1', 'test'))[2]).toBe('Not started')
  })
  it('the result names each machine there was', async () => {
    const v = await view(fake(), 'tomas_v2')
    expect(howItWent(v, 4).find((r) => r.label === 'Rented')!.text).toMatch(/^One RTX 4090, 4 h 56 min, deleted at /)
    expect(rentedRows(money({ rentals: [rental({ instance: null, state: 'none' })] }), NOW, String)).toEqual([])
    expect(rentedRows(money({ rentals: [rental({ state: 'running', endedAt: null })] }), NOW, String)).toEqual(['One RTX 4090, not ended yet'])
  })
  it('an answer changes them as the runner would: forgotten, deleted, or left when it was not started', async () => {
    const after = async (name: string, ask: RentalQuestion['ask']): Promise<RunView> => {
      const flow = fake()
      const v = await view(flow, name)
      expect(await flow.send(v.id, rentalRequest(v.money!.questions.find((q) => q.ask === ask)!))).toBeNull()
      return view(flow, name)
    }
    expect((await after('noor_v1', 'dismiss')).money).toMatchObject({ questions: [], rentals: [{ state: 'none' }] })
    expect((await after('ivo_v1', 'delete-anyway')).money).toMatchObject({ questions: [], look: { sure: true, left: [] } })
    expect((await after('ivo_v1', 'end')).money!.questions.length).toBe(2)
  })
})

describe('more than one machine, and what is settled since', () => {
  const ending = async (keys: string[], how: 'delete' | 'stop' = 'delete', over: Partial<RentalView>[] = [{}, {}]): Promise<string> => {
    const v = await view(fake({ machine: 'ending' }), 'mira_v1')
    const two = [rental({ key: 'one', instance: 111, state: 'running', endedAt: null, timerEndsAt: NOW + HOUR, ...over[0] }), rental({ key: 'two', instance: 222, state: 'running', endedAt: null, timerEndsAt: NOW + HOUR, ...over[1] })]
    const at = { ...v, state: { ...v.state, end: { ...v.state.end!, keys, how } }, money: { ...v.money!, rentals: two } }
    return machineLine(at, rentedNow(at), NOW)!.text
  }
  it('names the very machines that are being ended, and the others as what they are', async () => {
    const first = await ending(['one'])
    expect(first).toMatch(/^RTX 4090, number 111, still costs \$0\.74 per hour\./)
    expect(first).toMatch(/RTX 4090, number 222, is not ended/)
    expect(await ending(['one'], 'stop')).toMatch(/^RTX 4090, number 111, is being stopped/)
    const both = await ending(['one', 'two'])
    expect(both).toMatch(/^2 machines are being ended: RTX 4090, number 111 and RTX 4090, number 222\. Those that still run cost \$1\.48 per hour together\./)
    expect(both).toMatch(/You can close this window/)
    expect(await ending(['one', 'two'], 'delete', [{}, { timerEndsAt: null }])).toMatch(/Keep this PC on/)
    // one of them may not be there at all: it is not one that still runs
    const maybe = await ending(['one', 'two'], 'delete', [{}, { state: 'unclear', instance: null, timerEndsAt: null }])
    expect(maybe).toMatch(/Those that still run cost \$0\.74 per hour together\. It is not known whether the one with the label rulz-trainer-00000001 was rented\. If it is there, it costs \$0\.74 per hour\. Keep this PC on/)
    const asked = { state: 'asked' as const, instance: null, timerEndsAt: null }
    expect(await ending(['one', 'two'], 'delete', [asked, asked])).not.toMatch(/still run/)
    // the state was lost, so nobody knows which
    const none = await ending([])
    expect(none).toBe('Its rented machines are being ended. You can close this window.')
  })
  it('while it looks for a machine: a stopped one of an earlier try still costs money', async () => {
    const v = await view(fake({ machine: 'looking', odd: true }), 'mira_v1')
    const { text } = machineLine(v, rentedNow(v), NOW)!
    expect(rentedNow(v).phase).toBe('looking')
    expect(text).toMatch(/^No new machine is rented yet\./)
    expect(text).toMatch(/number 27182818, is stopped and costs \$0\.50 per day/)
  })
  it('a step says what is true once its machine is settled, not what its old error says', async () => {
    const flow = fake()
    const old = 'The rented RTX 4090 (instance 31415926) could not be ended, and costs $0.50 per day.'
    const after = async (name: string, ask: RentalQuestion['ask'], error?: StepStateV['error']): Promise<{ v: RunView; train: string[]; text: string }> => {
      const was = await view(flow, name)
      expect(await flow.send(was.id, rentalRequest(was.money!.questions.find((q) => q.ask === ask)!))).toBeNull()
      const v = await view(flow, name)
      if (error) v.state.steps.train.error = error
      const i = v.workflow.steps.findIndex((s) => s.id === 'train')
      const s = v.workflow.steps[i]
      return { v, train: [stepValue(v, s, i), stepMeta(v, s), stepBadgeIn(v, s).label], text: settledSince(v, s)?.text ?? '' }
    }
    const ivo = await view(flow, 'ivo_v1')
    expect(settledSince(ivo, step(ivo.workflow, 'train'))).toBeNull()
    const gone = await after('ivo_v1', 'delete-anyway', { code: 'rental-left', message: old })
    expect(gone.train).toEqual(['Failed', 'On vast.ai · its machine was deleted', 'Failed'])
    expect(gone.text).toBe('Its machine was deleted.')
    const none = await after('noor_v1', 'dismiss')
    expect(none.train).toEqual(['No machine', 'On vast.ai · no machine was rented', 'No machine'])
    // the test of a training has the machine of that training
    const test = { ...gone.v, state: { ...gone.v.state, steps: { ...gone.v.state.steps, test: { ...gone.v.state.steps.train } } } }
    expect(settledSince(test, step(test.workflow, 'test'))?.text).toBe('Its machine was deleted.')
    // vast.ai still lists it, so it is not settled
    const m = gone.v.money!
    const listed = { ...gone.v, money: { ...m, look: { at: NOW, sure: true, left: [{ key: m.rentals[0].key, instance: 1, label: 'x', gpu: 'RTX 4090', status: 'exited', billing: false, perDay: 0.5 }], why: null } } }
    expect(settledSince(listed, step(listed.workflow, 'train'))).toBeNull()
    // an older one is still there: the band does not repeat the old error about the newer one
    const older = { ...gone.v, money: { ...m, rentals: [rental({ key: 'old', step: 'other', instance: 7 }), ...m.rentals] } }
    expect(rentedBand(older, rentedNow(older), NOW)!.text).toBe('It is not deleted.')
  })
  it('files say stopped, vast.ai says that it costs its full price: that is what counts', async () => {
    const flow = fake({ odd: true })
    const v = await view(flow, 'wake_v1')
    const r = rentedNow(v)
    const line = machineLine(v, r, NOW)!.text
    expect(line).toMatch(/^vast\.ai lists it as running, for \$17\.76 per day\. It costs money until it is ended\./)
    expect(line).not.toMatch(/stopped|0\.50/)
    expect(r.machine!.state).toBe('running')
    // it runs, so its files can be fetched without a start, and what was counted is too low
    expect(boxFor({ ask: 'end' }, askedOf(v.money)[0].machine)).toBeNull()
    expect(deleteWords(askedOf(v.money)[0]).desc).toMatch(/\$17\.76 per day/)
    expect(spentTile(v.money!).value).toMatch(/^At least/)
    expect(leftMachines(v.money).map((x) => [x.detail, x.perDay])).toEqual([['vast.ai lists it as running, for $17.76 per day.', 17.76]])
    // the result page
    expect(leftLine(v.money!, NOW).text).toBe('RTX 4090, number 31415926: vast.ai lists it as running, for $17.76 per day. It is not known to be ended.')
    expect(rentedRows(v.money, NOW, String)).toEqual(['One RTX 4090, not known to be ended: vast.ai lists it as running, for $17.76 per day'])
    // its status does not tell: the price is not known, never the one of the disk
    const look = v.money!.look!
    const odd = { ...v.money!, look: { ...look, left: [{ ...look.left[0], status: 'loading', billing: null, perDay: null }] } }
    expect(leftLine(odd, NOW).text).toMatch(/lists it as loading, and what it costs per day is not known/)
    // listed as stopped, or a look from before it was stopped: as the files say
    expect(leftLine({ ...odd, look: { ...look, left: [{ ...look.left[0], status: 'exited', billing: false, perDay: 0.5 }] } }, NOW).text).toMatch(/is stopped and costs \$0\.50 per day/)
    expect(leftLine({ ...odd, look: { ...look, at: v.money!.rentals[0].endedAt! - 1 } }, NOW).text).toMatch(/is stopped and costs \$0\.50 per day/)
    // a second machine under the same label is one of its own
    expect(leftMachines({ ...v.money!, look: { ...look, left: [look.left[0], { ...look.left[0], instance: 8 }] } }).map((x) => x.title)).toEqual(['RTX 4090, number 31415926', 'RTX 4090, number 8'])
  })
  it('the list and the rail say that all steps are done, whatever became of the machine', async () => {
    const { runs } = await fake({ odd: true }).overview()
    const late = runs.find((r) => r.name === 'late_v1')!
    expect(runProgressText(late)).toEqual({ head: 'All steps done', sub: 'A rented machine is left' })
    expect(runProgressText(runs.find((r) => r.name === 'two_v1')!).head).toBe('Step 7 of 8, Train')
  })
  it('closed anyway with a machine that vast.ai still lists: a quiet word, and no more questions', async () => {
    const flow = fake({ odd: true })
    const row = (await flow.overview()).runs.find((r) => r.name === 'shut_v1')!
    expect(row).toMatchObject({ shown: 'closed', machine: 'closed-left' })
    expect(rowBadge(row)).toMatchObject({ label: 'Closed', tone: 'neutral' })
    expect(runProgressText(row).sub).toBe('vast.ai still listed a machine')
    expect([needsUser(row), groupOf(row.shown, row.machine), runCardRow([row], null)]).toEqual([false, 'finished', undefined])
    const v = await view(flow, 'shut_v1')
    expect(leftLine(v.money!, NOW)).toMatchObject({ tone: 'warn', rentals: true, text: expect.stringMatching(/^vast\.ai still lists RTX 4090, number 31415926 \(\$17\.76 per day\)/) as string })
    // closed the plain way: nobody was told of it, so it asks for a look
    const plain = { ...v, money: { ...v.money!, error: null } }
    const told: RunRow = { ...row, machine: rowMachine(rentedNow(plain, NOW)) }
    expect(told.machine).toBe('left')
    // (for a day: nobody looks at vast.ai for it any more, so it would be said for ever)
    expect(rowMachine(rentedNow(plain, plain.money.look!.at + 25 * 3_600_000))).toBe('closed-left')
    expect([needsUser(told), rowBadge(told).label]).toEqual([true, 'A machine is left'])
  })
})

describe('the list and the rail', () => {
  it('a run with a machine left or an open answer waits for the user, and is counted', async () => {
    const { runs } = await fake().overview()
    const row = (name: string): (typeof runs)[0] => runs.find((r) => r.name === name)!
    expect(['ivo_v1', 'sana_v1', 'noor_v1', 'pia_v1', 'lena_v1', 'mira_v1', 'tomas_v1'].map((n) => row(n).machine)).toEqual(['left', 'left', 'unclear', 'unread', 'none-found', undefined, undefined])
    expect(['ivo_v1', 'noor_v1', 'lena_v1', 'pia_v1'].map((n) => rowBadge(row(n)).label)).toEqual(['A machine is left', 'Look at vast.ai', 'No machine found', 'Failed'])
    expect(rowBadge({ ...row('tomas_v1'), machine: 'unread' }).label).toBe('Machine not known')
    for (const n of ['ivo_v1', 'noor_v1', 'pia_v1']) expect(needsUser(row(n)), n).toBe(true)
    const done = { ...row('tomas_v1'), machine: 'left' as const }
    expect(groupOf(done.shown, done.machine)).toBe('waiting')
    expect(rowBadge(done).tone).toBe('warn')
    // the rail: the one that works, else a machine that costs money, before a look that only waits
    expect(runCardRow(runs, row('mira_v1').id)!.name).toBe('mira_v1')
    expect(runCardRow([row('juno_v1'), row('lena_v1'), row('ivo_v1')], null)!.name).toBe('ivo_v1')
    expect(runCardRow([row('tomas_v1'), row('juno_v1')], null)!.name).toBe('juno_v1')
    expect(runCardRow([row('tomas_v1')], null)).toBeUndefined()
  })
  it('one that is ending its machine says so and needs nobody', async () => {
    const flow = fake({ machine: 'ending' })
    const row = (await flow.overview()).runs.find((r) => r.name === 'mira_v1')!
    expect(row.machine).toBe('ending')
    expect(rowBadge(row)).toMatchObject({ label: 'Ending a machine' })
    expect(needsUser(row)).toBe(false)
    expect(rowMachine(rentedNow(await view(flow, 'mira_v1')))).toBe('ending')
  })
  it('one that works or waits keeps its own word', () => {
    expect(runBadge('working', false, false, 'left').label).toBe('Running')
    expect(runBadge('interrupted', false, false, 'left').label).toBe('Interrupted')
  })
})

describe('Close anyway', () => {
  it('names a machine that a close left, and its price per day, with no program running', async () => {
    const v = await view(fake(), 'sana_v1')
    expect(offersOf(v.workflow, v.state, v.alive, v.lost).closeAnyway).toBe(true)
    expect(leftMachines(v.money)).toEqual([{ key: v.money!.rentals[0].key, title: 'RTX 4090, number 31415926', detail: 'Costs $17.76 per day.', perDay: 17.76 }])
  })
  it('names one that only vast.ai still lists, and none that is gone', () => {
    const left = [{ key: 'other', instance: 9, label: 'x', gpu: 'RTX 5090', status: 'running', billing: true, perDay: 12 }]
    const m = money({ rentals: [rental({ state: 'deleted', perDay: 0 })], look: { at: NOW, sure: true, left, why: null } })
    expect(leftMachines(m).map((x) => [x.title, x.detail])).toEqual([['RTX 5090, number 9', 'vast.ai still lists it. Costs $12.00 per day.']])
  })
})

// The screens themselves, drawn once as text: what is there at the first moment, before anything is typed or pressed.
describe('the screens', () => {
  const at = '../src/renderer/src/flow'
  type Any = ComponentType<Record<string, unknown>>
  let ui: Record<string, Any>
  beforeAll(async () => {
    vi.stubGlobal('document', { visibilityState: 'visible' })
    const files = ['data.tsx', 'screens/Approve.tsx', 'screens/Machines.tsx', 'screens/Panels.tsx', 'screens/RunPage.tsx', 'screens/Result.tsx']
    ui = Object.assign({}, ...(await Promise.all(files.map((f) => import(/* @vite-ignore */ `${at}/${f}`))))) as Record<string, Any>
  })
  const draw = (part: string, props: Record<string, unknown>): string =>
    renderToStaticMarkup(createElement(ui.FlowProvider, { flow: fake() } as Record<string, unknown>, createElement(ui[part], props) as ReactNode)).replaceAll('&#x27;', "'")

  it('Approve: every number, an empty limit, and no way to approve yet', () => {
    const html = draw('Approve', { answers: answers(), facts: facts(), onClose: () => undefined })
    const input = /<input[^>]*id="limit"[^>]*>/.exec(html)![0]
    expect(input).toMatch(/value=""/)
    expect(input).not.toMatch(/placeholder/)
    expect(/<button[^>]*rz-btn--primary[^>]*>/.exec(html)![0]).toMatch(/disabled/)
    expect(html).toMatch(/Type your spending limit\./)
    for (const text of ['$7.80', '$0.80 per hour', '8 hours of work', 'RTX 4090 or 5090', 'At most $1.00', '100 GB disk', 'keep it on until']) expect(html).toContain(text)
  })
  it('Approve on this PC asks for no limit', () => {
    const html = draw('Approve', { answers: answers({}, { trainOn: 'this-pc' }), facts: facts(), onClose: () => undefined })
    expect(html).not.toMatch(/id="limit"|vast\.ai/)
    expect(/<button[^>]*rz-btn--primary[^>]*>/.exec(html)![0]).not.toMatch(/disabled/)
  })
  it('the panels of a machine: one primary button, and vast.ai opens as any outside link', async () => {
    const primary = (html: string): number => html.split('rz-btn--primary').length - 1
    const unclear = draw('Machines', { view: await view(fake(), 'noor_v1'), resume: true, primary: true })
    expect(primary(unclear)).toBe(1)
    expect(unclear).toMatch(/<a [^>]*href="https:\/\/cloud\.vast\.ai\/instances\/" target="_blank" rel="noreferrer"/)
    expect(unclear).toMatch(/Look once more/)
    const missing = draw('Machines', { view: await view(fake(), 'ivo_v1'), resume: true, primary: true })
    expect(primary(missing)).toBe(1)
    expect(missing).toContain('output/ivo_v1/train.log')
    for (const v of [await view(fake({ machine: 'running' }), 'mira_v1'), await view(fake(), 'tomas_v2'), await view(fake(), 'lena_v1')]) expect(draw('Machines', { view: v, resume: true, primary: true })).not.toMatch(/<button|<a |rz-panelcard/)
  })
  const page = (v: RunView): string => draw('Run', { view: v, onDraft: () => undefined })
  const primaries = (html: string): string[] => [...html.matchAll(/<button[^>]*rz-btn--primary[^>]*>(.*?)<\/button>/g)].map((m) => m[1].replace(/<[^>]*>/g, ''))
  it('two machines: the line gives what they cost together, and each panel its own cost, the newest first', async () => {
    const v = await view(fake({ odd: true }), 'two_v1')
    const r = rentedNow(v)
    expect(machineLine(v, r, NOW)!.text).toBe('2 machines are left. Together they cost $1.20 per day until they are deleted.')
    expect(rentedBand(v, r, NOW)!.heading).toBe('The training is not all here')
    expect(askedOf(v.money).map((a) => a.machine.key)).toEqual([r.machine!.key, v.money!.rentals[0].key])
    const html = page(v)
    expect(html).toMatch(/number 31415926.*A stopped machine costs \$0\.50 per day.*number 27182818.*A stopped machine costs \$0\.70 per day/s)
    expect(primaries(html)).toEqual(['Save the files'])
    // one of them has no known price: no sum
    const some = { ...v, money: { ...v.money!, rentals: v.money!.rentals.map((x, i) => (i ? x : { ...x, perDay: null })) } }
    expect(machineLine(some, rentedNow(some), NOW)!.text).toMatch(/^2 machines are left\. What they cost together is not known/)
    // one machine: the line has its cost, so the panel has not
    const one = await view(fake(), 'ivo_v1')
    expect(lineHasCost(rentedNow(one))).toBe(true)
    expect(page(one).split('$0.50 per day').length - 1).toBe(1)
  })
  it('a machine nobody knows of beside a stopped one: both are named, first the one to look for, with what was spent in view', async () => {
    const v = await view(fake({ odd: true }), 'mix_v1')
    const r = rentedNow(v)
    expect([r.phase, r.machine!.state]).toEqual(['unclear', 'unclear'])
    expect(askedOf(v.money)[0].machine.key).toBe(r.machine!.key)
    expect(machineLine(v, r, NOW)!.text).toBe('Until this is settled, no other workflow can rent a machine. RTX 4090, number 27182818, is stopped and costs $0.50 per day until you delete it.')
    const spent = v.money!.spent
    expect(spent).toBeGreaterThan(0)
    expect(rentedTiles(v, r)!.money).toEqual({ label: 'Could cost', value: '$7.29', sub: `at most, if it is there · ${usd(spent)} spent · limit $20.00` })
    const vague = { ...v, money: { ...v.money!, known: false } }
    expect(rentedTiles(vague, r)!.money.sub).toContain(`at least ${usd(spent)} spent`)
    expect(rentedTiles({ ...v, money: { ...v.money!, known: false, spent: 0 } }, r)!.money.sub).toMatch(/not known/)
    const html = page(v)
    expect(html).toMatch(/If it is there, it costs \$17\.76 per day until it is ended\./)
    expect(html).toMatch(/A stopped machine costs \$0\.50 per day/)
    expect(primaries(html)).toEqual(['Look once more'])
  })
  it('cut off while it asked for a machine: no answer is wanted that cannot be given, and vast.ai is one press away', async () => {
    const v = await view(fake({ odd: true }), 'cut_v1')
    expect([v.shown, v.money!.questions.length, rentedNow(v).phase]).toEqual(['interrupted', 0, 'unclear'])
    const html = page(v)
    expect(html).not.toMatch(/say here what you saw|did not answer/)
    expect(html).toMatch(/Resume or Stop looks there again/)
    expect(html).toMatch(/href="https:\/\/cloud\.vast\.ai\/instances\/"/)
    expect(offersOf(v.workflow, v.state, v.alive)).toMatchObject({ resume: true, stop: true })
    // Stop: the runner looks for it, and nobody knows that it is there
    const stop: RunView = { ...v, alive: true, shown: 'working', state: { ...v.state, after: 'stopped', end: { n: 1, keys: [v.money!.rentals[0].key], how: 'delete', command: null } } }
    const r = rentedNow(stop)
    expect(machineLine(stop, r, NOW)!.text).toMatch(/^vast\.ai is asked whether the machine it was asked for is there\..*If it is there, it costs \$0\.74 per hour/)
    expect(machineLine(stop, r, NOW)!.text).not.toMatch(/still costs/)
    expect(rentedBand(stop, r, NOW)!.heading).toBe('Looking for the machine on vast.ai')
    expect(rentedTiles(stop, r)!.money).toMatchObject({ label: 'Could cost', value: '$7.29' })
  })
  it('every step is done and the machine is left: the result is one press away, and nothing says that a step failed', async () => {
    const v = await view(fake({ odd: true }), 'late_v1')
    expect(v.shown).toBe('failed')
    const html = page(v)
    expect(html).toMatch(/See the result/)
    expect(html).not.toMatch(/Not started|Why it stopped|did not finish/)
    expect(html).toMatch(/All steps are done\. vast\.ai did not answer/)
    expect(html).toMatch(/Finish<\/div>.*Done/s)
    // the machine is what there is to decide about
    expect(primaries(html)).toEqual(['End it'])
    const cut = page({ ...v, shown: 'interrupted', state: { ...v.state, status: 'working' }, money: { ...v.money!, questions: [] } })
    expect(cut).toMatch(/All steps are done/)
    expect(cut).not.toMatch(/carry on at step/)
    expect(primaries(cut)).toEqual(['See the result'])
  })
  it('every step is done and it was cut off: a machine is spoken of only when one is or may be left, and the ring is full', async () => {
    const late = await view(fake({ odd: true }), 'late_v1')
    const cut = { ...late, shown: 'interrupted', state: { ...late.state, status: 'working' } } as RunView
    const m = { ...late.money!, error: null, questions: [], look: null }
    expect(page({ ...cut, money: m })).toMatch(/Its machine may still be there\. Resume or Stop looks again\./)
    for (const money of [undefined, { ...m, rentals: m.rentals.map((r) => ({ ...r, state: 'deleted' as const, perDay: 0 })) }]) {
      const html = page({ ...cut, money })
      expect(html).toMatch(/All steps are done<\/h2><p>Resume finishes the workflow\.<\/p>/)
      expect(html).not.toMatch(/Its machine|its machine/)
    }
    for (const v of [late, { ...cut, money: undefined }]) expect(page(v)).toMatch(/100%/)
    expect(page(late)).not.toMatch(/89%/)
  })
  it('the result: the pictures are being read, cannot be read, or there is no test at all', async () => {
    const late = await view(fake({ odd: true }), 'late_v1')
    const result = (v: RunView, load: object): string => draw('ResultOf', { view: v, load, onDraft: () => undefined })
    const loading = result(late, { state: 'loading' })
    expect(loading).toMatch(/Reading the test pictures/)
    expect(loading).not.toMatch(/has not finished/)
    const broken = result(late, { state: 'error', message: 'The result cannot be read.' })
    expect(broken).toMatch(/The test pictures cannot be shown\. The result cannot be read\./)
    expect(broken).toMatch(/How it went/)
    expect(broken).not.toMatch(/has not finished|pictures are ready/)
    // on its way still
    const mira = await view(fake({ machine: 'running' }), 'mira_v1')
    for (const state of ['loading', 'error']) expect(result(mira, { state, message: 'x' })).toMatch(/has not finished/)
    const none = { ...late, workflow: { ...late.workflow, steps: late.workflow.steps.filter((s) => s.id !== 'test') } }
    for (const state of ['loading', 'error']) {
      const html = result(none, { state, message: 'There is nothing to show for that step yet.' })
      expect(html).toMatch(/This workflow has no test/)
      expect(html).not.toMatch(/has not finished|cannot be shown|Reading/)
    }
  })
  it('has one primary button in every state', async () => {
    for (const machine of LIVE_PHASES) {
      const flow = fake({ machine, odd: true })
      for (const r of (await flow.overview()).runs) expect(primaries(page(await view(flow, r.name))).length, `${r.name}, ${machine}`).toBeLessThanOrEqual(1)
    }
    // a look that waits, with a machine of an earlier try left
    const juno = await view(fake(), 'juno_v1')
    const two = await view(fake({ odd: true }), 'two_v1')
    expect(primaries(page({ ...juno, money: two.money }))).toHaveLength(1)
  }, 30_000)
  it('Help says what can be rented, not that it comes later', () => {
    const html = draw('Help', { onClose: () => undefined })
    expect(html).toMatch(/can run on a machine rented on vast\.ai/)
    expect(html).not.toMatch(/later version/)
  })
  it('a test that used the machine of its training is not offered again', async () => {
    const v = await view(fake(), 'tomas_v2')
    expect(answerRequest(v.workflow, v.state, { request: 'rerun', step: 'test', settings: null }, { live: false, openJob: () => false, items: () => null, settingsOk: () => true })).toHaveProperty('no')
    // (the window has no such button at all)
    const dir = join(import.meta.dirname, at)
    const files = readdirSync(dir, { recursive: true, encoding: 'utf8' }).filter((f) => /\.tsx?$/.test(f))
    expect(files.length).toBeGreaterThan(20)
    for (const f of files) expect(readFileSync(join(dir, f), 'utf8'), f).not.toMatch(/['"]rerun['"]/)
  })
})

it('usd and usdUp agree on whole cents', () => {
  for (let c = 0; c < 2000; c++) expect(usdUp(c / 100)).toBe(usd(c / 100))
  expect(trainAsk(buildWorkflow(answers({}, { trainOn: 'this-pc' })))).toBeNull()
})
