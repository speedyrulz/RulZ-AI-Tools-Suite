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
  answerer, answerLocked, askedOf, boxFor, costPerDay, deleteWords, foundNone, leftLine, leftMachines, lineHasCost, machineLine, missingList, rentalRequest, rentedNow, rentedRows, requestMark, rowMachine, saveWords, settledSince, setupCostText, spentTile,
  trainerMachine, unreadText, whenText
} from '../src/renderer/src/flow/rent'
import {
  answersFromWorkflow, buildWorkflow, defaultAnswers, fieldProblems, fillDefaults, firstStop, gpusText, GPU_CHOICES, listFrom, LISTS, LIST_IDS, LIST_READS, listsLoading, mostItCosts, noCaptionVast, noVast, problemsOf,
  readLimit, rentingSteps, savedAt, setupSteps, usdUp, type Answers, type Lists, type RentAnswers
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

describe('captions on a machine of their own', () => {
  const MODEL = { name: 'A 9B model', value: '9b-q8' }
  const twice = (captionRent: Partial<RentAnswers> = {}, over: Partial<Answers> = {}): Answers =>
    answers({}, { captionOn: 'vast', captionModel: MODEL, captionRent: { ...defaultAnswers().captionRent, ...captionRent }, ...over })
  const CAP = { installed: true, version: '3.0.0', kinds: ['caption', 'rental-end'] }
  const both = facts({ apps: { ...APPS, 'training-captioner': CAP } })
  const ready = (data: unknown[]): { state: 'ready'; data: never[] } => ({ state: 'ready', data: data as never[] })
  const lists = (over: Partial<Lists> = {}): Lists => ({ caption: ready([saved('a')]), model: ready([MODEL]), train: ready([saved('b')]), test: ready([saved('c')]), ...over })
  const of = (id: string, a: Answers, f: Facts, l = lists()): string[] => problemsOf(a, f, l).filter((p) => p.step === id && p.level === 'stop').map((p) => p.text)

  it('are a step the launcher takes: its own numbers, the model with them, and the machine deleted by the step itself', () => {
    const w = buildWorkflow(twice())
    expect(step(w, 'caption').where).toEqual({
      place: 'vast', rental: { gpus: ['RTX 4090', 'RTX 5090'], pricePerHour: 0.8, hours: 2, diskGb: 60, mostTraffic: 1, lookHours: 6, mostCost: 0, then: 'delete', model: MODEL }
    })
    expect(step(w, 'caption').settings).toEqual({ prompt: saved('a'), trigger: 'mira_v1' })
    expect(step(w, 'train').where).toEqual(step(buildWorkflow(answers()), 'train').where)
    expect(readWorkflow(plain(w))).toEqual(plain(w))
    expect(rentingSteps(w).map((x) => [x.step.id, x.n])).toEqual([['caption', 4], ['train', 7]])
    // without the training, too
    const alone = buildWorkflow(twice({}, { trainOn: 'this-pc' }))
    expect(rentingSteps(alone).map((x) => x.step.id)).toEqual(['caption'])
    expect(readWorkflow(plain(alone))).not.toBeNull()
    expect(approveRent(alone, 3)).toMatchObject({ limit: 3, rentals: { caption: { model: MODEL } } })
    // with no model it cannot be approved
    expect(approveRent(buildWorkflow(twice({}, { captionModel: null })), 100)).toEqual(expect.any(String))
  })
  it('the limit covers both machines at their most expensive, to the cent', () => {
    const w = buildWorkflow(twice())
    expect(usdUp(mostItCosts(w)!)).toBe('$10.80')
    expect(readLimit(w, '10.80')).toEqual({ limit: 10.8, reason: null })
    expect(readLimit(w, '10.79')).toEqual({ limit: null, reason: 'That is less than the $10.80 the rented machines can cost together. Type a higher limit, or go back and rent for less.' })
    for (const [price, hours, data] of [['0.33', '1.7', '0.07'], ['0.799', '0.3', '0.333'], ['1.01', '2', '0']]) {
      const v = buildWorkflow(twice({ price, hours, data }))
      const enough = Math.round(Number(usdUp(mostItCosts(v)!).slice(1)) * 100)
      for (const [cents, ok] of [[enough - 1, false], [enough, true]] as const) {
        expect(typeof approveRent(v, cents / 100) !== 'string', `${price} ${cents}`).toBe(ok)
        expect(readLimit(v, (cents / 100).toFixed(2)).reason === null, `${price} ${cents}`).toBe(ok)
      }
    }
    expect(setupCostText(rentingSteps(w))).toBe(
      'Captioning: 2 hours and 30 minutes to fetch the files at $0.80, plus $1.00 for data. Training and test: 8 hours and 30 minutes to fetch the files at $0.80, plus $1.00 for data. How long the other steps take is not known yet.')
    expect(setupCostText(rentingSteps(buildWorkflow(answers())))).toBe('8 hours and 30 minutes to fetch the files at $0.80, plus $1.00 for data. How long the other steps take is not known yet.')
  })
  it('each box is named by its own id, and only where it counts', () => {
    for (const [rent, id] of [[{ price: '0' }, 'captionRentPrice'], [{ hours: 'x' }, 'captionRentHours'], [{ disk: '1.5' }, 'captionRentDisk'], [{ data: '-1' }, 'captionRentData'], [{ look: '169' }, 'captionRentLook']] as const) {
      expect(Object.keys(fieldProblems(twice(rent)))).toEqual([id])
      expect(Object.keys(fieldProblems(twice(rent, { captionOn: 'this-pc' })))).toEqual([])
    }
    // the same number wrong in both: each says whose it is, and with one box nobody has to
    const wrong = twice({ price: '0' }, { rent: { ...RENT, price: '0' } })
    expect(of('caption', wrong, both)).toEqual(['Captioning: Highest price is a number above 0, up to 100.'])
    expect(of('train', wrong, both)).toEqual(['Training: Highest price is a number above 0, up to 100.'])
    expect(of('train', { ...wrong, captionOn: 'this-pc' }, both)).toEqual(['Highest price is a number above 0, up to 100.'])
    const at = (a: Answers): string[] => setupSteps(a, []).filter((s) => ['caption', 'train', 'test'].includes(s.id)).map((s) => s.ticket)
    expect(at(twice())).toEqual(['vast.ai', 'vast.ai', 'vast.ai'])
    expect(at(twice({}, { trainOn: 'this-pc' }))).toEqual(['vast.ai', 'This PC', 'This PC'])
  })
  it('an older Captioner cannot be chosen for it, with the sentence the Trainer has too', () => {
    const TOO_OLD = 'This Rulz Training Captioner cannot rent a machine for a workflow yet. Update it first.'
    const old = facts({ apps: { ...APPS, 'training-captioner': { ...CAP, kinds: ['caption'] } } })
    expect(noVast(both, 'training-captioner')).toBeNull()
    expect(noVast(old, 'training-captioner')).toBe(TOO_OLD)
    expect(noVast(facts(), 'training-captioner')).toMatch(/^Install Rulz Training Captioner first/)
    // the Trainer has nothing to do with it, nor the other way round
    expect(noVast(old)).toBeNull()
    expect(noCaptionVast(old, lists())).toBe(TOO_OLD)
    expect(noCaptionVast(both, lists())).toBeNull()
    // no list of models at all, or an empty one
    expect(noCaptionVast(both, lists({ model: listFrom({ ok: { prompt: [] } }, 'model') }))).toBe(TOO_OLD)
    expect(noCaptionVast(both, lists({ model: listFrom({ ok: { prompt: [], model: [] } }, 'model') }))).toBe(TOO_OLD)
    expect(of('caption', twice(), old)).toEqual([`${TOO_OLD} Or choose This PC for captioning.`])
    expect(of('caption', twice({}, { captionOn: 'this-pc' }), old)).toEqual([])
    // no answer at all: said once, by the prompts
    const none = { state: 'error', message: 'It did not answer.' } as const
    expect(noCaptionVast(both, lists({ caption: none, model: none }))).toBeNull()
    expect(of('caption', twice(), both, lists({ caption: none, model: none }))).toEqual(['It did not answer.'])
    expect(noCaptionVast(both, listsLoading())).toBeNull()
  })
  it('nothing starts without a model; the first of the list is taken, and one of an earlier workflow stays', () => {
    expect(firstStop(problemsOf(twice(), both, lists()))).toMatchObject({ step: 'collect' })
    expect(of('caption', twice(), both)).toEqual([])
    expect(of('caption', twice({}, { captionModel: null }), both, listsLoading())).toEqual(['The list of models is still being read.'])
    expect(of('caption', twice({}, { captionModel: null }), both)).toEqual(['Choose a model from the list.'])
    const two = lists({ model: ready([MODEL, { name: 'Another', value: 'x' }]) })
    expect(fillDefaults(twice({}, { captionModel: null }), both, two).captionModel).toEqual(MODEL)
    const earlier = { name: 'An older one', value: 'old' }
    expect(fillDefaults(twice({}, { captionModel: earlier }), both, two).captionModel).toEqual(earlier)
    // it has to be in the list as it is now: neither a model that is gone, nor another one by its name, nor one while the list is read
    const gone = ['The model of that run is not in the list any more. Choose one from the list.']
    expect(of('caption', twice({}, { captionModel: earlier }), both, two)).toEqual(gone)
    const other = { ...MODEL, value: 'something else' }
    expect(fillDefaults(twice({}, { captionModel: other }), both, two).captionModel).toEqual(other)
    expect(of('caption', twice({}, { captionModel: other }), both, two)).toEqual(gone)
    expect([savedAt([MODEL], MODEL), savedAt([MODEL], other), savedAt([MODEL], null)]).toEqual([0, -1, -1])
    expect(of('caption', twice(), both, listsLoading())).toEqual(['The list of models is still being read.'])
    // the same model under a new name
    expect(fillDefaults(twice({}, { captionModel: { ...MODEL, name: 'Its old name' } }), both, two).captionModel).toEqual(MODEL)
  })
  it('the prompts and the models come with one question to the Captioner', () => {
    expect([...LIST_IDS].sort()).toEqual(Object.keys(LISTS).sort())
    for (const ids of LIST_READS) expect(new Set(ids.map((id) => `${LISTS[id].app} ${LISTS[id].kind}`)).size).toBe(1)
    expect(new Set(LIST_READS.map(([id]) => `${LISTS[id].app} ${LISTS[id].kind}`)).size).toBe(LIST_READS.length)
    const answer = { ok: { prompt: [saved('a')], model: [MODEL] } }
    expect(LIST_READS[0].map((id) => listFrom(answer, id))).toEqual([ready([saved('a')]), ready([MODEL])])
  })
  it('an earlier workflow gives both boxes and the model back; one from before this leaves them as they are', () => {
    const a = twice({ gpus: ['RTX 3090'], price: '0.45', hours: '1.5', disk: '80', data: '0', look: '2' })
    const back = answersFromWorkflow(buildWorkflow(a))
    expect(back.captionRent).toEqual({ gpus: ['RTX 3090'], price: '0.45', hours: '1.5', disk: '80', data: '0.00', look: '2' })
    expect([back.captionOn, back.captionModel, back.trainOn, back.rent]).toEqual(['vast', MODEL, 'vast', answersFromWorkflow(buildWorkflow(answers())).rent])
    expect(JSON.stringify(back)).not.toMatch(/limit/i)
    const old = answersFromWorkflow(buildWorkflow(answers()), a)
    expect([old.captionOn, old.captionRent, old.captionModel]).toEqual(['this-pc', a.captionRent, MODEL])
    expect(answersFromWorkflow(buildWorkflow(answers())).captionRent).toEqual(defaultAnswers().captionRent)
  })
})

describe('a run with two machines, one after the other', () => {
  const line = (v: RunView): string => machineLine(v, rentedNow(v), NOW)!.text
  it('while it writes the captions: the step, its number and its own numbers, not those of the training', async () => {
    const at = async (machine: (typeof LIVE_PHASES)[number]): Promise<RunView> => view(fake({ machine, captions: true }), 'mira_v1')
    for (const machine of LIVE_PHASES) {
      const v = await at(machine)
      expect(readWorkflow(plain(v.workflow)), machine).not.toBeNull()
      expect(rentedNow(v), machine).toMatchObject({ phase: machine, n: machine === 'held' ? 7 : 4 })
    }
    expect(line(await at('before'))).toBe('Nothing is rented yet. A machine is rented when step 4 starts, and another one when step 7 starts.')
    expect(line(await at('looking'))).toMatch(/^Nothing is rented yet\. It looks for one RTX 4090 or 5090 for captioning at \$0\.80/)
    expect(line(await at('asked'))).toMatch(/^vast\.ai was asked for one RTX 4090 for captioning at/)
    expect(line(await at('running'))).toMatch(/^RTX 4090, number 31415926, is rented for captioning and costs \$0\.74 per hour\./)
    expect(line(await at('ending'))).toMatch(/still costs \$0\.74 per hour/)
    // the captions are no training: the tile of the training stays away
    expect(rentedTiles(await at('running'), rentedNow(await at('running')))!.first).toBeNull()
    const v = await at('before')
    const caption = step(v.workflow, 'caption')
    expect([stepValue(v, caption, 3), stepMeta(v, caption)]).toEqual(['vast.ai', 'On vast.ai, at most $0.80 per hour'])
  })
  it('between the two: the first is gone, and the next one is rented later', async () => {
    const v = await view(fake({ odd: true }), 'nele_v1')
    expect(v.shown).toBe('waiting-for-you')
    expect(rentedNow(v)).toMatchObject({ phase: 'before', n: 7, what: 'the training' })
    expect(line(v)).toBe('Another machine is rented when step 7 starts.')
    expect(rowMachine(rentedNow(v))).toBeUndefined()
    // working again: nothing is said to be left, and nothing claims that nothing was ever rented
    const on: RunView = { ...v, alive: true, shown: 'working', state: { ...v.state, status: 'working', step: 'check' } }
    expect(line(on)).toBe('No machine is rented now. Another machine is rented when step 7 starts.')
    const looks: RunView = { ...on, state: { ...on.state, step: 'train', steps: { ...on.state.steps, 'look-captions': { ...on.state.steps['look-captions'], state: 'done' }, check: { ...on.state.steps.check, state: 'done' }, train: { ...on.state.steps.train, state: 'running', attempt: 1 } } } }
    expect(rentedNow(looks)).toMatchObject({ phase: 'looking', n: 7 })
    expect(line(looks)).toMatch(/^No new machine is rented yet\. It looks for one RTX 4090 or 5090 for the training at/)
  })
  it('a machine with captions that are only on it: its own words, and the list of runs asks for a look', async () => {
    const flow = fake({ odd: true })
    const v = await view(flow, 'runa_v1')
    expect(rentedNow(v)).toMatchObject({ phase: 'left', n: 4 })
    expect(rentedBand(v, rentedNow(v), NOW)!.heading).toBe('The captions are not all here')
    expect(stepMeta(v, step(v.workflow, 'caption'))).toBe('On vast.ai · last seen at 180 of 240')
    expect((await flow.overview()).runs.find((r) => r.name === 'runa_v1')!.machine).toBe('left')
  })
  it('its captions are done and its machine is gone: nothing says that it looks for one', async () => {
    const v = await view(fake({ machine: 'looking', captions: true }), 'mira_v1')
    const at = (done: number): RunView => ({ ...v, state: { ...v.state, steps: { ...v.state.steps, caption: { ...v.state.steps.caption, progress: { done, total: 240 } as StepStateV['progress'] } } } })
    expect([rentedNow(at(239)).phase, rentedNow(at(240)).phase]).toEqual(['looking', 'none'])
  })
  it('a stopped caption machine that is left does not hide what a later step needs', async () => {
    const v = await view(fake({ odd: true }), 'runa_v1')
    const with_ = (shown: RunView['shown'], over: Record<string, object>): RunView => ({
      ...v, shown, state: { ...v.state, status: shown as RunView['state']['status'], steps: Object.fromEntries(v.workflow.steps.map((s) => [s.id, { ...v.state.steps[s.id], state: 'done', error: null, ...over[s.id] }])) as RunView['state']['steps'] }
    })
    // the user is waited for: the page says so, and the line still says what the machine costs
    const looks = with_('waiting-for-you', { 'look-captions': { state: 'waiting-for-you' } })
    expect([rentedNow(looks).phase, rentedBand(looks, rentedNow(looks), NOW)]).toEqual(['left', null])
    expect(line(looks)).toMatch(/per day/)
    // no machine for the training: what can be done about that is offered
    const none = with_('failed', { train: { state: 'failed', attempt: 1, error: { code: 'no-offer', message: 'No machine fits.' } }, test: { state: 'waiting' } })
    expect(foundNone(none, rentedNow(none))).toEqual(rentalAsk(step(none.workflow, 'train')))
    expect(rentedBand(none, rentedNow(none), NOW)!.heading).toMatch(/^No machine was found/)
    expect(rowMachine(rentedNow(none))).toBe('left')
    // with its own machine left it is about that one
    expect(foundNone(v, rentedNow(v))).toBeNull()
  })
  it('the result names what each was rented for', async () => {
    const rows = howItWent(await view(fake({ odd: true }), 'vera_v1'), 4).filter((r) => r.label === 'Rented').map((r) => r.text)
    expect(rows).toEqual([expect.stringMatching(/^One RTX 4090 for captioning, 40 min, deleted at /), expect.stringMatching(/^One RTX 4090 for the training, 1 h 20 min, deleted at /)])
  })
  it('the app that has a machine: by its step, else by its label', () => {
    const w = buildWorkflow(answers({}, { captionOn: 'vast', captionModel: saved('m') }))
    const of = (step: string | null, label: string): boolean => trainerMachine(w, { step, label })
    expect([of('train', 'x'), of('caption', 'x'), of(null, 'rulz-trainer-00000001'), of(null, 'rulz-cap-00000001'), of(null, 'other')]).toEqual([true, false, true, false, false])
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
    const files = ['data.tsx', 'screens/SetUp.tsx', 'screens/Approve.tsx', 'screens/Machines.tsx', 'screens/Panels.tsx', 'screens/RunPage.tsx', 'screens/Result.tsx']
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
  it('Approve with two machines: each with its step and its numbers, what leaves this PC for it, and the sum', () => {
    const a = answers({}, { captionOn: 'vast', captionModel: { name: 'A 9B model', value: '9b-q8' } })
    const html = draw('Approve', { answers: a, facts: facts(), onClose: () => undefined })
    for (const text of [
      'Collect, prepare and check', 'Caption, on a machine of its own with an RTX 4090 or 5090', 'A 9B model, which the machine downloads', '2 hours of work', 'At most $3.00 for this machine',
      'Smaller copies of up to 300 pictures, under numbers instead of their file names, and the prompt with the trigger word.',
      'Train and test, on one machine with an RTX 4090 or 5090', '8 hours of work', 'At most $7.80 for this machine', 'the training config', '60 GB or 100 GB disk', '$10.80'
    ]) expect(html).toContain(text)
    // (the same size twice is said once)
    expect(draw('Approve', { answers: { ...a, captionRent: { ...a.captionRent, disk: '100' } }, facts: facts(), onClose: () => undefined })).toMatch(/and its 100 GB disk costs/)
    // captions alone: nothing of the training leaves this PC
    const alone = draw('Approve', { answers: { ...a, trainOn: 'this-pc' }, facts: facts(), onClose: () => undefined })
    expect(alone).toContain('Collect, prepare, check, train and test')
    expect(alone).toContain('$3.00')
    expect(alone).not.toMatch(/the training config|In all|Train and test, on/)
    expect(draw('Approve', { answers: answers(), facts: facts(), onClose: () => undefined })).not.toMatch(/Caption, on|Smaller copies|In all/)
  })
  it('Set up: the caption card has the choice and the same box as the training, each with its own ids', () => {
    const ready = (data: unknown[]): object => ({ state: 'ready', data })
    const lists = { caption: ready([saved('a')]), model: ready([{ name: 'A 9B model', value: '9b' }]), train: ready([saved('b')]), test: ready([saved('c')]) }
    const apps = { ...APPS, 'training-captioner': { installed: true, version: '3.0.0', kinds: ['caption', 'rental-end'] } }
    const setUp = (over: Partial<Answers>, f: Facts = facts({ apps }), l: object = lists): string => draw('SetUp', { answers: answers({}, over), setAnswers: () => undefined, lists: l, facts: f, onStart: () => undefined })
    const card = (html: string, id: string): string => html.split('<section ').find((x) => x.includes(`id="card-${id}"`))!
    const model = { captionOn: 'vast', captionModel: { name: 'A 9B model', value: '9b' } } as const
    const html = setUp(model)
    for (const [id, set] of [['caption', 'captionRent'], ['train', 'rent']]) {
      for (const part of ['Gpu', 'Price', 'Hours', 'Disk', 'Data', 'Look']) expect(card(html, id).split(`id="${set}${part}"`), `${set}${part}`).toHaveLength(2)
    }
    // the box is the very same but for its ids and values
    const box = (x: string, set: string): string => /<div class="fl-rent".*$/s.exec(x)![0].split('</section>')[0].replaceAll(new RegExp(`"${set}(?=[A-Z-])`, 'g'), '"SET').replaceAll(/ value="[^"]*"/g, '')
    expect(box(card(html, 'caption'), 'captionRent')).toBe(box(card(html, 'train'), 'rent'))
    expect(card(html, 'caption')).toMatch(/id="model".*A 9B model/s)
    expect(html).toContain('$10.80')
    expect(new Set([...html.matchAll(/ id="([^"]+)"/g)].map((m) => m[1])).size).toBe([...html.matchAll(/ id="([^"]+)"/g)].length)
    // on this PC neither
    expect(card(setUp({}), 'caption')).not.toMatch(/id="model"|fl-rent/)
    // an older Captioner: greyed out, with the reason; the training can still be rented for
    const old = card(setUp({}, facts({ apps: { ...apps, 'training-captioner': { ...apps['training-captioner'], kinds: ['caption'] } } })), 'caption')
    expect(old).toMatch(/This Rulz Training Captioner cannot rent a machine for a workflow yet\. Update it first\./)
    expect(html).not.toMatch(/runs on this PC so far|cannot rent/)
  })
  it('saving the files of a caption machine leads to vast.ai, never to the Trainer', async () => {
    const box = async (name: string, over: Partial<RentalView> = {}): Promise<string> => {
      const v = await view(fake({ odd: true }), name)
      const m = { ...v.money!, rentals: v.money!.rentals.map((r) => ({ ...r, ...over })) }
      return draw('SaveFiles', { view: { ...v, money: m }, a: askedOf(m)[0], busy: false, answer: () => undefined, onClose: () => undefined })
    }
    for (const html of [await box('runa_v1'), await box('runa_v1', { step: null })]) {
      expect(html).toContain('On vast.ai’s own Instances page')
      expect(html).toMatch(/<a [^>]*href="https:\/\/cloud\.vast\.ai\/instances\/"/)
      expect(html).not.toMatch(/RulZ AI Trainer|a training/)
    }
    const trained = await box('ivo_v1')
    expect(trained).toMatch(/In RulZ AI Trainer, on the Rent GPUs tab/)
    expect(trained).toMatch(/Open RulZ AI Trainer/)
  })
  it('between two machines the page says that none is left and that another is rented later', async () => {
    const html = page(await view(fake({ odd: true }), 'nele_v1'))
    expect(html).toMatch(/Another machine is rented when step 7 starts\./)
    expect(html).toMatch(/No rentals left\. vast\.ai was asked at/)
    expect(primaries(html)).toEqual(['Review'])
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
    for (const machine of LIVE_PHASES) expect(primaries(page(await view(fake({ machine, captions: true }), 'mira_v1'))).length, `captions, ${machine}`).toBeLessThanOrEqual(1)
    // a look that waits, with a machine of an earlier try left
    const juno = await view(fake(), 'juno_v1')
    const two = await view(fake({ odd: true }), 'two_v1')
    expect(primaries(page({ ...juno, money: two.money }))).toHaveLength(1)
  }, 30_000)
  it('Help says what can be rented, not that it comes later', () => {
    const html = draw('Help', { onClose: () => undefined })
    expect(html).toMatch(/can run on a machine rented on vast\.ai/)
    expect(html).toMatch(/so can captioning/)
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
  expect(rentingSteps(buildWorkflow(answers({}, { trainOn: 'this-pc' })))).toEqual([])
})
