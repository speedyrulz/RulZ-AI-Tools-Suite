import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Answer, Project } from '@shared/types'
import { Saver } from '@renderer/lib/saver'
import { project, settle } from './make'

const p = (n: number): Project => project({ skipped: [n] })
let saved: number[]
let answers: ((a: Answer) => void)[]
let problems: string[]
let saver: Saver

beforeEach(() => {
  vi.useFakeTimers()
  saved = []
  answers = []
  problems = []
  saver = new Saver((project) => {
    saved.push(project.skipped[0]!)
    return new Promise((resolve) => answers.push(resolve))
  }, (m) => problems.push(m))
})
afterEach(() => vi.useRealTimers())

describe('saving the project', () => {
  it('waits for a pause and saves only the newest', async () => {
    saver.change(p(1))
    await vi.advanceTimersByTimeAsync(200)
    saver.change(p(2))
    await vi.advanceTimersByTimeAsync(299)
    expect(saved).toEqual([])
    await vi.advanceTimersByTimeAsync(1)
    expect(saved).toEqual([2])
    expect(saver.dirty).toBe(true)
    answers[0]!({ ok: true, value: null })
    await settle()
    expect(saver.dirty).toBe(false)
  })
  it('saves at once when asked, and ends only when everything is saved', async () => {
    saver.change(p(1))
    let ended = false
    void saver.flush().then(() => (ended = true))
    await settle()
    expect(saved).toEqual([1])
    saver.change(p(2))
    answers[0]!({ ok: true, value: null })
    await settle()
    expect(saved).toEqual([1, 2])
    expect(ended).toBe(false)
    answers[1]!({ ok: true, value: null })
    await settle()
    expect(ended).toBe(true)
  })
  it('never saves twice at the same time', async () => {
    saver.change(p(1))
    void saver.flush()
    saver.change(p(2))
    void saver.flush()
    await settle()
    expect(saved).toEqual([1])
  })
  it('says when it did not work', async () => {
    saver.change(p(1))
    void saver.flush()
    answers[0]!({ ok: false, message: 'The disk is full.' })
    await settle()
    expect(problems).toEqual(['The disk is full.'])
  })
  it('does not end in an error when the call breaks', async () => {
    const broken = new Saver(() => Promise.reject(new Error('gone')), (m) => problems.push(m))
    broken.change(p(1))
    await broken.flush()
    expect(problems).toHaveLength(1)
  })
  it('forgets a project that was closed', async () => {
    saver.change(p(1))
    saver.drop()
    await vi.advanceTimersByTimeAsync(1000)
    expect(saved).toEqual([])
  })
})
