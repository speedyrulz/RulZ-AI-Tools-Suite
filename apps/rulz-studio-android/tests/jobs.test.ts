import { afterEach, describe, expect, it, vi } from 'vitest'
import type { PhoneJob } from '../src/shared/phone'
import { link } from '../src/lib/remote'
import { useJobs } from '../src/stores/jobs'

const j = (id: string): PhoneJob => ({ id, batchId: 'b', index: 0, state: 'running', recipeId: 'r', prompt: 'p', createdAt: 1, resultIds: [] }) as PhoneJob

describe('jobs refresh', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    useJobs.getState().clear()
  })

  it('does not let an older phone.jobs answer overwrite a newer pushed event', async () => {
    let answer: (v: PhoneJob[]) => void = () => undefined
    vi.spyOn(link, 'invoke').mockImplementation((() => new Promise((r) => (answer = r as never))) as never)
    const refresh = useJobs.getState().refresh()
    // The computer pushes a newer list while the answer is on its way.
    useJobs.getState().set([j('new')])
    answer([j('old')])
    await refresh
    expect(useJobs.getState().jobs.map((x) => x.id)).toEqual(['new'])
  })

  it('does not let an older refresh answer overwrite a newer refresh answer', async () => {
    const answers: ((v: PhoneJob[]) => void)[] = []
    vi.spyOn(link, 'invoke').mockImplementation((() => new Promise((r) => answers.push(r as never))) as never)
    const first = useJobs.getState().refresh()
    const second = useJobs.getState().refresh()
    answers[1]([j('second')])
    await second
    answers[0]([j('first')])
    await first
    expect(useJobs.getState().jobs.map((x) => x.id)).toEqual(['second'])
  })

  it('takes the answer when nothing newer arrived', async () => {
    vi.spyOn(link, 'invoke').mockResolvedValue([j('x')] as never)
    await useJobs.getState().refresh()
    expect(useJobs.getState().jobs.map((x) => x.id)).toEqual(['x'])
    expect(useJobs.getState().loaded).toBe(true)
  })

  it('ignores an answer that arrives after the list was cleared (another computer)', async () => {
    let answer: (v: PhoneJob[]) => void = () => undefined
    vi.spyOn(link, 'invoke').mockImplementation((() => new Promise((r) => (answer = r as never))) as never)
    const refresh = useJobs.getState().refresh()
    useJobs.getState().clear()
    answer([j('of-the-old-computer')])
    await refresh
    expect(useJobs.getState().jobs).toEqual([])
  })
})
