// The fake window.flow that the screens are built and shown against: its runs are real workflows in real states.
import { describe, expect, it } from 'vitest'
import { readWorkflow } from '../src/shared/flow/run'
import { offersOf } from '../src/shared/flow/view'
import { makeFakeFlow } from '../src/renderer/src/flow/fake'
import { bestOf, closeRows, testCells, savesCompared } from '../src/renderer/src/flow/model'

const flow = makeFakeFlow({ delay: 0 })
const ok = <T>(r: { ok: T } | { error: string }): T => {
  if ('error' in r) throw new Error(r.error)
  return r.ok
}

describe('the fake flow', () => {
  it('has a Captioner that lists its models and can rent, and an older one that does neither', async () => {
    const lists = async (f = flow): Promise<string[]> => Object.keys(ok(await f.options('training-captioner', 'caption')))
    const kinds = async (f = flow): Promise<string[]> => (await f.facts()).apps['training-captioner'].kinds
    expect([await lists(), await kinds()]).toEqual([['prompt', 'model'], ['caption', 'rental-end']])
    const old = makeFakeFlow({ noRent: 'captioner' })
    expect([await lists(old), await kinds(old)]).toEqual([['prompt'], ['caption']])
    expect((await old.facts()).apps['rulz-trainer'].kinds).toContain('rental-end')
  })
  it('every run is a workflow the launcher reads', async () => {
    const o = await flow.overview()
    expect(o.runs.length).toBeGreaterThanOrEqual(8)
    for (const r of o.runs) {
      const v = ok(await flow.run(r.id))
      expect(readWorkflow(JSON.parse(JSON.stringify(v.workflow))), r.name).not.toBeNull()
    }
  })
  it('the run after an uncertain close offers Close anyway and lists its programs', async () => {
    const o = await flow.overview()
    const row = o.runs.find((r) => r.name === 'kai_v1')!
    const v = ok(await flow.run(row.id))
    expect(offersOf(v.workflow, v.state, v.alive).closeAnyway).toBe(true)
    const rows = closeRows(v)
    expect(rows.length).toBeGreaterThan(0)
    expect(rows[0].title).toBe('The training of kai_v1')
    expect(rows[0].detail).toMatch(/process \d+/)
  })
  it('the finished run with scores has a best save, and the one without has none', async () => {
    const o = await flow.overview()
    const withScores = ok(await flow.run(o.runs.find((r) => r.name === 'tomas_v2')!.id))
    const none = ok(await flow.run(o.runs.find((r) => r.name === 'tomas_v1')!.id))
    expect(bestOf(withScores.results.test?.summary)).not.toBeNull()
    expect(bestOf(none.results.test?.summary)).toBeNull()
    const cells = testCells(ok(await flow.items(withScores.id, 'test')))
    expect(savesCompared(cells).length).toBeGreaterThan(1)
  })
  it('gives a report of the failed run, one without a log, and an error for an unknown run', async () => {
    const o = await flow.overview()
    const run = (name: string): string => o.runs.find((r) => r.name === name)!.id
    const failed = ok(await flow.stepReport(run('kai_v1'), 'train'))
    expect(failed).toMatchObject({ logState: 'ok', attempt: 1 })
    expect(failed.error).toBeTruthy()
    expect(failed.log.length).toBeGreaterThan(20)
    expect(ok(await flow.stepReport(run('old_town'), 'check'))).toMatchObject({ logState: 'none', log: [] })
    expect(await flow.stepReport('0'.repeat(16), 'train')).toHaveProperty('error')
  })
})
