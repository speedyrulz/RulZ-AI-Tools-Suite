// Audit: Skip questions while a round is open, then Ask me more at the plan step (src/main/guided/sceneRuns.ts).
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneView } from '../src/shared/guidedScene'
import { checkSceneAction, sceneActionFacts } from '../src/shared/guidedScene'
import { askMoreFromPlanRequest } from '../src/renderer/src/lib/guidedSceneView'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, planReply, qaReply } from './helpers/guidedJobs'

afterEach(cleanDirs)

describe('Ask me more after Skip questions', () => {
  it('starts a questions job when the last round was skipped (never answered)', async () => {
    const p = await jobsProject([qaReply(2), planReply(), qaReply(1)])
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(p.w, q.id)).status).toBe('done')
    const skip = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'skip' }))
    expect((await jobEnd(p.w, skip.id)).status).toBe('done')
    const v = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    expect(v.index?.step).toBe('plan')
    // The button is offered ...
    expect(checkSceneAction(sceneActionFacts(v), 'askMoreQuestions', false).ok).toBe(true)
    // ... and the request the screen builds from the last round is accepted.
    const more = await p.w.call('guided:sceneJob', askMoreFromPlanRequest(p.folder, p.A.id, v.rounds[v.rounds.length - 1]))
    expect(more.ok, JSON.stringify({ ...more, view: undefined })).toBe(true)
    expect((await jobEnd(p.w, jobOf(more).id)).status).toBe('done')
    const after = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    expect(after.index?.step).toBe('questions')
    expect(after.index?.rounds.map((r) => r.submitted)).toEqual([false, false])
    // The skipped round stays as it was: no made-up answers in it.
    expect(after.rounds[0].answers).toBeNull()
    expect(after.rounds).toHaveLength(2)
  })
})
