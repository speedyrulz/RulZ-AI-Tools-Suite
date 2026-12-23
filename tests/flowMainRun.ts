// Run folders on the disk for the tests of the Workflows window's main side: a workflow, its state, and a caption step's
// result with its pictures and captions.
import { createHash } from 'node:crypto'
import { appendFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { newState, readWorkflow, type RunState, type Workflow } from '@shared/flow/run'
import { only } from './flow/world'

export const sha = (s: string): string => createHash('sha256').update(s).digest('hex')

/** A tiny PNG (1 x 1 pixel). */
export const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==', 'base64')

export function tempDir(name = 'rulz-flowmain-'): string {
  return mkdtempSync(join(tmpdir(), name))
}

export interface TestRun {
  folder: string
  workflow: Workflow
  out: string
  state: RunState
  save(): void
  /** Writes the caption step's result.json with these items. */
  result(items: object[]): void
  event(e: object): void
}

/** A run of collect, review, prepare and caption, at the caption step with its result folder made. */
export function makeRun(parent: string, name = 'mira'): TestRun {
  const folder = join(parent, name)
  mkdirSync(join(folder, 'requests'), { recursive: true })
  const workflow = readWorkflow({ ...only('1-collect', '2-review', '3-prepare', '4-caption'), name })!
  writeFileSync(join(folder, 'workflow.json'), JSON.stringify(workflow))
  const state = newState(workflow)
  for (const id of ['1-collect', '2-review', '3-prepare']) state.steps[id] = { ...state.steps[id], state: 'done', attempt: 1 }
  state.step = '4-caption'
  state.status = 'done'
  state.steps['4-caption'] = { ...state.steps['4-caption'], state: 'done', attempt: 1, out: 'steps/4-caption', startedAt: 1000, endedAt: 2000 }
  const out = join(folder, 'steps', '4-caption')
  mkdirSync(out, { recursive: true })
  const run: TestRun = {
    folder,
    workflow,
    out,
    state,
    save: () => writeFileSync(join(folder, 'state.json'), JSON.stringify(state)),
    result: (items) => writeFileSync(join(out, 'result.json'), JSON.stringify({ contract: 1, kind: 'caption', version: '1.0.0', items, summary: {} })),
    event: (e) => appendFileSync(join(folder, 'events.jsonl'), JSON.stringify(e) + '\n')
  }
  run.save()
  return run
}

/** A finished picture with its caption file, in the run's caption folder. */
export function picture(run: TestRun, id: string, caption = `a photo of ${id}`, file = `${id}.png`, problems: string[] = []): object {
  writeFileSync(join(run.out, ...file.split('/')), PNG)
  writeFileSync(join(run.out, `${id}.txt`), caption)
  return { id, state: 'done', from: id, file, sha256: sha(id), caption: { file: `${id}.txt`, sha256: sha(caption), problems }, size: 1 }
}
