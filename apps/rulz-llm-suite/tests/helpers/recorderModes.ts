// 0.56.0: the recorder modes the guided suites run under (guided-writing-design.md 12.13). The default run uses
// GUIDED_TEST_RECORDER unset = 'disabled' (0.55.0's state); vitest.config.ts runs the S4 approval suites again under
// each other mode. A test that passes its own recorder keeps it.
import type { RecordLine } from '../../src/shared/novel'
import type { GuidedHandlerDeps } from '../../src/main/guided/ipc'
import type { GuidedStore } from '../../src/main/guided/store'
import { GuidedTraining } from '../../src/main/guided/training'
import { DISABLED_RECORDER, type GuidedRecorder } from '../../src/main/guided/trainingEntries'
import type { NovelStore } from '../../src/main/novel/store'

export type RecorderMode = 'disabled' | 'enabled' | 'slow' | 'retry' | 'off' | 'throwing'
export const RECORDER_MODES: readonly RecorderMode[] = ['disabled', 'enabled', 'slow', 'retry', 'off', 'throwing']

/** The mode of this run (the vitest project's env). */
export function recorderMode(): RecorderMode {
  const m = process.env.GUIDED_TEST_RECORDER as RecorderMode | undefined
  return m && (RECORDER_MODES as readonly string[]).includes(m) ? m : 'disabled'
}

/** True when approvals of this run may write `record`, format 2 intents and training.json (not 0.55.0's path). */
export const recorderOn = (mode: RecorderMode = recorderMode()): boolean => mode !== 'disabled'

export interface RecorderOpts {
  recorder?: GuidedRecorder
  mode?: RecorderMode
}

/** The guidedHandlers deps of a mode: recordLines (the real recorder on this NovelStore) and the approvals' recorder. */
export function recorderDeps(novel: NovelStore, store: GuidedStore, opts: RecorderOpts = {}): Pick<GuidedHandlerDeps, 'recordLines' | 'recorder'> {
  if (opts.recorder) return { recorder: opts.recorder }
  const mode = opts.mode ?? recorderMode()
  if (mode === 'disabled') return {}
  const recordLines = { record: (f: string, l: RecordLine) => novel.record(f, l), appVersion: () => '0.56.0-test' }
  if (mode === 'enabled') return { recordLines }
  // The real recorder, for the wrappers (GuidedTraining keeps no state of its own but a warned flag).
  const real = new GuidedTraining({ store, record: recordLines.record, recordingState: (f) => novel.recordingState(f), appVersion: recordLines.appVersion })
  const wrap = (fn: GuidedRecorder['writeApproval']): GuidedRecorder => ({ enabled: true, writeApproval: fn })
  switch (mode) {
    case 'slow':
      // Awaits first, so other calls on the project interleave with the recording of an approval.
      return { recordLines, recorder: wrap(async (r) => (await new Promise((res) => setTimeout(res, 40)), real.writeApproval(r))) }
    case 'retry':
      return { recordLines, recorder: wrap(async () => 'retry') }
    case 'off':
      return { recordLines, recorder: wrap(async () => 'off') }
    case 'throwing':
      return {
        recordLines,
        recorder: wrap(async () => {
          throw new Error('the recorder failed')
        })
      }
  }
  return { recorder: DISABLED_RECORDER }
}
