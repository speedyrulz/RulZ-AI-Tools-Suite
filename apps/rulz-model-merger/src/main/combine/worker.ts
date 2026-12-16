// Worker thread entry: the app's own check of a combined model. Started by CombineService, which can stop it at any time.
import { parentPort, workerData } from 'node:worker_threads'
import { verifyCombined, type CombineVerifyRequest } from './verify'

export type CombineWorkerMessage =
  | { type: 'progress'; done: number; total: number }
  | { type: 'done'; message: string }
  | { type: 'error'; message: string }

const post = (m: CombineWorkerMessage): void => parentPort?.postMessage(m)

verifyCombined(workerData as CombineVerifyRequest, (done, total) => post({ type: 'progress', done, total })).then(
  (message) => post({ type: 'done', message }),
  (e: unknown) => post({ type: 'error', message: e instanceof Error ? e.message : String(e) })
)
