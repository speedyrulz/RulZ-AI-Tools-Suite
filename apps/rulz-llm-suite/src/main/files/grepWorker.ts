// Entry of the grep worker thread. electron.vite.config.ts builds it as its own main-process file (out/main/grepWorker.js).
// It does one search and answers once; grepRunner ends the thread afterwards.
import { parentPort, workerData } from 'node:worker_threads'
import { grepFiles } from './fileTools'

async function main(): Promise<void> {
  let out: { text: string; isError: boolean }
  try {
    out = await grepFiles(workerData as Record<string, unknown>)
  } catch (e) {
    out = { text: `grep failed: ${(e as Error)?.message ?? String(e)}`, isError: true }
  }
  parentPort?.postMessage(out)
}

void main()
