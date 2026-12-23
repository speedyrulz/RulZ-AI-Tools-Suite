// The smallest worker that starts a worker from its own file: the inner one adds to shared memory the outer one reads.
const { Worker, parentPort, workerData } = require('node:worker_threads')

if (workerData.shared) {
  Atomics.add(new Int32Array(workerData.shared), 0, 41)
  parentPort.postMessage('added')
} else {
  const shared = new SharedArrayBuffer(4)
  const cell = new Int32Array(shared)
  cell[0] = 1
  const w = new Worker(workerData.workerPath, { workerData: { shared } })
  w.on('message', () => parentPort.postMessage({ type: 'done', value: Atomics.load(cell, 0) }))
  w.on('error', (e) => parentPort.postMessage({ type: 'error', message: String(e.stack || e) }))
}
