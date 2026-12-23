// The bundled combine worker, on a machine that always looks large enough for helper threads. Each helper notes its
// answers in a file, as the worker itself does not tell whether helpers or its own thread checked a layer.
const { appendFileSync } = require('node:fs')
const os = require('node:os')
const { parentPort, workerData } = require('node:worker_threads')

os.availableParallelism = () => 12
if (workerData.helper) {
  const post = parentPort.postMessage.bind(parentPort)
  parentPort.postMessage = (m) => {
    appendFileSync(workerData.notes, `${JSON.stringify(m)}\n`)
    post(m)
  }
}
require('./combine-worker.cjs')
