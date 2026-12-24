// Worker thread entry: reads the input LoRAs, merges them on the CPU, writes the result, reads it back and verifies it.
// Started by LoraMergeService; the main thread can terminate it at any time (cancel).
import { parentPort, workerData } from 'node:worker_threads'
import { loraBlocksField } from '@shared/loraMerge'
import { readSafetensorsHeader } from '../models/safetensors'
import { openTensorReader, readSafetensorsFile, writeSafetensors } from '../models/tensors'
import { computeBlockTable } from './gram'
import { computeRankTable, mergeLoras, layerNeeds, verifyMergedLora, type MergedLayer, type MergeInput } from './merge'
import { helperCount, LayerPool, serveLayers, type HelperRequest, type HelperTask } from './pool'
import type {
  BlockTableWorkerMessage,
  BlockTableWorkerRequest,
  LoraWorkerMessage,
  LoraWorkerRequest,
  RankTableWorkerMessage,
  RankTableWorkerRequest
} from './workerTypes'

function post(m: LoraWorkerMessage | RankTableWorkerMessage | BlockTableWorkerMessage): void {
  parentPort?.postMessage(m)
}

/** Threads for the layers of a shrink or a table; null when one would do or when they cannot be started. */
function startPool(req: LoraWorkerRequest | RankTableWorkerRequest | BlockTableWorkerRequest, inputs: MergeInput[], task: HelperTask): LayerPool | null {
  if (!req.workerPath || !inputs.every((i) => i.data.buffer instanceof SharedArrayBuffer)) return null
  try {
    let count = req.helpers
    if (count === undefined) {
      const need = layerNeeds(inputs)
      count = helperCount(need.layers, need.bytes)
      if (count === 1) return null // no faster than this thread
    }
    return count > 0 ? new LayerPool(req.workerPath, count, inputs, task) : null
  } catch {
    return null // the merge works without helpers, and reports what is wrong with its inputs itself
  }
}

async function runTable(req: RankTableWorkerRequest): Promise<void> {
  const inputs: MergeInput[] = []
  for (const i of req.inputs) {
    const f = await readSafetensorsFile(i.path, true)
    inputs.push({ name: i.name, header: f.header, data: f.data, weight: i.weight, ...loraBlocksField(i.blocks) })
  }
  const pool = startPool(req, inputs, 'rankTable')
  const table = await computeRankTable(inputs, req.rank, {
    onProgress: (done, total) => post({ type: 'progress', done, total }),
    ...(pool ? { energy: (index, ranks) => pool.run<number[]>({ index, ranks }) } : {})
  }).finally(() => pool?.close())
  post({ type: 'tableDone', table, helperLayers: pool?.answered ?? 0 })
}

async function runBlockTable(req: BlockTableWorkerRequest): Promise<void> {
  const inputs: MergeInput[] = []
  for (const i of req.inputs) {
    const f = await readSafetensorsFile(i.path, true)
    // The table takes no weights: the page applies them.
    inputs.push({ name: i.name, header: f.header, data: f.data, weight: 1 })
  }
  const pool = startPool(req, inputs, 'blockTable')
  const table = await computeBlockTable(inputs, {
    onProgress: (done, total) => post({ type: 'progress', done, total }),
    ...(pool ? { gram: (index) => pool.run<number[]>({ index }) } : {})
  }).finally(() => pool?.close())
  post({ type: 'blockTableDone', table, helperLayers: pool?.answered ?? 0 })
}

async function run(req: LoraWorkerRequest): Promise<void> {
  // An exact merge only copies and scales: more threads would not make it faster.
  const shrink = req.recipe.mode === 'shrink'
  const inputs: MergeInput[] = []
  for (const i of req.inputs) {
    const f = await readSafetensorsFile(i.path, shrink)
    inputs.push({ name: i.name, header: f.header, data: f.data, weight: i.weight, ...loraBlocksField(i.blocks) })
  }
  const pool = shrink ? startPool(req, inputs, req.recipe) : null
  const merged = await mergeLoras(inputs, req.recipe, {
    appVersion: req.appVersion,
    inputHeaderSha256: req.inputHeaderSha256,
    onProgress: (done, total) => post({ type: 'progress', done, total }),
    ...(pool ? { layer: (index) => pool.run<MergedLayer>({ index }) } : {})
  }).finally(() => pool?.close())
  const written = await writeSafetensors(req.outPath, merged.tensors, merged.metadata)
  merged.tensors.length = 0 // on disk now: free them before the check allocates its values
  // Read back a tensor at a time: the whole file in RAM would cost its size again.
  const header = await readSafetensorsHeader(req.outPath)
  const saved = openTensorReader(req.outPath, header)
  let verify: ReturnType<typeof verifyMergedLora>
  try {
    // The block strengths come from the recipe, not from what the merge was given: if they got lost on the way to one of
    // the two, the check says so.
    verify = verifyMergedLora(
      { header, read: saved.read },
      inputs.map((i, n) => ({ header: i.header, data: i.data, weight: i.weight, ...loraBlocksField(req.recipe.inputs[n]?.blocks) })),
      req.recipe
    )
  } finally {
    saved.close()
  }
  post({
    type: 'done',
    sizeBytes: written.bytes,
    modules: merged.modules,
    rank: merged.rank,
    energyKept: merged.energyKept,
    verify: { ok: verify.ok, message: verify.message },
    metadata: merged.metadata,
    helperLayers: pool?.answered ?? 0
  })
}

const request = workerData as LoraWorkerRequest | RankTableWorkerRequest | BlockTableWorkerRequest | HelperRequest
if ('kind' in request && request.kind === 'layers') serveLayers(request, parentPort!)
else {
  const started =
    'kind' in request && request.kind === 'rankTable'
      ? runTable(request)
      : 'kind' in request && request.kind === 'blockTable'
        ? runBlockTable(request)
        : run(request as LoraWorkerRequest)
  started.catch((e: unknown) => {
    post({ type: 'error', message: e instanceof Error ? e.message : String(e) })
  })
}
