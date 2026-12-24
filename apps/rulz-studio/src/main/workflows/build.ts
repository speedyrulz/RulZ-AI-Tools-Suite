// A snapshot plus the values of one job in, the job the server runs out. Pure, and the same every time: the choice in
// `{a|b}` texts comes from the job's own id, so a job built again after a restart is the job that was sent.
import { createHash } from 'node:crypto'
import { inputUploadName, type ApiGraph, type InputRef, type JobSettings } from '@shared/types'
import { isInputRefValue } from '@shared/workflows'
import { resolveDynamicPrompt } from './convert'
import { PREFIX_INPUT, outputPrefix } from './savers'
import type { Snapshot } from './store'

/** Numbers from 0 up to 1 that depend only on `text`. */
export function randomFrom(text: string): () => number {
  let a = createHash('sha256').update(text, 'utf8').digest().readUInt32LE(0)
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export interface BuiltWorkflow {
  graph: ApiGraph
  /** The text of the prompt field as it is sent ('' when the form has none). */
  sentPrompt: string
  /** The pictures to upload before the job is sent. */
  inputs: InputRef[]
}

/** Throws one plain sentence when a value has no place in the job. `pickId`: the job whose choices in `{a|b}` texts are
 *  made again (a retry has an id of its own). */
export function buildWorkflow(snapshot: Snapshot, values: NonNullable<JobSettings['workflow']>['values'], jobId: string, pickId = jobId): BuiltWorkflow {
  const graph = structuredClone(snapshot.graph)
  const inputs: InputRef[] = []
  for (const field of snapshot.fields) {
    if (field.kind === 'readonly' || !Object.hasOwn(values, field.id)) continue
    let value = values[field.id]
    if (field.kind === 'image' && isInputRefValue(value)) {
      if (!inputs.includes(value)) inputs.push(value)
      value = inputUploadName(value)
    }
    for (const t of field.targets) {
      const node = graph[t.node]
      if (!node || !Object.hasOwn(node.inputs, t.input)) throw new Error(`"${field.label}" of "${field.group}" has no place in this workflow's job any more.`)
      node.inputs[t.input] = value
    }
  }
  for (const d of snapshot.dynamic) {
    const node = graph[d.node]
    const text = node?.inputs[d.input]
    // each text has its own sequence, so changing one prompt never changes the picks in another
    if (typeof text === 'string') node.inputs[d.input] = resolveDynamicPrompt(text, randomFrom(`${pickId}|${d.node}|${d.input}`))
  }
  snapshot.outputs.forEach((o, i) => {
    const node = graph[o.node]
    if (!node) throw new Error(`The save node "${o.title}" is not in this workflow's job any more.`)
    node.inputs[PREFIX_INPUT] = outputPrefix(jobId, i + 1)
  })
  const prompt = snapshot.fields.find((f) => f.role === 'prompt')
  const at = prompt?.targets[0]
  const sent = at ? graph[at.node].inputs[at.input] : undefined
  return { graph, sentPrompt: typeof sent === 'string' ? sent : String(prompt?.value ?? ''), inputs }
}
