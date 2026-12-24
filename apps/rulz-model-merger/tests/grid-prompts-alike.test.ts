// "Finish missing images" mixes images of an older app version with new ones, so what a sweep sends to ComfyUI must stay the same
// byte for byte (CELLS_BUILT_ALIKE_SINCE in main/grid/finish.ts). The hashes below were taken from version 0.35.0.
// When one changes on purpose, raise CELLS_BUILT_ALIKE_SINCE and take new hashes.
import { createHash } from 'node:crypto'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import type { GridRequest } from '@shared/grid'
import type { MergeRecipe } from '@shared/merge'
import { CELLS_BUILT_ALIKE_SINCE } from '../src/main/grid/finish'
import { makeRig, objectInfo, WORKFLOW, type FakeComfy, type Rig } from './fixtures/twoGpu'

vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

let r: Rig
let ckptTemplate: string
/** Every prompt a server got, as the text that goes over the wire. */
const sent: Record<string, string[]> = {}

const info = (): Record<string, unknown> => ({
  ...objectInfo(['a.safetensors', 'b.safetensors', 'c.safetensors', 'sub\\d.safetensors']),
  CheckpointLoaderSimple: { input: { required: { ckpt_name: [['a.safetensors', 'b.safetensors'], {}] } } },
  CheckpointSave: { input: { required: {} } },
  CLIPMergeSimple: { input: { required: {} } },
  ModelMergeSubtract: { input: { required: {} } },
  ModelMergeAdd: { input: { required: {} } },
  ModelMergeTiny: { input: { required: { model1: ['MODEL'], model2: ['MODEL'], 'blocks.0.': ['FLOAT', {}], 'blocks.1.': ['FLOAT', {}], 'final.': ['FLOAT', {}] } } },
  LoraLoader: { input: { required: { lora_name: [['l.safetensors', 'sub\\m.safetensors'], {}] } } }
})

function record(comfy: FakeComfy): void {
  const out: string[] = (sent[comfy.tag] = [])
  const real = comfy.client.queuePrompt.bind(comfy.client)
  comfy.client.queuePrompt = (prompt, ...rest) => {
    out.push(JSON.stringify(prompt))
    return real(prompt, ...rest)
  }
}

beforeEach(async () => {
  r = await makeRig()
  for (const c of [r.comfy1, r.comfy2]) {
    c.info = info()
    record(c)
  }
  ckptTemplate = join(r.root, 'ckpt.json')
  const { '2': _clip, '7': _vae, ...rest } = WORKFLOW
  await writeFile(
    ckptTemplate,
    JSON.stringify({
      ...rest,
      '1': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'a.safetensors' } },
      '3': { class_type: 'CLIPTextEncode', inputs: { text: 'a cat', clip: ['1', 1] } },
      '4': { class_type: 'CLIPTextEncode', inputs: { text: '', clip: ['1', 1] } },
      '8': { class_type: 'VAEDecode', inputs: { samples: ['6', 0], vae: ['1', 2] } }
    })
  )
  await r.startFirst()
})
afterEach(() => r.cleanUp())

const loras: MergeRecipe['loras'] = [
  { name: 'l.safetensors', strength: 0.7, clipStrength: 0.6 },
  { name: 'sub\\m.safetensors', strength: -0.25, clipStrength: 1 }
]
const blocks: Partial<MergeRecipe> = { mode: 'blocks', blockNode: 'ModelMergeTiny', blocks: { 'blocks.1.': 0.9 } }
const values = [0, 0.3333, 1]
const seeds: Partial<GridRequest> = { rowKind: 'seeds', prompts: ['a dog'], seeds: [3, 9] }

const cases: Record<string, { hash: string; req: () => GridRequest }> = {
  ratio: { hash: '1d647efe3a77ded12c4a9863ab9da0c88b5b9d66c8f88a585b8d7bdd64e790d7', req: () => make({}, { axis: { kind: 'ratio', loraIndex: null, values } }) },
  'ratio, seeds, LoRAs': { hash: '6c3de1ae34f857a10fe1e11a3fe5ac7e16569f9fb5027e97b3c0219213f5e802', req: () => make({ loras }, { axis: { kind: 'ratio', loraIndex: null, values }, ...seeds }) },
  multiplier: { hash: '260190adb8a7afbab2ce20739f20c66297b118e619f5d6b1575e58c4c87ae862', req: () => make({ mode: 'addDifference', c: 'c.safetensors' }, { axis: { kind: 'multiplier', loraIndex: null, values } }) },
  'LoRA strength, bake': { hash: 'e0822f77d4c12bf96ea89529f20c89fa31caaad052e571b835c7707861748064', req: () => make({ mode: 'bake', b: '', loras }, { axis: { kind: 'loraStrength', loraIndex: 1, values } }) },
  'block ratio': { hash: '55b4074137a11ecbf87e83026de67e97e56dd92ed4632e164c8ef47d834861ee', req: () => make(blocks, { axis: { kind: 'blockRatio', loraIndex: null, values, blockKeys: ['blocks.0.', 'final.'] } }) },
  'ratio across, LoRA strength down': {
    hash: '88bc2fc9ee1008dce411cd16435483222d0854ecab4acd0a48e869976cdbe187',
    req: () => make({ loras }, { axis: { kind: 'ratio', loraIndex: null, values }, axisY: { kind: 'loraStrength', loraIndex: 0, values: [0, 1.5] } })
  },
  'LoRA strength across, block ratio down': {
    hash: '690d37b2b0cea5784ce14b11a833b5ab055174c3238c3df8e0d922db796647da',
    req: () => make({ ...blocks, loras }, { axis: { kind: 'loraStrength', loraIndex: 0, values }, axisY: { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: ['blocks.0.'] } })
  },
  'model files': {
    hash: '72ddaf3a0cc19e06acb11f42a6bd1ec31b0fd811a755439b6f3cc265372090f5',
    req: () => make({ loras }, { axis: { kind: 'modelFile', loraIndex: null, values: [0, 1, 2], models: ['a.safetensors', 'sub/d.safetensors', 'c.safetensors'] } })
  },
  'checkpoint, LoRA strength': {
    hash: '2bcbbe8c5d5706f8bb81b0be2b12a6cdb4ea3a95b455dff229ecfd49529cf4da',
    req: () => make({ kind: 'checkpoint', loras }, { axis: { kind: 'loraStrength', loraIndex: 0, values }, templatePath: ckptTemplate })
  },
  'two cards': {
    hash: '86158e39cc18e4f383244d15cbdf1d100a882868360fa852fefece692fde7630',
    req: () => ({ ...make({ loras }, { axis: { kind: 'loraStrength', loraIndex: 1, values } }), twoGpus: r.req().twoGpus })
  }
}
const make = (recipe: Partial<MergeRecipe>, over: Partial<GridRequest>): GridRequest => r.oneCard({ prompts: ['one', 'two'], ...over, recipe: { ...r.oneCard().recipe, ...recipe } })

it.each(Object.keys(cases))('sends the same prompts as before: %s', async (name) => {
  const { hash, req } = cases[name]
  const { id } = await r.grids.start(req())
  const job = await r.ended(id)
  expect(job.status, job.error ?? '').toBe('done')
  expect(sent.card1.length + sent.card2.length).toBe(job.cells.length)
  // Card by card: each card's prompts have one order, the two together have none.
  expect(createHash('sha256').update([...sent.card1, '--', ...sent.card2].join('\n')).digest('hex')).toBe(hash)
})

it('has no reason to ask about the sweeps of older versions', () => {
  expect(CELLS_BUILT_ALIKE_SINCE).toBe('0.31.0')
})
