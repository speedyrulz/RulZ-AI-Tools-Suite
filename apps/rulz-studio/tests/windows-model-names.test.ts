// ComfyUI on Windows lists 'krea2\x.safetensors' and accepts only that; RulZ Render says 'krea2/x.safetensors'.
import { describe, expect, it } from 'vitest'
import type { ApiGraph } from '@shared/types'
import { createComfyClient } from '../src/main/comfy/client'
import { checkGraph } from '../src/main/recipes'

const WIN = 'krea2\\turbo.safetensors'
const OWN = 'krea2/turbo.safetensors'
const NEW_WIN = 'krea2\\new_lora.safetensors'
const info = (options: string[]) => ({
  UNETLoader: { input: { required: { unet_name: [options, {}] } } },
  LoraLoader: { input: { required: { lora_name: ['COMBO', { options: [] }] } } }
})
const graph = (unet: string, lora = 'x.safetensors'): ApiGraph => ({
  '1': { class_type: 'UNETLoader', inputs: { unet_name: unet } },
  '2': { class_type: 'LoraLoader', inputs: { lora_name: lora, model: ['1', 0], url: 'https://host/a/b.safetensors' } }
})

function server(options: string[], infoFails = false) {
  const sent: ApiGraph[] = []
  const asked: string[] = []
  const answer = (v: unknown, status = 200): Response => new Response(JSON.stringify(v), { status })
  const client = createComfyClient('http://127.0.0.1:1', {
    fetch: (async (url: string, init?: RequestInit) => {
      const path = new URL(url).pathname
      asked.push(path)
      if (path === '/object_info') return infoFails ? answer('no', 500) : answer(info(options))
      if (path === '/models/loras') return answer([NEW_WIN])
      if (path === '/models/diffusion_models') return answer(options)
      sent.push(JSON.parse(String(init?.body)).prompt)
      return answer({ prompt_id: 'p', number: 1 })
    }) as typeof fetch
  })
  return { client, sent, asked }
}

describe('model names of a Windows ComfyUI', () => {
  it('lists them with /', async () => {
    expect(await server([WIN]).client.listModels('diffusion_models')).toEqual([OWN])
  })

  it('sends them as the server spells them, and leaves the caller\'s graph and other text alone', async () => {
    const s = server([WIN])
    const g = graph(OWN)
    await s.client.queuePrompt(g, {})
    expect(s.sent[0]['1'].inputs.unet_name).toBe(WIN)
    expect(s.sent[0]['2'].inputs).toEqual(g['2'].inputs)
    expect(g['1'].inputs.unet_name).toBe(OWN)
  })

  it('knows a file from the model list that the choices do not have yet, also when the choices cannot be read', async () => {
    for (const fails of [false, true]) {
      const s = server([WIN], fails)
      await s.client.listModels('loras')
      await s.client.queuePrompt(graph(OWN, 'krea2/new_lora.safetensors'), {})
      expect(s.sent[0]['2'].inputs.lora_name).toBe(NEW_WIN)
    }
  })

  it('does not ask for the choices when the lists already gave every name', async () => {
    const s = server([WIN])
    await s.client.listModels('diffusion_models')
    await s.client.queuePrompt({ '1': { class_type: 'UNETLoader', inputs: { unet_name: OWN } } }, {})
    expect(s.sent[0]['1'].inputs.unet_name).toBe(WIN)
    expect(s.asked).not.toContain('/object_info')
  })

  it('sends / names to a Linux server, also from a workflow saved on Windows', async () => {
    const s = server([OWN])
    await s.client.queuePrompt(graph(OWN), {})
    await s.client.queuePrompt(graph(WIN), {})
    expect(s.sent.map((g) => g['1'].inputs.unet_name)).toEqual([OWN, OWN])
  })

  it('asks for nothing extra when no model is in a subfolder', async () => {
    const s = server([])
    await s.client.queuePrompt({ '1': { class_type: 'UNETLoader', inputs: { unet_name: 'a.safetensors' } } }, {})
    expect(s.asked).toEqual(['/prompt'])
  })

  it('finds a recipe file in either spelling, from the list or from the choices', () => {
    const g: ApiGraph = { '1': { class_type: 'UNETLoader', inputs: { unet_name: OWN } } }
    expect(checkGraph(g, info([WIN]), {}, 's').missingModels).toEqual([])
    expect(checkGraph(g, info([WIN]), { diffusion_models: [WIN] }, 's').missingModels).toEqual([])
    expect(checkGraph(g, info([]), { diffusion_models: ['other.safetensors'] }, 's').missingModels).toEqual([{ folder: 'diffusion_models', file: OWN }])
  })
})
