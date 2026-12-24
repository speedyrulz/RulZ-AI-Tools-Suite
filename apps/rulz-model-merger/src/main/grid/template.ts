// Sample grids: reads a user's ComfyUI workflow (API format) and builds one grid cell's prompt from it. Pure, no I/O.
// A change that sends another prompt for the same sweep must raise CELLS_BUILT_ALIKE_SINCE in finish.ts.
import { GRID_CLIP_FPS, type GridClipInfo, type GridTemplateInfo } from '@shared/grid'
import type { MergeRecipe } from '@shared/merge'
import { buildMergeModelSubgraph } from '../merge/graph'

type Node = { class_type: string; inputs: Record<string, unknown> }
type Link = [string, number]
type Nodes = Record<string, Node>

const LOADER_CLASSES = ['UNETLoader', 'CheckpointLoaderSimple']
const IMAGE_OUTPUT_CLASSES = ['SaveImage', 'PreviewImage']
/** Video outputs: used only when there is no image output; their decoded frames are previewed as images. */
const VIDEO_OUTPUT_CLASSES = ['SaveVideo', 'SaveWEBM', 'SaveAnimatedWEBP', 'SaveAnimatedPNG', 'VHS_VideoCombine']
/**
 * Prompt inputs of the encoders, the main one first. Some carry several side by side (SDXL: text_g + text_l, Flux: clip_l +
 * t5xxl, SD3: + clip_g, HiDream: + llama, Kandinsky 5: qwen25_7b, HunyuanDiT: bert + mt5xl); Lumina 2 has
 * user_prompt. The same names as TEXT_KEYS in the engine's calibrate.py.
 */
const TEXT_KEYS = ['text', 'prompt', 'text_g', 't5xxl', 'text_l', 'clip_l', 'clip_g', 'llama', 'qwen25_7b', 'bert', 'mt5xl', 'user_prompt']

/** The main prompt input plus its siblings on the same node that hold a string or a link. */
function promptInputNames(n: Node | undefined, main: string): string[] {
  if (!n) return [main]
  return [main, ...TEXT_KEYS.filter((k) => k !== main && (typeof n.inputs[k] === 'string' || isLink(n.inputs[k])))]
}
/** Inputs the prompt walk does not follow (they never lead to the text). */
const SKIP_KEYS = new Set(['model', 'clip', 'vae'])
/** Inputs that carry a conditioning: positive, negative_A, conditioning_to, cond1 (but not a switch's `condition`). */
const COND_KEY = /^(positive|negative|cond(?!ition(?!ing)))/i
const SEED_KEYS = ['seed', 'noise_seed']

const UI_FORMAT_ERROR =
  'This is a workflow file, not the API format. In ComfyUI use Workflow > Export (API) and pick that file.'

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function isLink(v: unknown): v is Link {
  return Array.isArray(v) && v.length === 2 && typeof v[0] === 'string' && typeof v[1] === 'number'
}

function fileName(path: string): string {
  const parts = path.split(/[\\/]/)
  return parts[parts.length - 1] || path
}

/** Numeric-aware id order ("5:1" < "10"). */
function compareIds(a: string, b: string): number {
  const pa = a.split(':')
  const pb = b.split(':')
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const x = pa[i]
    const y = pb[i]
    if (x === undefined) return -1
    if (y === undefined) return 1
    const nx = Number(x)
    const ny = Number(y)
    if (Number.isFinite(nx) && Number.isFinite(ny) && nx !== ny) return nx - ny
    if (!(Number.isFinite(nx) && Number.isFinite(ny)) && x !== y) return x < y ? -1 : 1
  }
  return 0
}

/**
 * The IMAGE link a preview of output `id` reads: its own `images` input, or the `images` of the node feeding its
 * `video` input (SaveVideo <- CreateVideo). null when there is none.
 */
function framesLink(nodes: Nodes, id: string): Link | null {
  const n = nodes[id]
  if (!n) return null
  if (isLink(n.inputs.images)) return n.inputs.images
  const v = n.inputs.video
  if (isLink(v)) {
    const src = nodes[v[0]]
    if (src && isLink(src.inputs.images)) return src.inputs.images
  }
  return null
}

/** A number written in the node, or in a simple primitive node it is linked to; else null. */
function literalNumber(nodes: Nodes, v: unknown): number | null {
  let value = v
  if (isLink(v)) {
    const src = nodes[v[0]]
    if (!src || !(/^Primitive/.test(src.class_type) || Object.keys(src.inputs).join() === 'value')) return null
    value = src.inputs.value
  }
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/** How the latent nodes of video models call their number of frames (they have a width and a height too). */
const FRAME_KEYS = ['length', 'video_frames', 'num_frames']

/** True when every node that sets a number of frames for output `id` sets 1. When that is not known the run itself shows it. */
function makesOneFrame(nodes: Nodes, id: string): boolean {
  const counts: Array<number | null> = []
  for (const up of upstream(nodes, [id])) {
    const { inputs } = nodes[up]
    if (!('width' in inputs && 'height' in inputs)) continue
    for (const k of FRAME_KEYS) if (k in inputs) counts.push(literalNumber(nodes, inputs[k]))
  }
  return counts.length > 0 && counts.every((n) => n === 1)
}

/** What the clip of video output `id` is made from, or undefined when it makes a single frame. */
function clipOf(nodes: Nodes, id: string): GridClipInfo | undefined {
  const frames = framesLink(nodes, id)
  if (!frames || makesOneFrame(nodes, id)) return undefined
  const own = nodes[id].inputs
  // SaveVideo has neither: the rate and the sound are on the CreateVideo that feeds it.
  const from = !isLink(own.images) && isLink(own.video) ? nodes[own.video[0]].inputs : own
  const rate = literalNumber(nodes, from.fps) ?? literalNumber(nodes, from.frame_rate)
  const known = rate !== null && rate > 0
  const link = [from.fps, from.frame_rate].find((v) => isLink(v) && nodes[v[0]]) as Link | undefined
  return {
    frames: [...frames],
    // The range CreateVideo takes.
    fps: known ? Math.min(120, Math.max(1, rate)) : GRID_CLIP_FPS,
    fpsAssumed: !known,
    // A number that is no rate (0) is not passed on.
    ...(rate === null && link ? { fpsLink: [...link] as Link } : {}),
    audio: isLink(from.audio) && nodes[from.audio[0]] ? [...from.audio] : null
  }
}

/** How a server takes the nodes that make a clip (see clipServerOf in clips.ts). */
export interface ClipServer {
  /** SaveVideo's codec is an input of the chosen format, as in newer ComfyUI versions. */
  nested: boolean
  /** The server can make odd frame sizes even. H.264 in the format every player takes needs that. */
  even: boolean
}

/** What a prompt needs to make a clip as well. */
export interface ClipNodes extends ClipServer {
  /** SaveVideo's filename_prefix. */
  prefix: string
  sound: boolean
  /** The server takes the workflow's own link for the frame rate (see rateLinkFits in clips.ts). */
  fpsLink: boolean
}

/** Adds the nodes that save the frames as an H.264 mp4 and returns the last one's id. The rest of the prompt stays as it is. */
function addClipNodes(all: Nodes, clip: GridClipInfo, c: ClipNodes): string {
  let name = 'clip'
  while (Object.keys(all).some((k) => k.startsWith(name))) name += '_'
  let images: Link = clip.frames
  if (c.even) {
    // Even frames come out of this node as they went in.
    all[`${name}_even`] = { class_type: 'ResizeImageMaskNode', inputs: { input: images, resize_type: 'scale to multiple', 'resize_type.multiple': 2, scale_method: 'area' } }
    images = [`${name}_even`, 0]
  }
  all[`${name}_make`] = { class_type: 'CreateVideo', inputs: { images, fps: (c.fpsLink && clip.fpsLink) || clip.fps, ...(c.sound && clip.audio ? { audio: clip.audio } : {}) } }
  const format = c.nested ? { format: 'mp4', 'format.codec': 'h264' } : { format: 'mp4', codec: 'h264' }
  all[`${name}_save`] = { class_type: 'SaveVideo', inputs: { video: [`${name}_make`, 0], filename_prefix: c.prefix, ...format } }
  return `${name}_save`
}

/** Turns output `id` into a PreviewImage of its frames (SaveImage, or a video output's decoded frames). */
function toPreview(out: Nodes, id: string): void {
  if (out[id].class_type === 'PreviewImage') return
  const link = framesLink(out, id)
  if (!link) throw new Error(`Output ${id} (${out[id].class_type}) has no image input; load the workflow again.`)
  out[id] = { class_type: 'PreviewImage', inputs: { images: [...link] } }
}

/**
 * Nodes a measure bypasses (input name passed through): ComfyUI's device pickers, because a measure runs on the GPU
 * mqo picks, and preview-only model patches, because nobody sees previews during a measure and they can name files
 * (a tiny preview VAE) a rented machine does not have.
 */
const DEVICE_NODES: Record<string, string> = {
  SelectModelDevice: 'model',
  SelectCLIPDevice: 'clip',
  SelectVAEDevice: 'vae',
  ModelPreviewOverrideKJ: 'model'
}

/** Removes device-picker nodes, pointing what read them at their input. */
function bypassDeviceNodes(out: Nodes): void {
  for (const [id, n] of Object.entries(out)) {
    const key = DEVICE_NODES[n.class_type]
    const src = key ? n.inputs[key] : undefined
    if (!isLink(src)) continue
    delete out[id]
    for (const m of Object.values(out)) {
      for (const [k, v] of Object.entries(m.inputs)) if (isLink(v) && v[0] === id) m.inputs[k] = [...src]
    }
  }
}

/** Replaces linked seeds and steps with a literal number (the linked one when it is found; mqo sets the real one). */
function literalSeedsAndSteps(out: Nodes): void {
  for (const n of Object.values(out)) {
    for (const key of [...SEED_KEYS, 'steps']) {
      const v = n.inputs[key]
      if (!isLink(v)) continue
      const hit = resolveNumber(out, v[0], new Set(), key === 'steps' ? ['steps'] : SEED_KEYS)
      // The engine only sets whole numbers.
      n.inputs[key] = Math.round(hit ? (out[hit.id].inputs[hit.input] as number) : 1)
    }
  }
}

function parseNodes(json: unknown): Nodes | null {
  if (!isRecord(json)) return null
  const out: Nodes = {}
  const keys = Object.keys(json)
  if (keys.length === 0) return null
  for (const k of keys) {
    const n = json[k]
    if (!isRecord(n) || typeof n.class_type !== 'string' || !isRecord(n.inputs)) return null
    out[k] = { class_type: n.class_type, inputs: n.inputs }
  }
  return out
}

/** Every node that feeds `starts` (the starts included), following links backward. `cut` is one input whose link is ignored. */
function upstream(nodes: Nodes, starts: string[], cut?: { id: string; inputs: string[] }): Set<string> {
  const seen = new Set<string>()
  const stack = [...starts]
  while (stack.length > 0) {
    const id = stack.pop() as string
    if (seen.has(id) || !nodes[id]) continue
    seen.add(id)
    for (const [k, v] of Object.entries(nodes[id].inputs)) {
      if (!isLink(v)) continue
      if (cut && cut.id === id && cut.inputs.includes(k)) continue
      stack.push(v[0])
    }
  }
  return seen
}

/** Every node fed by the loader's MODEL output (index 0) and, from there, by any output. The loader is not included. */
function downstreamOfModel(nodes: Nodes, loaderId: string): Set<string> {
  const seen = new Set<string>()
  let queue: string[] = []
  const eat = (from: string, index: number | null): string[] => {
    const out: string[] = []
    for (const [nid, n] of Object.entries(nodes)) {
      for (const v of Object.values(n.inputs)) {
        if (isLink(v) && v[0] === from && (index === null || v[1] === index)) {
          out.push(nid)
          break
        }
      }
    }
    return out
  }
  queue = eat(loaderId, 0)
  while (queue.length > 0) {
    const next: string[] = []
    for (const id of queue) {
      if (seen.has(id) || id === loaderId) continue
      seen.add(id)
      next.push(...eat(id, null))
    }
    queue = next
  }
  return seen
}

/**
 * True when the loader's MODEL output reaches a sampler-like node through `model` inputs only (model patches, LoRA
 * loaders, guiders). A loader whose model only feeds e.g. a detector, whose masks or images later reach the sampler
 * (SAM 3 crop -> VAEEncode -> latent), does not count.
 */
function modelReachesSampler(nodes: Nodes, loaderId: string): boolean {
  const chain = new Set<string>([loaderId])
  let grew = true
  while (grew) {
    grew = false
    for (const [nid, n] of Object.entries(nodes)) {
      if (chain.has(nid)) continue
      const fedModel = Object.entries(n.inputs).some(
        ([k, v]) => /^model\d*$/.test(k) && isLink(v) && chain.has(v[0]) && (v[0] !== loaderId || v[1] === 0)
      )
      if (!fedModel) continue
      if (isSamplerLike(n) || /sampler/i.test(n.class_type)) return true
      chain.add(nid)
      grew = true
    }
  }
  return false
}

function isSamplerLike(n: Node): boolean {
  if (isLink(n.inputs.positive) || isLink(n.inputs.guider)) return true
  return /guider/i.test(n.class_type) && (isLink(n.inputs.model) || isLink(n.inputs.conditioning))
}

function samplerEntryLink(n: Node): Link | null {
  if (isLink(n.inputs.positive)) return n.inputs.positive
  if (!/guider/i.test(n.class_type)) return null
  if (isLink(n.inputs.conditioning)) return n.inputs.conditioning
  // DualCFGGuider: cond1 is the full prompt, cond2 the reference one.
  return isLink(n.inputs.cond1) ? n.inputs.cond1 : null
}

/**
 * The nodes the prompt walk goes to from `n`: only its conditioning inputs when it has any, so a mask or control image made
 * by a text-driven detector is not followed. `wide` follows every input. At nodes that carry both conditionings
 * (InpaintModelConditioning, ControlNetApplyAdvanced) the walk stays on its side, and an input named exactly `positive` goes
 * before extra ones (positive_pose of WanAnimate2ToVideo). Same rule as _walk_inputs in the engine's calibrate.py.
 */
function walkInputs(n: Node, side: 'positive' | 'negative', wide: boolean): string[] {
  const links = Object.entries(n.inputs).flatMap(([k, v]) => (isLink(v) && !SKIP_KEYS.has(k) ? [{ key: k.toLowerCase(), from: v[0] }] : []))
  // Without a negative input such a node gives its positive conditioning on both outputs.
  const other = side === 'positive' ? 'negative' : links.some((l) => l.key.startsWith('negative')) ? 'positive' : null
  const mine = other ? links.filter((l) => !l.key.startsWith(other)) : links
  const main = mine.filter((l) => l.key === side)
  const cond = wide ? [] : main.length > 0 ? main : mine.filter((l) => COND_KEY.test(l.key))
  return (cond.length > 0 ? cond : mine).map((l) => l.from)
}

/**
 * Breadth-first walk backward from `startId` for the first encoder-like node: one with a prompt input (TEXT_KEYS) that is a
 * string or a link. The negative walk does not pass through ConditioningZeroOut.
 */
function findEncoder(nodes: Nodes, startId: string, side: 'positive' | 'negative', wide = false): { id: string; input: string } | null {
  const seen = new Set<string>()
  let queue = [startId]
  while (queue.length > 0) {
    const next: string[] = []
    for (const id of queue) {
      if (seen.has(id) || !nodes[id]) continue
      seen.add(id)
      if (side === 'negative' && nodes[id].class_type === 'ConditioningZeroOut') continue
      for (const key of TEXT_KEYS) {
        const v = nodes[id].inputs[key]
        if (typeof v === 'string' || isLink(v)) return { id, input: key }
      }
      next.push(...walkInputs(nodes[id], side, wide))
    }
    queue = next
  }
  return null
}

/** The literal of a primitive string node (PrimitiveString*, or a node whose only input is a string value), else null. */
function primitiveString(n: Node | undefined): string | null {
  if (!n) return null
  const v = n.inputs.value
  if (typeof v !== 'string') return null
  if (/^PrimitiveString/.test(n.class_type)) return v
  const keys = Object.keys(n.inputs)
  return keys.length === 1 && keys[0] === 'value' ? v : null
}

/** Follows a linked seed (or steps, with those `keys`) to the node that holds the literal number. */
function resolveNumber(nodes: Nodes, id: string, seen: Set<string>, keys = SEED_KEYS): { id: string; input: string } | null {
  if (seen.has(id) || !nodes[id]) return null
  seen.add(id)
  for (const key of [...keys, 'value']) {
    const v = nodes[id].inputs[key]
    if (typeof v === 'number') return { id, input: key }
    if (isLink(v) && key !== 'value') {
      const r = resolveNumber(nodes, v[0], seen, keys)
      if (r) return r
    }
  }
  return null
}

export function inspectTemplate(json: unknown, path: string): GridTemplateInfo {
  const info: GridTemplateInfo = {
    path,
    name: fileName(path),
    error: null,
    warnings: [],
    modelLoader: null,
    promptInput: null,
    seedInputs: [],
    imageOutputs: [],
    defaultPrompt: null
  }
  const fail = (msg: string): GridTemplateInfo => {
    info.error = msg
    return info
  }

  if (isRecord(json) && Array.isArray(json.nodes) && 'links' in json) return fail(UI_FORMAT_ERROR)
  const nodes = parseNodes(json)
  if (!nodes) {
    return fail(
      'This file is not a ComfyUI workflow in API format. In ComfyUI use Workflow > Export (API) and pick that file.'
    )
  }
  const ids = Object.keys(nodes)

  let allOutputs = ids.filter((id) => IMAGE_OUTPUT_CLASSES.includes(nodes[id].class_type))
  const video = allOutputs.length === 0
  if (video) allOutputs = ids.filter((id) => VIDEO_OUTPUT_CLASSES.includes(nodes[id].class_type) && framesLink(nodes, id) !== null)
  if (allOutputs.length === 0) {
    return fail(
      'The workflow has no image or video output (SaveImage, PreviewImage, SaveVideo, SaveWEBM, SaveAnimatedWEBP or VHS_VideoCombine), so there is nothing to show.'
    )
  }

  // Model loader: the one whose MODEL output feeds a sampler. Other loaders (a side branch) are ignored.
  const loaders = ids.filter((id) => LOADER_CLASSES.includes(nodes[id].class_type))
  if (loaders.length === 0) {
    const others = [
      ...new Set(
        ids
          .map((id) => nodes[id].class_type)
          .filter((c) => /loader/i.test(c) && !LOADER_CLASSES.includes(c) && !/lora|vae|clip|controlnet|upscale/i.test(c))
      )
    ]
    let msg = 'The workflow has no UNETLoader or CheckpointLoaderSimple node. Only those two model loaders are supported.'
    if (others.length > 0) msg += ` Found ${others.join(', ')}, which is not supported.`
    return fail(msg)
  }
  let loaderId = loaders[0]
  if (loaders.length > 1) {
    const feeding = loaders.filter((id) => {
      const d = [...downstreamOfModel(nodes, id)]
      return modelReachesSampler(nodes, id) && d.some((x) => allOutputs.includes(x))
    })
    if (feeding.length !== 1) {
      return fail(
        `The workflow has ${loaders.length} model loaders (${loaders.map((id) => `${nodes[id].class_type} ${id}`).join(', ')}) and the app cannot tell which one feeds the sampler. Remove the extra loaders from the template.`
      )
    }
    loaderId = feeding[0]
    for (const id of loaders) {
      if (id !== loaderId) {
        info.warnings.push(`The template also has ${nodes[id].class_type} ${id}, which does not feed the sampler and is ignored.`)
      }
    }
  }
  info.modelLoader = { id: loaderId, classType: nodes[loaderId].class_type }

  // One image output: downstream of the model, SaveImage first, then the lowest id.
  const fed = downstreamOfModel(nodes, loaderId)
  const candidates = allOutputs.filter((id) => fed.has(id))
  if (candidates.length === 0) {
    return fail('No image or video output is fed by the model loader, so there is nothing to show.')
  }
  candidates.sort((a, b) => {
    const sa = nodes[a].class_type === 'SaveImage' ? 0 : 1
    const sb = nodes[b].class_type === 'SaveImage' ? 0 : 1
    return sa !== sb ? sa - sb : compareIds(a, b)
  })
  const primary = candidates[0]
  info.imageOutputs = [primary]
  if (allOutputs.length > 1) {
    info.warnings.push(`Only ${primary} (${nodes[primary].class_type}) is rendered; other outputs are left out.`)
  }
  if (video) {
    info.warnings.push(
      `A video workflow: a grid cell shows the first frame of ${primary} (${nodes[primary].class_type}).`
    )
    const clip = clipOf(nodes, primary)
    if (clip) info.clip = clip
  }

  // Positive prompt: the encoder reached backward from the first sampler that feeds the primary output.
  const up = upstream(nodes, [primary])
  // Only samplers on the path from the chosen loader to the primary output count.
  const onPath = ids.filter((id) => samplerEntryLink(nodes[id]) !== null && up.has(id) && fed.has(id))
  const search = (wide: boolean): Array<{ id: string; link: Link; found: { id: string; input: string } }> =>
    onPath.flatMap((id) => {
      const link = samplerEntryLink(nodes[id]) as Link
      const found = findEncoder(nodes, link[0], 'positive', wide)
      return found ? [{ id, link, found }] : []
    })
  let hits = search(false)
  if (hits.length === 0) hits = search(true)
  if (hits.length === 0) {
    return fail('The app could not find the positive prompt: no sampler leads back to a text prompt node.')
  }
  const keyOf = (h: { found: { id: string; input: string } }): string => `${h.found.id}|${h.found.input}`
  let chosen = hits[0]
  if (new Set(hits.map(keyOf)).size > 1) {
    // Several passes with different prompts: the first pass (no other sampler of the path feeds it) decides.
    const firsts = hits.filter((h) => !hits.some((o) => o.id !== h.id && upstream(nodes, [h.id]).has(o.id)))
    if (firsts.length === 0 || new Set(firsts.map(keyOf)).size !== 1) {
      return fail('The workflow has several samplers with different prompts and the app cannot tell which one the grid should change.')
    }
    chosen = firsts[0]
  }
  const samplerId = chosen.id
  const entry = chosen.link
  info.promptInput = { id: chosen.found.id, input: chosen.found.input, classType: nodes[chosen.found.id].class_type }
  const promptValue = nodes[info.promptInput.id].inputs[info.promptInput.input]
  if (typeof promptValue === 'string') {
    info.defaultPrompt = promptValue
  } else if (isLink(promptValue)) {
    const src = nodes[promptValue[0]]
    const lit = primitiveString(src)
    if (lit !== null) info.defaultPrompt = lit
    else {
      info.warnings.push(`The prompt comes from ${src ? src.class_type : 'another node'}; the grid replaces it with your prompts.`)
    }
  }

  // Seeds: only those that still run once the prompt link is cut and the unused branches are dropped.
  const live = upstream(nodes, [primary], {
    id: info.promptInput.id,
    inputs: promptInputNames(nodes[info.promptInput.id], info.promptInput.input)
  })
  const seen = new Set<string>()
  const computed: Array<{ id: string; input: string; from: string }> = []
  for (const id of ids) {
    if (!live.has(id)) continue
    for (const key of SEED_KEYS) {
      const v = nodes[id].inputs[key]
      const hit = typeof v === 'number' ? { id, input: key } : isLink(v) ? resolveNumber(nodes, v[0], new Set()) : null
      if (hit && !seen.has(`${hit.id}\u0000${hit.input}`)) {
        seen.add(`${hit.id}\u0000${hit.input}`)
        info.seedInputs.push(hit)
      }
      if (!hit && isLink(v)) computed.push({ id, input: key, from: v[0] })
    }
  }
  // A seed computed by another node: the seed replaces the link, unless the result already follows a seed set above.
  const direct = info.seedInputs.map((s) => s.id)
  for (const c of computed) {
    const feeds = upstream(nodes, [c.from])
    if (!direct.some((id) => feeds.has(id))) info.seedInputs.push({ id: c.id, input: c.input })
  }

  // Warnings
  if (ids.some((id) => live.has(id) && /lora/i.test(nodes[id].class_type))) {
    info.warnings.push('The template has its own LoRA loaders. They run after the merge and are applied on top of it.')
  }
  const neg = nodes[samplerId].inputs.negative
  if (isLink(neg) && !(neg[0] === entry[0] && neg[1] !== entry[1])) {
    const negFound = findEncoder(nodes, neg[0], 'negative')
    if (negFound && negFound.id === info.promptInput.id && negFound.input === info.promptInput.input) {
      info.warnings.push('The negative prompt uses the same text node as the positive prompt, so changing the prompt changes both.')
    }
  }
  if (info.modelLoader.classType === 'CheckpointLoaderSimple') {
    info.warnings.push('The template loads a checkpoint, so only checkpoint merges fit it.')
  } else {
    info.warnings.push('The template loads a diffusion model (UNETLoader), so only diffusion-model merges fit it.')
  }
  return info
}

export function checkTemplateForRecipe(info: GridTemplateInfo, recipe: MergeRecipe): string | null {
  if (info.error) return info.error
  if (!info.modelLoader) return 'The template has no model loader.'
  const wantClass = recipe.kind === 'checkpoint' ? 'CheckpointLoaderSimple' : 'UNETLoader'
  if (info.modelLoader.classType !== wantClass) {
    return recipe.kind === 'checkpoint'
      ? 'The template loads a diffusion model (UNETLoader), but this merge makes a checkpoint. Use a template with a Load Checkpoint node.'
      : 'The template loads a checkpoint (CheckpointLoaderSimple), but this merge makes a diffusion model. Use a template with a Load Diffusion Model node.'
  }
  return null
}

/**
 * One grid cell's prompt: the template with its model loader replaced by the merge, the prompt and seeds set, the
 * primary output turned into a PreviewImage, and every node that does not feed that output removed.
 * `recipe` has the cell's value applied. `clip`: also save the frames as a clip. That only adds nodes, so the image is made
 * the same way with and without it.
 */
export function buildGridPrompt(
  template: Record<string, unknown>,
  info: GridTemplateInfo,
  recipe: MergeRecipe,
  prompt: string,
  seed: number,
  clip?: ClipNodes
): Record<string, unknown> {
  const problem = checkTemplateForRecipe(info, recipe)
  if (problem) throw new Error(problem)
  const loader = info.modelLoader as { id: string; classType: string }
  const out = JSON.parse(JSON.stringify(template)) as Nodes
  if (!out[loader.id]) throw new Error(`The template has no node ${loader.id}; load the template again.`)
  delete out[loader.id]

  let prefix = 'mm'
  while (Object.keys(out).some((k) => k.startsWith(prefix)) || loader.id.startsWith(prefix)) prefix += '_'
  const sub = buildMergeModelSubgraph(recipe, prefix)

  const replacement = (index: number): Link => {
    if (index === 0) return sub.model
    if (index === 1 && sub.clip) return sub.clip
    if (index === 2 && sub.vae) return sub.vae
    throw new Error(`A node in the template reads output ${index} of the model loader, which a ${recipe.kind} merge does not provide.`)
  }
  for (const n of Object.values(out)) {
    for (const [k, v] of Object.entries(n.inputs)) {
      if (isLink(v) && v[0] === loader.id) n.inputs[k] = [...replacement(v[1])]
    }
  }

  return finishCellPrompt(out, sub.nodes as Nodes, info, prompt, seed, clip)
}

/** Sets the prompt and seeds, turns the primary output into a PreviewImage and prunes what does not feed it. */
function finishCellPrompt(out: Nodes, extra: Nodes, info: GridTemplateInfo, prompt: string, seed: number, clip?: ClipNodes): Record<string, unknown> {
  if (info.promptInput) {
    const n = out[info.promptInput.id]
    if (!n) throw new Error(`The template has no node ${info.promptInput.id}; load the template again.`)
    for (const key of promptInputNames(n, info.promptInput.input)) n.inputs[key] = prompt
  }
  for (const s of info.seedInputs) if (out[s.id]) out[s.id].inputs[s.input] = seed

  const primary = info.imageOutputs[0]
  if (!primary || !out[primary]) throw new Error('The template has no image output; load the template again.')
  toPreview(out, primary)

  const all: Nodes = { ...out, ...extra }
  const ends = clip && info.clip ? [primary, addClipNodes(all, info.clip, clip)] : [primary]
  const keep = upstream(all, ends)
  const result: Record<string, unknown> = {}
  for (const [id, n] of Object.entries(all)) if (keep.has(id)) result[id] = n
  return result
}

/** Why the template cannot take a diffusion-model file per column (Model file sweep), or null. */
export function checkTemplateForModelFile(info: GridTemplateInfo): string | null {
  if (info.error) return info.error
  if (!info.modelLoader) return 'The template has no model loader.'
  if (info.modelLoader.classType !== 'UNETLoader') {
    return 'The template loads a checkpoint (CheckpointLoaderSimple), which cannot take a diffusion-model file. Use a template with a Load Diffusion Model (UNETLoader) node.'
  }
  return null
}

/**
 * One cell of a Model file sweep: the template as it is, with its own UNETLoader pointed at `modelName` (relative to
 * diffusion_models, spelled as the server lists it; weight_dtype and everything else stay). No merge graph; the template's LoRA loaders
 * stay as they are.
 */
export function buildModelFilePrompt(
  template: Record<string, unknown>,
  info: GridTemplateInfo,
  modelName: string,
  prompt: string,
  seed: number,
  clip?: ClipNodes
): Record<string, unknown> {
  const problem = checkTemplateForModelFile(info)
  if (problem) throw new Error(problem)
  const loader = info.modelLoader as { id: string; classType: string }
  const out = JSON.parse(JSON.stringify(template)) as Nodes
  if (!out[loader.id]) throw new Error(`The template has no node ${loader.id}; load the template again.`)
  out[loader.id].inputs.unet_name = modelName
  return finishCellPrompt(out, {}, info, prompt, seed, clip)
}

/**
 * The workflow a measurement calibrates with: the template cut down to what its primary image output needs. The model
 * loader stays as it is (mqo swaps the file name), the prompt input (also when it came from another node, e.g. an LLM
 * or vision node) is set to the literal `prompt`, the primary output becomes a PreviewImage and everything that does
 * not feed it is removed. mqo sets seeds and steps per run, but only where they are literal numbers, so linked ones
 * become literals here.
 */
export function buildMeasureWorkflow(template: Record<string, unknown>, info: GridTemplateInfo, prompt: string): Record<string, unknown> {
  if (info.error) throw new Error(info.error)
  if (!info.modelLoader) throw new Error('The workflow has no model loader.')
  if (info.modelLoader.classType !== 'UNETLoader') {
    throw new Error('A diffusion-model workflow with Load Diffusion Model (UNETLoader) is needed; this one loads a checkpoint.')
  }
  const out = JSON.parse(JSON.stringify(template)) as Nodes
  if (!out[info.modelLoader.id]) throw new Error(`The workflow has no node ${info.modelLoader.id}; load the workflow again.`)
  if (!info.promptInput) throw new Error('The workflow has no prompt input.')
  const p = out[info.promptInput.id]
  if (!p) throw new Error(`The workflow has no node ${info.promptInput.id}; load the workflow again.`)
  for (const key of promptInputNames(p, info.promptInput.input)) p.inputs[key] = prompt
  const primary = info.imageOutputs[0]
  if (!primary || !out[primary]) throw new Error('The workflow has no image output; load the workflow again.')
  toPreview(out, primary)
  bypassDeviceNodes(out)
  literalSeedsAndSteps(out)
  const keep = upstream(out, [primary])
  const result: Record<string, unknown> = {}
  for (const [id, n] of Object.entries(out)) if (keep.has(id)) result[id] = n
  return result
}
