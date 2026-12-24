// A ComfyUI that makes video, for the tests of "Keep video clips": it runs the graph as far as those tests look at it (frames
// from node 9, a file from SaveVideo in its real output folder) and can fail, refuse or take its time at the clip's nodes.
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { ComfyError, type ComfyEventHandlers, type HistoryEntry, type HistoryImage } from '../../src/main/comfy/client'
import type { GridClient } from '../../src/main/grid/render'
import { objectInfo, WORKFLOW } from './twoGpu'

export type Prompt = Record<string, { class_type: string; inputs: Record<string, unknown> }>

/** SaveVideo, CreateVideo and ResizeImageMaskNode as /object_info lists them, in ComfyUI 0.3.60 and in the newest version. */
export const OLD_NODES = {
  CreateVideo: { input: { required: { images: ['IMAGE', {}], fps: ['FLOAT', { default: 30, min: 1, max: 120 }] }, optional: { audio: ['AUDIO', {}] } } },
  SaveVideo: { input: { required: { video: ['VIDEO', {}], filename_prefix: ['STRING', {}], format: ['COMBO', { options: ['auto', 'mp4'] }], codec: ['COMBO', { options: ['auto', 'h264'] }] } } }
}
const choice = (options: Array<{ key: string; inputs?: unknown }>): unknown => ['COMFY_DYNAMICCOMBO_V3', { options: options.map((o) => ({ inputs: { required: {} }, ...o })) }]
const codec = choice([{ key: 'auto' }, { key: 'h264' }, { key: 'av1' }])
export const NEW_NODES = {
  CreateVideo: OLD_NODES.CreateVideo,
  SaveVideo: { input: { required: { video: ['VIDEO', {}], filename_prefix: ['STRING', {}], format: choice([{ key: 'auto', inputs: { required: { codec } } }, { key: 'mp4', inputs: { required: { codec } } }]) } } },
  ResizeImageMaskNode: { input: { required: { input: ['COMFY_MATCHTYPE_V3', {}], resize_type: choice([{ key: 'scale by multiplier' }, { key: 'scale to multiple' }]), scale_method: ['COMBO', { options: ['area'] }] } } }
}

/** The usual sweep workflow with a video at its end. */
export const VIDEO_WORKFLOW: Prompt = {
  ...(WORKFLOW as unknown as Prompt),
  '5': { class_type: 'EmptyHunyuanLatentVideo', inputs: { width: 64, height: 64, length: 17, batch_size: 1 } },
  '9': { class_type: 'VHS_VideoCombine', inputs: { images: ['8', 0], frame_rate: 16, loop_count: 0, filename_prefix: 'x', format: 'video/h264-mp4' } }
}

export const box = (type: string, body: Buffer): Buffer => {
  const head = Buffer.alloc(8)
  head.writeUInt32BE(8 + body.length)
  head.write(type, 4, 'latin1')
  return Buffer.concat([head, body])
}
/** One track of an mp4: 'vide' or 'soun'. */
export const track = (kind: string): Buffer => box('trak', Buffer.concat([box('tkhd', Buffer.alloc(12)), box('mdia', Buffer.concat([box('mdhd', Buffer.alloc(4)), box('hdlr', Buffer.from(`\0\0\0\0\0\0\0\0${kind}\0`))]))]))
/** A file with the parts of an mp4 and `text` in it, and with a sound track when asked. */
export const mp4 = (text: string, sound = false): Buffer =>
  Buffer.concat([box('ftyp', Buffer.from('isom')), box('mdat', Buffer.from(text)), box('moov', sound ? Buffer.concat([box('mvhd', Buffer.alloc(8)), track('vide'), track('soun')]) : Buffer.from('index'))])

const png = (text: string): Buffer =>
  Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.from(text), Buffer.from([0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82])])

/** The prompt saves a clip with sound. */
export const withSound = (p: Prompt): boolean => Object.values(p).some((n) => n.class_type === 'CreateVideo' && 'audio' in n.inputs)

export const clipNode = (p: Prompt): Prompt[string] | undefined => Object.values(p).find((n) => n.class_type === 'SaveVideo')

export class VideoComfy {
  info: Record<string, unknown> = { ...objectInfo(), EmptyHunyuanLatentVideo: { input: { required: {} } }, VHS_VideoCombine: { input: { required: {} } }, ...NEW_NODES }
  readonly sent: Prompt[] = []
  frames = 3
  /** What the clip's nodes do; 'late' fails before the still image is there, 'dropped' takes the prompt without them. */
  clip: 'ok' | 'fail' | 'late' | 'nothing' | 'refused' | 'dropped' = 'ok'
  /** The same for a clip with sound, when that is another matter. */
  sound: VideoComfy['clip'] | null = null
  /** What SaveVideo writes. */
  bytes: (prompt: Prompt) => Buffer = (p) => mp4(`clip of ${p['3'].inputs.text}`, withSound(p))
  /** Called with the file SaveVideo has just written. */
  onFile: (file: string) => Promise<void> | void = () => undefined
  /** Prompts wait until release(). */
  hold = false
  /** An interrupted prompt goes on saving its clip until finishEncoding(). */
  slowToStop = false
  dead = false
  /** So many of the next prompts are refused because of the image. */
  refuse = 0
  /** The image of the next prompt with a silent clip fails while it is made. */
  crash = false
  /** A clip that fails leaves a part of its file. */
  partial = false
  /** Sent and not in the history yet, as in ComfyUI: a prompt is always in one of the two. */
  private readonly running = new Set<string>()
  private readonly held = new Map<string, Prompt>()
  private readonly encoding = new Map<string, Prompt>()
  private readonly histories = new Map<string, HistoryEntry>()
  private readonly stills = new Map<string, Buffer>()
  private handlers: ComfyEventHandlers | null = null

  constructor(readonly base: string) {}

  get holding(): number {
    return this.held.size
  }

  private does(p: Prompt): VideoComfy['clip'] {
    return (withSound(p) ? this.sound : null) ?? this.clip
  }

  private async save(p: Prompt): Promise<void> {
    const prefix = clipNode(p)?.inputs.filename_prefix as string
    const file = join(this.base, 'output', ...`${prefix}_00001_.mp4`.split('/'))
    await mkdir(dirname(file), { recursive: true })
    await writeFile(file, this.bytes(p))
    await this.onFile(file)
  }

  private async run(id: string, p: Prompt): Promise<void> {
    const node = Object.entries(p).find(([, n]) => n.class_type === 'SaveVideo')?.[0]
    const names = Array.from({ length: this.frames }, (_, i) => `${id}-${i}.png`)
    // The image says which prompt made it, without the clip's nodes.
    for (const n of names) this.stills.set(n, png(JSON.stringify(Object.entries(p).filter(([k]) => !k.startsWith('clip')))))
    if (this.crash && clipNode(p) && !withSound(p)) {
      this.crash = false
      this.histories.set(id, { promptId: id, completed: false, statusStr: 'error', images: [], error: 'KSampler: out of memory' })
      this.running.delete(id)
      return this.handlers?.onError?.({ promptId: id, message: 'KSampler: out of memory', nodeId: '3' })
    }
    const does = this.does(p)
    const fails = node !== undefined && (does === 'fail' || does === 'late')
    if (node && (does === 'ok' || (does === 'fail' && this.partial))) await this.save(p)
    const images = node && does === 'late' ? [] : names.map((filename) => ({ nodeId: '9', image: { filename, subfolder: '', type: 'temp' } as HistoryImage }))
    this.histories.set(id, { promptId: id, completed: !fails, statusStr: fails ? 'error' : 'success', images, error: fails ? 'SaveVideo: no encoder' : null })
    this.running.delete(id)
    if (fails) this.handlers?.onError?.({ promptId: id, message: 'SaveVideo: no encoder', nodeId: node as string })
    else this.handlers?.onSuccess?.(id)
  }

  release(): void {
    this.hold = false
    for (const [id, p] of [...this.held]) {
      this.held.delete(id)
      void this.run(id, p)
    }
  }

  async finishEncoding(): Promise<void> {
    for (const [id, p] of [...this.encoding]) {
      await this.save(p)
      this.encoding.delete(id)
      this.running.delete(id)
    }
  }

  private check(): void {
    if (this.dead) throw new Error('gone')
  }

  readonly client = {
    objectInfo: async () => structuredClone(this.info),
    queuePrompt: async (prompt: Record<string, unknown>, _client: string, _extra: unknown, id: string) => {
      this.check()
      const p = structuredClone(prompt) as Prompt
      this.sent.push(p)
      if (this.refuse > 0 && this.refuse--) throw new ComfyError('Prompt outputs failed validation', { status: 400 })
      if (clipNode(p) && this.does(p) === 'refused') throw new ComfyError('Prompt outputs failed validation', { status: 400 })
      this.running.add(id)
      if (this.hold) this.held.set(id, p)
      else setTimeout(() => void this.run(id, p), 0)
      const node = Object.entries(p).find(([, n]) => n.class_type === 'SaveVideo')?.[0]
      return { promptId: id, number: this.sent.length, ...(node && this.does(p) === 'dropped' ? { dropped: [{ nodeId: node, message: 'node x (SaveVideo): Value not in list' }] } : {}) }
    },
    history: async (id: string) => {
      this.check()
      return this.histories.get(id) ?? null
    },
    queue: async () => {
      this.check()
      return { running: [...this.running], pending: [] }
    },
    deletePending: async () => undefined,
    interrupt: async (id?: string) => {
      const p = id ? this.held.get(id) : undefined
      if (!id || !p) return
      this.held.delete(id)
      if (this.slowToStop) this.encoding.set(id, p)
      else this.running.delete(id)
      this.handlers?.onError?.({ promptId: id, message: 'Interrupted', nodeId: null })
    },
    viewImage: async (img: HistoryImage) => this.stills.get(img.filename) as Buffer,
    openEvents: (_id: string, h: ComfyEventHandlers) => {
      this.handlers = h
      return { close: () => undefined }
    }
  } as unknown as GridClient
}
