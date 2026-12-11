import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  cleanGpuName,
  describePromptError,
  normalizeServerUrl,
  parseBinaryFrame,
  parseHistoryEntry,
  parseQueue,
  parseSocketMessage,
  parseSystemStats
} from '../src/main/comfy/parse'

const fixture = (name: string): Record<string, unknown> =>
  JSON.parse(readFileSync(join(__dirname, 'fixtures', 'comfy', name), 'utf8')) as Record<string, unknown>

function frame(type: number, ...parts: (Buffer | Uint8Array | number[])[]): Uint8Array {
  const head = Buffer.alloc(4)
  head.writeUInt32BE(type, 0)
  return Buffer.concat([head, ...parts.map((p) => Buffer.from(p))])
}
const be32 = (n: number): Buffer => {
  const b = Buffer.alloc(4)
  b.writeUInt32BE(n, 0)
  return b
}
const PNG = [0x89, 0x50, 0x4e, 0x47, 1, 2, 3]
const JPEG = [0xff, 0xd8, 0xff, 1, 2, 3]

describe('normalizeServerUrl', () => {
  it('adds a scheme and drops path and slash', () => {
    expect(normalizeServerUrl('localhost:8188')).toBe('http://localhost:8188')
    expect(normalizeServerUrl('http://10.0.0.5:8188/')).toBe('http://10.0.0.5:8188')
    expect(() => normalizeServerUrl('ftp://x')).toThrow()
    expect(() => normalizeServerUrl(' ')).toThrow()
  })
})

describe('system stats', () => {
  it('reads RAM, VRAM, GPU name and version', () => {
    const s = parseSystemStats({
      system: { comfyui_version: '0.48.0', ram_total: 80 * 1024 ** 3, ram_free: 40 * 1024 ** 3, argv: ['main.py', 1] },
      devices: [{ name: 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync', vram_total: 16 * 1024 ** 3, vram_free: 8 * 1024 ** 3 }]
    })
    expect(s).toMatchObject({ comfyVersion: '0.48.0', ramTotalGiB: 80, ramFreeGiB: 40, gpuName: 'RTX 5060 Ti', vramTotalMiB: 16384, vramFreeMiB: 8192 })
    expect(s.argv).toEqual(['main.py'])
  })
  it('tolerates missing fields', () => {
    const st = parseSystemStats(null)
    expect(st).toMatchObject({ comfyVersion: '', argv: [] })
    // unknown RAM is unknown, never 0 (0 free would read as "full", 0 total as a tiny machine)
    expect(Number.isNaN(st.ramFreeGiB)).toBe(true)
    expect(Number.isNaN(st.ramTotalGiB)).toBe(true)
    expect(parseSystemStats({ system: { ram_free: 0 } }).ramFreeGiB).toBe(0)
  })
  it('cleans GPU names', () => {
    expect(cleanGpuName('cuda:1 NVIDIA GeForce RTX 4060 Ti : cudaMallocAsync')).toBe('RTX 4060 Ti')
    expect(cleanGpuName('cpu')).toBe('cpu')
  })
})

describe('queue', () => {
  it('reads prompt ids and client ids', () => {
    const q = parseQueue({
      queue_running: [[1, 'a', {}, { client_id: 'c1' }, []]],
      queue_pending: [[2, 'b', {}, {}, []], 'junk']
    })
    expect(q.running).toEqual([{ promptId: 'a', clientId: 'c1' }])
    expect(q.pending).toEqual([{ promptId: 'b' }])
  })
})

describe('history', () => {
  it('lists images, a gifs-list video, a videos-list video, an animated image and temp files', () => {
    const h = parseHistoryEntry('p-video-1', fixture('history-video.json')['p-video-1'])
    expect(h.status).toBe('success')
    expect(h.execStartMs).toBe(1000)
    expect(h.execEndMs).toBe(6500)
    expect(h.outputs['7']).toEqual([{ filename: 'clip_00001_.png', subfolder: 'Test Folder', type: 'output', kind: 'image' }])
    expect(h.outputs['8'][0].kind).toBe('video')
    expect(h.outputs['9'][0]).toMatchObject({ kind: 'video', subfolder: '' })
    expect(h.outputs['10'][0].kind).toBe('animated')
    expect(h.outputs['11'][0].type).toBe('temp')
    expect(h.outputs['12']).toBeUndefined()
  })
  it('reads an error with its node type', () => {
    const h = parseHistoryEntry('p-err-1', fixture('history-error.json')['p-err-1'])
    expect(h.status).toBe('error')
    expect(h.error).toBe('KSampler: Out of memory')
    expect(h.execEndMs).toBe(2500)
  })
  it('calls an unfinished entry running and an empty one unknown', () => {
    expect(parseHistoryEntry('x', { status: { completed: false, messages: [] } }).status).toBe('running')
    expect(parseHistoryEntry('x', {}).status).toBe('unknown')
  })
  it('turns an interruption into an error', () => {
    const h = parseHistoryEntry('x', { status: { status_str: 'error', messages: [['execution_interrupted', { timestamp: 5 }]] } })
    expect(h).toMatchObject({ status: 'error', error: 'Interrupted' })
  })
})

describe('socket messages', () => {
  const msg = (type: string, data: unknown): string => JSON.stringify({ type, data })
  it('maps the types Studio uses', () => {
    expect(parseSocketMessage(msg('execution_start', { prompt_id: 'p' }))).toEqual({ type: 'execution_start', promptId: 'p' })
    expect(parseSocketMessage(msg('executing', { prompt_id: 'p', node: '4' }))).toEqual({ type: 'executing', promptId: 'p', node: '4' })
    expect(parseSocketMessage(msg('executing', { prompt_id: 'p', node: null }))).toEqual({ type: 'executing', promptId: 'p', node: null })
    expect(parseSocketMessage(msg('progress', { prompt_id: 'p', node: '4', value: 2, max: 8 }))).toEqual({
      type: 'progress', promptId: 'p', node: '4', value: 2, max: 8
    })
    expect(parseSocketMessage(msg('executed', { prompt_id: 'p', node: '9', output: {} }))).toEqual({ type: 'executed', promptId: 'p', node: '9' })
    expect(parseSocketMessage(msg('execution_success', { prompt_id: 'p' }))).toEqual({ type: 'execution_success', promptId: 'p' })
    expect(parseSocketMessage(msg('execution_error', { prompt_id: 'p', node_id: '5', node_type: 'KSampler', exception_message: ' boom ' }))).toEqual({
      type: 'execution_error', promptId: 'p', message: 'boom', nodeId: '5', nodeType: 'KSampler'
    })
    expect(parseSocketMessage(msg('execution_interrupted', { prompt_id: 'p' }))).toEqual({ type: 'execution_interrupted', promptId: 'p' })
    expect(parseSocketMessage(msg('execution_cached', { prompt_id: 'p', nodes: ['1', 2] }))).toEqual({
      type: 'execution_cached', promptId: 'p', nodes: ['1', '2']
    })
    expect(parseSocketMessage(msg('status', { status: { exec_info: { queue_remaining: 3 } } }))).toEqual({ type: 'status', queueRemaining: 3 })
  })
  it('ignores unknown types and junk', () => {
    expect(parseSocketMessage(msg('crystools.monitor', { cpu_utilization: 3 }))).toBeNull()
    expect(parseSocketMessage(msg('progress_state', { prompt_id: 'p', nodes: {} }))).toBeNull()
    expect(parseSocketMessage('not json')).toBeNull()
    expect(parseSocketMessage(msg('progress', { prompt_id: 'p' }))).toBeNull()
  })
})

describe('binary frames', () => {
  it('reads a type 1 PNG and JPEG preview', () => {
    const png = parseBinaryFrame(frame(1, be32(2), PNG))
    expect(png).toMatchObject({ type: 'preview', mime: 'image/png' })
    expect(png && 'bytes' in png && Array.from(png.bytes)).toEqual(PNG)
    expect(png && 'promptId' in png).toBe(false)
    expect(parseBinaryFrame(frame(1, be32(1), JPEG))).toMatchObject({ mime: 'image/jpeg' })
  })
  it('sniffs the type when the image type word is unknown', () => {
    expect(parseBinaryFrame(frame(1, be32(9), JPEG))).toMatchObject({ mime: 'image/jpeg' })
  })
  it('reads a type 4 preview with its prompt id', () => {
    const meta = Buffer.from(JSON.stringify({ prompt_id: 'pp', node_id: '3', image_type: 'image/jpeg' }))
    const ev = parseBinaryFrame(frame(4, be32(meta.length), meta, JPEG))
    expect(ev).toMatchObject({ type: 'preview', promptId: 'pp', mime: 'image/jpeg' })
    expect(ev && 'bytes' in ev && Array.from(ev.bytes)).toEqual(JPEG)
  })
  it('ignores other types, short frames and a metadata length past the end', () => {
    expect(parseBinaryFrame(frame(3, be32(0), [1, 2, 3]))).toBeNull()
    expect(parseBinaryFrame(frame(2, be32(2), PNG))).toBeNull()
    expect(parseBinaryFrame(new Uint8Array([0, 0, 0, 1]))).toBeNull()
    expect(parseBinaryFrame(frame(4, be32(9999), PNG))).toBeNull()
  })
})

describe('describePromptError', () => {
  it('lists the first node errors', () => {
    const t = describePromptError({
      error: { message: 'Prompt outputs failed validation', details: '' },
      node_errors: { '3': { class_type: 'KSampler', errors: [{ message: 'Value not in list', details: 'sampler_name: x' }] } }
    })
    expect(t).toBe('Prompt outputs failed validation. node 3 (KSampler): Value not in list sampler_name: x')
  })
})
