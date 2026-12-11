// M4: the byte-range answers a <video> needs over studio-media:, and the pure video helpers.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { isVideoPath, parseRange, videoResponse, videoType } from '../src/main/media'
import {
  VIDEO_DEFAULT_FRAMES, VIDEO_MAX_FRAMES, VIDEO_MIN_FRAMES, framesToSeconds, isRtx50, isVideoFile, isVideoTask, videoFrames
} from '../src/shared/video'

describe('parseRange', () => {
  it('reads a start and an end, an open end and a suffix', () => {
    expect(parseRange('bytes=0-99', 1000)).toEqual({ start: 0, end: 99 })
    expect(parseRange('bytes=500-', 1000)).toEqual({ start: 500, end: 999 })
    expect(parseRange('bytes=-100', 1000)).toEqual({ start: 900, end: 999 })
    expect(parseRange('bytes=-5000', 1000)).toEqual({ start: 0, end: 999 })
    expect(parseRange(' Bytes = 10 - 20 ', 1000)).toEqual({ start: 10, end: 20 })
  })
  it('cuts an end past the file to the last byte', () => {
    expect(parseRange('bytes=900-5000', 1000)).toEqual({ start: 900, end: 999 })
  })
  it('refuses ranges outside the file and headers that are not byte ranges', () => {
    expect(parseRange('bytes=1000-', 1000)).toBe('unsatisfiable')
    expect(parseRange('bytes=2000-3000', 1000)).toBe('unsatisfiable')
    expect(parseRange('bytes=50-10', 1000)).toBe('unsatisfiable')
    expect(parseRange('bytes=-', 1000)).toBe('unsatisfiable')
    expect(parseRange('bytes=-0', 1000)).toBe('unsatisfiable')
    expect(parseRange('items=0-5', 1000)).toBe('unsatisfiable')
    expect(parseRange('bytes=a-b', 1000)).toBe('unsatisfiable')
    expect(parseRange('bytes=0-5', 0)).toBe('unsatisfiable')
  })
  it('sends the whole file when there is no header or several ranges', () => {
    expect(parseRange(null, 1000)).toBeNull()
    expect(parseRange('', 1000)).toBeNull()
    expect(parseRange('bytes=0-5, 10-20', 1000)).toBeNull()
  })
})

describe('videoResponse', () => {
  let dir = ''
  let file = ''
  const bytes = new Uint8Array(1000).map((_, i) => i % 251)
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), 'studio-media-'))
    file = join(dir, 'clip.mp4')
    writeFileSync(file, bytes)
  })
  afterAll(() => rmSync(dir, { recursive: true, force: true }))

  const body = async (r: Response): Promise<Uint8Array> => new Uint8Array(await r.arrayBuffer())

  it('answers a range with 206, Content-Range, the length of the part and video/mp4', async () => {
    const r = await videoResponse(file, 'bytes=100-199')
    expect(r.status).toBe(206)
    expect(r.headers.get('Content-Type')).toBe('video/mp4')
    expect(r.headers.get('Content-Range')).toBe('bytes 100-199/1000')
    expect(r.headers.get('Content-Length')).toBe('100')
    expect(r.headers.get('Accept-Ranges')).toBe('bytes')
    expect(Array.from(await body(r))).toEqual(Array.from(bytes.subarray(100, 200)))
  })

  it('answers an open range and a suffix range with the right bytes', async () => {
    const open = await videoResponse(file, 'bytes=990-')
    expect(open.status).toBe(206)
    expect(open.headers.get('Content-Range')).toBe('bytes 990-999/1000')
    expect(Array.from(await body(open))).toEqual(Array.from(bytes.subarray(990)))
    const tail = await videoResponse(file, 'bytes=-4')
    expect(tail.headers.get('Content-Range')).toBe('bytes 996-999/1000')
    expect(Array.from(await body(tail))).toEqual(Array.from(bytes.subarray(996)))
  })

  it('answers a request without a range with 200, the whole file and Accept-Ranges', async () => {
    const r = await videoResponse(file, null)
    expect(r.status).toBe(200)
    expect(r.headers.get('Content-Type')).toBe('video/mp4')
    expect(r.headers.get('Accept-Ranges')).toBe('bytes')
    expect(r.headers.get('Content-Length')).toBe('1000')
    expect(r.headers.get('Content-Range')).toBeNull()
    expect((await body(r)).length).toBe(1000)
  })

  it('answers 416 with the file size for a range past the end', async () => {
    const r = await videoResponse(file, 'bytes=5000-6000')
    expect(r.status).toBe(416)
    expect(r.headers.get('Content-Range')).toBe('bytes */1000')
  })

  it('knows the content types by extension and which paths are videos', () => {
    expect(videoType('a.mp4')).toBe('video/mp4')
    expect(videoType('A.WEBM')).toBe('video/webm')
    expect(videoType('a.bin')).toBe('video/mp4')
    expect(isVideoPath('C:\\x\\clip.MP4')).toBe(true)
    expect(isVideoPath('x.png')).toBe(false)
    expect(isVideoFile('x.webm')).toBe(true)
  })
})

describe('video frames', () => {
  const rule = (a: number): number => {
    const base = Math.max(5, Math.round(a * 24))
    const mod = (n: number, m: number): number => ((n % m) + m) % m
    return base + mod(5 - mod(base, 17), 17)
  }
  it('follows max(5, round(a*24)) + (5 - (that % 17)) % 17 with a mathematical modulo, then the limits', () => {
    for (const a of [0.2, 0.5, 1, 1.5, 2, 3, 4, 5, 6.5, 8, 10, 12.3, 15]) {
      expect(videoFrames(a), `${a} s`).toBe(Math.min(VIDEO_MAX_FRAMES, Math.max(VIDEO_MIN_FRAMES, rule(a))))
    }
  })
  it('gives the default 124 frames for 5 s, and only 17 k + 5 values', () => {
    expect(videoFrames(5)).toBe(VIDEO_DEFAULT_FRAMES)
    for (let a = 0; a <= 15; a += 0.25) {
      const f = videoFrames(a)
      expect(f).toBeGreaterThanOrEqual(VIDEO_MIN_FRAMES)
      expect(f).toBeLessThanOrEqual(VIDEO_MAX_FRAMES)
      expect((f - 5) % 17, `${a} s -> ${f}`).toBe(0)
    }
  })
  it('15 s reaches the top (362), 1 s is 39, and a bad number falls back to 5 s', () => {
    expect(videoFrames(15)).toBe(362)
    expect(videoFrames(1)).toBe(39)
    expect(videoFrames(0)).toBe(22)
    expect(videoFrames(Number.NaN)).toBe(124)
    expect(videoFrames(1000)).toBe(362)
  })
  it('frames back to seconds at 24 fps; tasks and cards', () => {
    expect(framesToSeconds(124)).toBeCloseTo(5.1667, 3)
    expect(isVideoTask('text-to-video')).toBe(true)
    expect(isVideoTask('reference-to-video')).toBe(true)
    expect(isVideoTask('text-to-image')).toBe(false)
    expect(isRtx50('RTX 5060 Ti')).toBe(true)
    expect(isRtx50('RTX 4060 Ti')).toBe(false)
    expect(isRtx50(undefined)).toBe(false)
  })
})
