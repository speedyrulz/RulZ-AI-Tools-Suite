import { beforeEach, describe, expect, it } from 'vitest'
import { Player, timeOfFrame, type VideoLike } from '@renderer/lib/player'

class Video implements VideoLike {
  private at = 0
  seeking = false
  readyState = 1
  muted = false
  paused = true
  refuses = false
  searches: number[] = []
  private readonly on = new Map<string, Set<() => void>>()
  private shown: ((now: number, f: { mediaTime: number }) => void) | null = null
  get currentTime(): number {
    return this.at
  }
  set currentTime(t: number) {
    this.at = t
    this.searches.push(t)
    this.seeking = true
  }
  found(): void {
    this.seeking = false
    this.tell('seeked')
  }
  tell(type: string): void {
    this.on.get(type)?.forEach((l) => l())
  }
  play(): Promise<void> {
    if (this.refuses) return Promise.reject(new Error('no'))
    this.paused = false
    return Promise.resolve()
  }
  pause(): void {
    this.paused = true
    this.tell('pause')
  }
  addEventListener(type: string, l: () => void): void {
    this.on.set(type, (this.on.get(type) ?? new Set()).add(l))
  }
  removeEventListener(type: string, l: () => void): void {
    this.on.get(type)?.delete(l)
  }
  requestVideoFrameCallback(l: (now: number, f: { mediaTime: number }) => void): number {
    this.shown = l
    return 1
  }
  cancelVideoFrameCallback(): void {
    this.shown = null
  }
  /** The screen shows this frame. */
  show(mediaTime: number): void {
    const l = this.shown
    this.shown = null
    l?.(0, { mediaTime })
  }
  listeners(): number {
    return [...this.on.values()].reduce((n, s) => n + s.size, 0)
  }
}

let video: Video
let player: Player
beforeEach(() => {
  video = new Video()
  player = new Player()
  player.open(144, 24)
  player.attach(video)
  video.found()
  video.searches = []
})

describe('the frame on the stage', () => {
  it('asks for the middle of a frame, which no rounding turns into the one beside it', () => {
    for (const fps of [23.976, 24, 25, 29.97, 30, 60]) for (const f of [0, 1, 77, 1001]) expect(Math.floor(timeOfFrame(f, fps) * fps)).toBe(f)
    player.seek(72)
    expect(video.searches).toEqual([72.5 / 24])
    expect(player.getState().frame).toBe(72)
  })
  it('steps and stays inside the video', () => {
    player.step(1)
    player.step(10)
    expect(player.getState().frame).toBe(11)
    player.step(-50)
    expect(player.getState().frame).toBe(0)
    player.seek(9999)
    expect(player.getState().frame).toBe(143)
  })
  it('keeps only the newest wish while the video looks for a frame', () => {
    for (let f = 1; f <= 30; f++) player.seek(f)
    expect(video.searches).toHaveLength(1)
    expect(player.getState().frame).toBe(30)
    video.found()
    expect(video.searches).toEqual([1.5 / 24, 30.5 / 24])
  })
  it('follows the picture that is really shown while it plays', () => {
    player.play()
    video.show(10 / 24)
    expect(player.getState().frame).toBe(10)
    video.show(10.98 / 24)
    expect(player.getState().frame).toBe(11)
  })
  it('stops on the frame that was shown last', () => {
    player.play()
    video.show(33 / 24)
    player.pause()
    expect(video.paused).toBe(true)
    expect(player.getState()).toMatchObject({ frame: 33, playing: false })
    expect(video.searches.at(-1)).toBe(33.5 / 24)
  })
  it('starts again from the front when it is at the end', () => {
    player.play()
    video.tell('ended')
    expect(player.getState()).toMatchObject({ frame: 143, playing: false })
    player.play()
    expect(player.getState()).toMatchObject({ frame: 0, playing: true })
  })
  it('notices when the system stops the video', () => {
    player.play()
    video.pause()
    expect(player.getState().playing).toBe(false)
  })
  it('goes back to "stopped" when the video cannot play', async () => {
    video.refuses = true
    player.play()
    await Promise.resolve()
    await Promise.resolve()
    expect(player.getState().playing).toBe(false)
  })
  it('shows the same frame again in a new video element', () => {
    player.seek(50)
    const other = new Video()
    player.attach(other)
    expect(other.searches).toEqual([50.5 / 24])
    expect(video.listeners()).toBe(0)
  })
  it('starts at the front with another file', () => {
    player.seek(50)
    player.open(20, 30)
    expect(player.getState().frame).toBe(0)
    player.seek(100)
    expect(player.getState().frame).toBe(19)
  })
  it('knows that the picture can start after the sound', () => {
    player.open(300, 30, 0.8)
    player.seek(30)
    expect(video.searches.at(-1)).toBeCloseTo(0.8 + 30.5 / 30)
    video.found()
    player.play()
    video.show(0.8 + 45 / 30)
    expect(player.getState().frame).toBe(45)
    video.show(0.2) // still black
    expect(player.getState().frame).toBe(0)
  })
  it('stays inside when the frames of the file are counted anew', () => {
    player.seek(140)
    player.resize(144, 24)
    expect(player.getState().frame).toBe(140)
    player.resize(130, 24)
    expect(player.getState().frame).toBe(129)
    player.seek(9999)
    expect(player.getState().frame).toBe(129)
  })
  it('keeps the picture on the stage when its frames got other numbers', () => {
    player.seek(60) // shown from 2.5 s on
    video.found()
    player.resize(180, 30, 0.1)
    expect(player.getState().frame).toBe(72)
    expect(video.searches.at(-1)).toBeCloseTo(0.1 + 72.5 / 30)
    const searches = video.searches.length
    video.found()
    player.resize(180, 30, 0.1)
    expect(video.searches).toHaveLength(searches)
    player.play()
    player.resize(144, 24)
    expect(player.getState()).toMatchObject({ frame: 60, playing: true })
    video.show(3)
    expect(player.getState().frame).toBe(72)
  })
  it('keeps the sound off for the next video', () => {
    player.setMuted(true)
    const other = new Video()
    player.attach(other)
    expect(other.muted).toBe(true)
  })
  it('tells its listeners only what changed', () => {
    let told = 0
    player.subscribe(() => told++)
    player.seek(5)
    player.seek(5)
    expect(told).toBe(1)
  })
})
