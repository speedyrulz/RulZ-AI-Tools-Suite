import { describe, expect, it } from 'vitest'
import { correction, FAR, NEAR, PairPlayer, type ClipElement } from '@renderer/lib/sync'

/** A video without pictures: its clock runs when `run` is called, and a search takes until `found`. */
class Clip implements ClipElement {
  private at = 0
  paused = true
  seeking = false
  readyState = 4
  muted = false
  playbackRate = 1
  searches = 0
  constructor(readonly duration: number, private readonly instant = true) {}
  get currentTime(): number {
    return this.at
  }
  set currentTime(t: number) {
    this.at = Math.min(t, this.duration)
    this.searches++
    this.seeking = !this.instant
  }
  found(): void {
    this.seeking = false
  }
  get ended(): boolean {
    return this.at >= this.duration
  }
  play(): Promise<void> {
    this.paused = false
    return Promise.resolve()
  }
  pause(): void {
    this.paused = true
  }
  run(seconds: number, drift = 1): void {
    if (this.paused || this.seeking) return
    this.at = Math.min(this.duration, this.at + seconds * this.playbackRate * drift)
    if (this.ended) this.paused = true
  }
}

describe('keeping the two videos in step', () => {
  it('leaves small differences, runs after larger ones and jumps over the largest', () => {
    expect(correction(1, 1 - NEAR + 0.001)).toEqual({ jump: null, rate: 1 })
    const behind = correction(1, 0.95)
    const ahead = correction(1, 1.05)
    expect(behind.jump).toBeNull()
    expect(behind.rate).toBeGreaterThan(1)
    expect(ahead.rate).toBeLessThan(1)
    expect(correction(5, 5 - FAR - 0.01)).toEqual({ jump: 5, rate: 1 })
  })
  it('stays within a frame although one clock runs faster', () => {
    const lead = new Clip(20)
    const follow = new Clip(20)
    const pair = new PairPlayer()
    pair.use(lead, follow)
    pair.play()
    for (let i = 0; i < 600; i++) {
      pair.tick()
      lead.run(1 / 60)
      follow.run(1 / 60, 0.97)
      if (i > 60) expect(Math.abs(lead.currentTime - follow.currentTime)).toBeLessThan(1 / 24)
    }
    expect(follow.searches).toBe(0)
  })
  it('starts both only when both have a picture', () => {
    const lead = new Clip(5)
    const follow = new Clip(5)
    follow.readyState = 1
    const pair = new PairPlayer()
    pair.use(lead, follow)
    pair.play()
    pair.tick()
    expect(lead.paused).toBe(true)
    follow.readyState = 4
    pair.tick()
    expect([lead.paused, follow.paused]).toEqual([false, false])
  })
  it('stops both on the same place', () => {
    const lead = new Clip(5)
    const follow = new Clip(5)
    const pair = new PairPlayer()
    pair.use(lead, follow)
    pair.play()
    pair.tick()
    lead.run(1)
    follow.run(0.98)
    pair.pause()
    expect(follow.currentTime).toBe(lead.currentTime)
    expect([lead.paused, follow.paused, follow.playbackRate]).toEqual([true, true, 1])
  })
  it('plays on when the original is shorter, and stops at the end of the result', () => {
    const lead = new Clip(2)
    const follow = new Clip(1)
    const pair = new PairPlayer()
    pair.use(lead, follow)
    pair.play()
    for (let i = 0; i < 90; i++) {
      pair.tick()
      lead.run(1 / 60)
      follow.run(1 / 60)
    }
    expect(pair.playing).toBe(true)
    expect(follow.paused).toBe(true)
    for (let i = 0; i < 60; i++) {
      pair.tick()
      lead.run(1 / 60)
    }
    expect(pair.playing).toBe(false)
    pair.play()
    expect(pair.time).toBe(0)
  })
  it('takes the sound from the result only', () => {
    const lead = new Clip(2)
    const follow = new Clip(2)
    const pair = new PairPlayer()
    pair.use(lead, follow)
    expect([lead.muted, follow.muted]).toEqual([false, true])
    pair.setMuted(true)
    expect([lead.muted, follow.muted]).toEqual([true, true])
  })
})

describe('looking for a place', () => {
  it('keeps only the newest wish while a search runs', () => {
    const lead = new Clip(10, false)
    const follow = new Clip(10, false)
    const pair = new PairPlayer()
    pair.use(lead, follow)
    for (let i = 1; i <= 50; i++) pair.seek(i / 10)
    expect(lead.searches).toBe(1)
    expect(pair.time).toBe(5)
    lead.found()
    pair.tick()
    expect(lead.searches).toBe(1)
    follow.found()
    pair.tick()
    expect([lead.currentTime, follow.currentTime]).toEqual([5, 5])
    expect(lead.searches).toBe(2)
  })
  it('steps by whole frames, forward and back', () => {
    const lead = new Clip(10)
    const pair = new PairPlayer(1 / 25)
    pair.use(lead, null)
    const frame = (): number => Math.floor(lead.currentTime * 25)
    pair.step(1)
    expect(frame()).toBe(1)
    for (let i = 0; i < 40; i++) pair.step(1)
    expect(frame()).toBe(41)
    pair.step(-10)
    expect(frame()).toBe(31)
    pair.step(-100)
    expect(frame()).toBe(0)
    pair.step(9999)
    expect(frame()).toBe(249)
  })
  it('measures the frames while it plays, and steps on from the one that is shown', () => {
    const lead = new Clip(100)
    const pair = new PairPlayer()
    pair.use(lead, null)
    pair.seek(60)
    pair.play()
    pair.tick()
    // 30 frames a second, written in whole milliseconds, and one frame that was not shown.
    for (const t of [60, 60.067, 60.1, 60.133]) {
      lead.run(1 / 30)
      pair.seen(t)
    }
    lead.run(0.02)
    pair.pause()
    expect(lead.currentTime).toBeCloseTo(60.133 + 1 / 60, 2)
    pair.step(1)
    expect(lead.currentTime).toBeCloseTo(60.167 + 1 / 60, 2)
    pair.step(-2)
    expect(lead.currentTime).toBeCloseTo(60.1 + 1 / 60, 2)
  })
  it('does not measure across a jump', () => {
    const lead = new Clip(100)
    const pair = new PairPlayer(1 / 24)
    pair.use(lead, null)
    pair.seen(1)
    pair.seek(1.01)
    pair.seen(1.01)
    pair.step(1)
    expect(lead.currentTime).toBeCloseTo(1.01 + 1.5 / 24, 6)
  })
  it('does nothing without a video', () => {
    const pair = new PairPlayer()
    pair.play()
    pair.step(1)
    pair.tick()
    expect([pair.playing, pair.time, pair.duration]).toEqual([false, 0, 0])
  })
})
