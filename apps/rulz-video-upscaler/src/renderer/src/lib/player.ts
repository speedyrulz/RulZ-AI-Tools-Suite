// The video on the stage: which frame is shown, playing, and stepping. Its own small store, so a running video redraws the few
// parts that follow the frame and not the whole window.
import { frameIn, sameClock, type Times } from '@shared/geometry'

export interface VideoLike {
  currentTime: number
  readonly seeking: boolean
  readonly readyState: number
  muted: boolean
  play(): Promise<void>
  pause(): void
  addEventListener(type: string, listener: () => void): void
  removeEventListener(type: string, listener: () => void): void
  requestVideoFrameCallback?(callback: (now: number, frame: { mediaTime: number }) => void): number
  cancelVideoFrameCallback?(handle: number): void
}

export interface PlayerState {
  frame: number
  playing: boolean
  muted: boolean
}

/** A place inside a frame that rounding cannot turn into the one beside it. start: when the first frame is shown. */
export const timeOfFrame = (frame: number, fps: number, start = 0): number => start + (frame + 0.5) / fps

export class Player {
  private state: PlayerState = { frame: 0, playing: false, muted: false }
  private readonly listeners = new Set<() => void>()
  private video: VideoLike | null = null
  private clock: Times = { frames: 1, fps: 24, start: 0 }
  private wanted: number | null = null
  private raf = 0
  private callback = 0

  getState = (): PlayerState => this.state

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  private set(patch: Partial<PlayerState>): void {
    const next = { ...this.state, ...patch }
    if (next.frame === this.state.frame && next.playing === this.state.playing && next.muted === this.state.muted) return
    this.state = next
    this.listeners.forEach((l) => l())
  }

  /** Another source. */
  open(frames: number, fps: number, start = 0): void {
    this.stopWatching()
    this.count(frames, fps, start)
    this.wanted = null
    this.set({ frame: 0, playing: false })
  }

  /** The same source, counted anew: what a file says about its frames can be wrong. The picture on the stage stays there. */
  resize(frames: number, fps: number, start = 0): void {
    const old = this.clock
    this.count(frames, fps, start)
    if (sameClock(old, this.clock)) return
    this.set({ frame: frameIn(old, this.clock, this.state.frame) })
    if (!this.state.playing) this.go(this.state.frame)
  }

  private count(frames: number, fps: number, start: number): void {
    this.clock = { frames: Math.max(1, frames), fps: fps > 0 ? fps : 24, start }
  }

  private get frames(): number {
    return this.clock.frames
  }

  attach = (video: VideoLike | null): void => {
    if (video === this.video) return
    this.stopWatching()
    this.video?.removeEventListener('loadedmetadata', this.onLoaded)
    this.video?.removeEventListener('seeked', this.onSeeked)
    this.video?.removeEventListener('ended', this.onEnded)
    this.video?.removeEventListener('pause', this.onPaused)
    this.video = video
    if (!video) {
      this.set({ playing: false })
      return
    }
    video.muted = this.state.muted
    video.addEventListener('loadedmetadata', this.onLoaded)
    video.addEventListener('seeked', this.onSeeked)
    video.addEventListener('ended', this.onEnded)
    video.addEventListener('pause', this.onPaused)
    if (video.readyState > 0) this.onLoaded()
  }

  private onLoaded = (): void => this.go(this.state.frame)

  private onSeeked = (): void => {
    if (this.wanted !== null) this.go(this.wanted)
  }

  private onEnded = (): void => {
    this.stopWatching()
    this.set({ playing: false, frame: this.frames - 1 })
  }

  /** The system can pause a video too, for example when the PC goes to sleep. */
  private onPaused = (): void => {
    if (!this.state.playing) return
    this.stopWatching()
    this.set({ playing: false })
  }

  /** Shows a frame. While the video still looks for the last one, only the newest wish is kept. */
  private go(frame: number): void {
    const video = this.video
    if (!video || video.readyState === 0) return
    if (video.seeking) {
      this.wanted = frame
      return
    }
    this.wanted = null
    video.currentTime = timeOfFrame(frame, this.clock.fps, this.clock.start)
  }

  private clamp = (frame: number): number => Math.min(Math.max(Math.round(frame), 0), this.frames - 1)

  seek(frame: number): void {
    if (this.state.playing) this.pause()
    const to = this.clamp(frame)
    this.set({ frame: to })
    this.go(to)
  }

  step(frames: number): void {
    if (this.state.playing) this.pause()
    this.seek(this.state.frame + frames)
  }

  play(): void {
    const video = this.video
    if (!video || this.state.playing || this.frames < 2) return
    if (this.state.frame >= this.frames - 1) {
      this.set({ frame: 0 })
      this.go(0)
    }
    this.set({ playing: true })
    video.play().catch(() => {
      this.stopWatching()
      this.set({ playing: false })
    })
    this.watch()
  }

  pause(): void {
    if (!this.state.playing) return
    const video = this.video
    this.stopWatching()
    this.set({ playing: false })
    video?.pause()
    this.go(this.state.frame)
  }

  toggle(): void {
    if (this.state.playing) this.pause()
    else this.play()
  }

  setMuted(muted: boolean): void {
    if (this.video) this.video.muted = muted
    this.set({ muted })
  }

  /** Follows the frame that is really on the screen, or the video's clock where the browser cannot tell. */
  private watch(): void {
    const video = this.video
    if (!video) return
    if (video.requestVideoFrameCallback) {
      this.callback = video.requestVideoFrameCallback((_now, shown) => {
        if (!this.state.playing) return
        this.set({ frame: this.clamp((shown.mediaTime - this.clock.start) * this.clock.fps) })
        this.watch()
      })
      return
    }
    this.raf = requestAnimationFrame(() => {
      if (!this.state.playing) return
      this.set({ frame: this.clamp(Math.floor((video.currentTime - this.clock.start) * this.clock.fps + 0.001)) })
      this.watch()
    })
  }

  private stopWatching(): void {
    if (this.callback) this.video?.cancelVideoFrameCallback?.(this.callback)
    if (this.raf) cancelAnimationFrame(this.raf)
    this.callback = 0
    this.raf = 0
  }
}
