// Two videos played as one: the result leads and is heard, the video from before follows it.

/** The part of a <video> that is used. */
export interface ClipElement {
  currentTime: number
  readonly duration: number
  readonly paused: boolean
  readonly ended: boolean
  readonly seeking: boolean
  readonly readyState: number
  muted: boolean
  playbackRate: number
  play(): Promise<void>
  pause(): void
}

/** Below this the two show the same frame. */
export const NEAR = 0.012
/** Above this the follower jumps. Between the two it only runs a little faster or slower, which nobody sees. */
export const FAR = 0.15

/** What the follower has to do to be in step again. */
export function correction(lead: number, follow: number): { jump: number | null; rate: number } {
  const behind = lead - follow
  const off = Math.abs(behind)
  if (off > FAR) return { jump: lead, rate: 1 }
  if (off <= NEAR) return { jump: null, rate: 1 }
  return { jump: null, rate: 1 + Math.sign(behind) * Math.min(0.02 + off, 0.12) }
}

export class PairPlayer {
  private lead: ClipElement | null = null
  private follow: ClipElement | null = null
  private wanted: number | null = null
  /** Start of the frame that is shown, or that was asked for. null: not known. */
  private start: number | null = null
  private last: number | null = null
  private measured = false
  playing = false
  muted = false

  /** @param frameTime Length of a frame in seconds. A guess is enough: it is measured while the video plays. */
  constructor(private frameTime = 1 / 24) {}

  use(lead: ClipElement | null, follow: ClipElement | null): void {
    this.lead = lead
    this.follow = follow
    this.applySound()
  }

  private known = (clip: ClipElement | null): clip is ClipElement => clip !== null && Number.isFinite(clip.duration) && clip.duration > 0

  get duration(): number {
    return this.known(this.lead) ? this.lead.duration : 0
  }

  get time(): number {
    return this.wanted ?? this.lead?.currentTime ?? 0
  }

  private applySound(): void {
    if (this.lead) this.lead.muted = this.muted
    if (this.follow) this.follow.muted = true
  }

  setMuted(muted: boolean): void {
    this.muted = muted
    this.applySound()
  }

  /** Both at the same place. While a picture is still being looked for, only the newest wish is kept: dragging the time bar
   *  would otherwise pile up hundreds of searches. */
  seek(time: number): void {
    this.start = null
    const end = Math.max(0, this.duration - 0.001)
    this.wanted = Math.min(Math.max(time, 0), end)
    this.goThere()
  }

  private goThere(): void {
    if (this.wanted === null || !this.lead) return
    if (this.lead.seeking || (this.follow?.seeking ?? false)) return
    const time = this.wanted
    this.wanted = null
    this.last = null
    this.lead.currentTime = time
    if (this.known(this.follow)) this.follow.currentTime = Math.min(time, Math.max(0, this.follow.duration - 0.001))
  }

  play(): void {
    if (!this.lead || this.duration === 0) return
    if (this.lead.ended || this.time >= this.duration - 0.03) this.seek(0)
    this.playing = true
  }

  /** The leading video shows a new frame that starts at this time. */
  seen(start: number): void {
    const length = this.last === null ? 0 : start - this.last
    // A frame that was dropped makes the gap longer, never shorter, so the shortest one is right.
    if (this.playing && length > 0.001 && (!this.measured || length < this.frameTime)) {
      this.frameTime = length
      this.measured = true
    }
    this.last = start
    if (this.wanted === null && this.lead && !this.lead.seeking) this.start = start
  }

  /** Stops both on the frame that is shown. */
  pause(): void {
    if (!this.playing) return
    this.playing = false
    const shown = this.start
    this.lead?.pause()
    if (this.follow) {
      this.follow.pause()
      this.follow.playbackRate = 1
    }
    if (this.lead) this.seek(shown === null ? this.lead.currentTime : shown + this.frameTime / 2)
    this.start = shown
  }

  toggle(): void {
    if (this.playing) this.pause()
    else this.play()
  }

  /** One or more frames on or back. Aims at the middle of a frame, where rounding cannot give the one beside it. */
  step(frames: number): void {
    this.pause()
    const one = this.frameTime
    const from = this.start ?? Math.floor(this.time / one + 0.001) * one
    const to = Math.min(Math.max(from + frames * one, 0), Math.max(0, this.duration - one))
    this.seek(to + one / 2)
    this.start = to
  }

  /** Called for every picture of the screen: starts the two together, keeps them in step and stops them at the end. */
  tick(): void {
    this.goThere()
    const { lead, follow } = this
    if (!lead || !this.playing) return
    if (lead.ended) {
      this.playing = false
      follow?.pause()
      return
    }
    const waits = lead.readyState < 3 || lead.seeking || (this.known(follow) && !follow.ended && (follow.readyState < 3 || follow.seeking))
    if (lead.paused) {
      if (!waits) {
        void lead.play().catch(() => (this.playing = false))
        if (this.known(follow) && !follow.ended) void follow.play().catch(() => undefined)
      }
      return
    }
    if (!this.known(follow)) return
    if (follow.ended || lead.currentTime >= follow.duration) {
      if (!follow.paused) follow.pause()
      return
    }
    if (follow.paused && !follow.seeking) void follow.play().catch(() => undefined)
    if (follow.seeking) return
    const { jump, rate } = correction(lead.currentTime, follow.currentTime)
    if (follow.playbackRate !== rate) follow.playbackRate = rate
    if (jump !== null) follow.currentTime = jump
  }
}
