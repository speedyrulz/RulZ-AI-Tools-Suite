import { create } from 'zustand'
import type { AppShot, AppShotView, RunState } from '../shared/types'

// See my app: a picture of the first screen of the owner's web page, taken by the computer.

export const LOST_PICTURE_MESSAGE = 'The connection to your computer was lost before the picture arrived.'
export const BAD_PICTURE_MESSAGE = "Your computer's answer was not a picture. Try again."
/** The computer sends at most 2 MiB of JPEG (about 2.8 million characters of base64); anything far bigger is not one of its pictures. */
export const MAX_SHOT_CHARS = 4_000_000
const MAX_SIDE = 10_000

/**
 * Is there a page the computer can take a picture of? The same choice it makes itself (run:screenshot): the address of a
 * running app, else the web page "Run my app" opened. A running app that has shown no address has none, and the address
 * of a stopped one may belong to another program by now.
 */
export function hasPageToSee(run: Pick<RunState, 'running' | 'url' | 'opened'> | null): boolean {
  if (!run) return false
  if (run.running) return !!run.url
  return /\.html?\s*$/i.test(run.opened ?? '')
}

export interface Picture {
  /** A data: URL, which the app's content security policy allows for pictures. */
  url: string
  /** In pixels of the picture, which need not be the size of the page. */
  width: number
  height: number
  takenAt: number
}

const isSide = (n: unknown): n is number => typeof n === 'number' && Number.isInteger(n) && n > 0 && n <= MAX_SIDE

/** The computer's answer as a picture that can be shown, or null when it isn't one of the width asked for. */
export function readShot(value: unknown, view: AppShotView): Picture | null {
  if (!value || typeof value !== 'object') return null
  const s = value as Partial<Record<keyof AppShot, unknown>>
  const data = s.jpegBase64
  // "/9j/" is how every JPEG starts.
  if (typeof data !== 'string' || data.length > MAX_SHOT_CHARS || !data.startsWith('/9j/') || !/^[A-Za-z0-9+/]+={0,2}$/.test(data)) return null
  if (!isSide(s.width) || !isSide(s.height) || s.view !== view) return null
  if (typeof s.takenAt !== 'number' || !Number.isFinite(s.takenAt) || s.takenAt <= 0 || Number.isNaN(new Date(s.takenAt).getTime())) return null
  return { url: `data:image/jpeg;base64,${data}`, width: s.width, height: s.height, takenAt: s.takenAt }
}

export const takenLabel = (takenAt: number): string => `Taken ${new Date(takenAt).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`

// ---------- zoom ----------

export interface Size {
  width: number
  height: number
}
/** A point on the stage (the area the picture is shown in), measured from its middle. */
export interface Point {
  x: number
  y: number
}
/** `scale` 1 is the whole picture on the screen; `x` and `y` move its middle away from the stage's middle. */
export interface Zoom {
  scale: number
  x: number
  y: number
}
/** The stage, and the picture's size on it at scale 1. */
export interface Box {
  stage: Size
  fit: Size
}

export const FIT: Zoom = { scale: 1, x: 0, y: 0 }
export const MAX_ZOOM = 5
export const DOUBLE_TAP_ZOOM = 2.5
/** One press of a zoom button. */
export const ZOOM_STEP = 1.5

/** The picture's size when the whole of it just fits the stage (also enlarged, if it is smaller). Nothing before the stage is measured. */
export function fitSize(picture: Size, stage: Size): Size {
  if (!(picture.width > 0 && picture.height > 0 && stage.width > 0 && stage.height > 0)) return { width: 0, height: 0 }
  const f = Math.min(stage.width / picture.width, stage.height / picture.height)
  return { width: picture.width * f, height: picture.height * f }
}

/** Keeps the zoom in range and the picture on the screen: no gap opens beside it, and a side that fits stays centred. */
export function clampZoom(z: Zoom, { stage, fit }: Box): Zoom {
  const scale = Math.min(MAX_ZOOM, Math.max(1, z.scale))
  const clamp = (v: number, shown: number, room: number): number => {
    const max = Math.max(0, (shown - room) / 2)
    // "+ 0": never -0.
    return Math.min(max, Math.max(-max, v)) + 0
  }
  return { scale, x: clamp(z.x, fit.width * scale, stage.width), y: clamp(z.y, fit.height * scale, stage.height) }
}

/** Zooms by `factor` so that what was under `from` ends up under `to`: a pinch, a drag (factor 1) and a zoom about a point. */
export function moveZoom(z: Zoom, from: Point, to: Point, factor: number, box: Box): Zoom {
  const scale = Math.min(MAX_ZOOM, Math.max(1, z.scale * factor))
  const k = scale / z.scale
  return clampZoom({ scale, x: to.x - (from.x - z.x) * k, y: to.y - (from.y - z.y) * k }, box)
}

export const zoomAbout = (z: Zoom, scale: number, at: Point, box: Box): Zoom => moveZoom(z, at, at, scale / z.scale, box)

/** A double tap: in on the tapped place, or back to the whole picture. */
export const toggleZoom = (z: Zoom, at: Point, box: Box): Zoom => (z.scale > 1.01 ? FIT : zoomAbout(z, DOUBLE_TAP_ZOOM, at, box))

/** A finger that stays this close to where it touched is a tap, not a drag. */
export const TAP_SLOP = 10
export const DOUBLE_TAP_MS = 300
const DOUBLE_TAP_SLOP = 40

const distance = (a: Point, b: Point): number => Math.hypot(a.x - b.x, a.y - b.y)
const middle = (a: Point, b: Point): Point => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })

/** The fingers on the picture: one drags, two pinch, two quick taps toggle. */
export function createGesture() {
  const points = new Map<number, Point>()
  /** The one finger that may still turn out to be a tap. */
  let tap: Point | null = null
  let lastTap: { at: Point; time: number } | null = null
  return {
    down(id: number, p: Point): void {
      points.set(id, p)
      if (points.size === 1) tap = p
      else {
        tap = null
        lastTap = null
      }
    },
    /** The zoom after this finger moved. */
    move(id: number, p: Point, z: Zoom, box: Box): Zoom {
      const was = points.get(id)
      if (!was) return z
      const before = [...points.values()]
      points.set(id, p)
      if (tap) {
        if (distance(tap, p) <= TAP_SLOP) return z
        tap = null
        lastTap = null
      }
      if (points.size < 2) return moveZoom(z, was, p, 1, box)
      const [a0, b0] = before
      const [a1, b1] = [...points.values()]
      const span = distance(a0, b0)
      return moveZoom(z, middle(a0, b0), middle(a1, b1), span > 1 ? distance(a1, b1) / span : 1, box)
    },
    /** Where a double tap happened, when this lift completes one. */
    up(id: number, time: number): Point | null {
      if (!points.delete(id) || points.size || !tap) return null
      const at = tap
      tap = null
      if (lastTap && time - lastTap.time <= DOUBLE_TAP_MS && distance(lastTap.at, at) <= DOUBLE_TAP_SLOP) {
        lastTap = null
        return at
      }
      lastTap = { at, time }
      return null
    },
    /** The system took the finger away (a call, a gesture of the phone's). */
    cancel(id: number): void {
      if (points.delete(id)) tap = null
    }
  }
}

// ---------- store ----------

export interface AppShotScope {
  computer: string
  project: string
}

export interface AppShotDeps {
  take: (project: string, view: AppShotView) => Promise<unknown>
  /** The request went out and its answer never came. */
  isLost: (e: unknown) => boolean
  /** The computer's refusals are plain sentences, shown as they are. */
  message: (e: unknown) => string
}

export interface AppShotState {
  /** The computer and project the pictures belong to. */
  scope: AppShotScope | null
  open: boolean
  view: AppShotView
  /** The last picture of each width, in memory only and only while the screen is open. */
  pictures: Partial<Record<AppShotView, Picture>>
  errors: Partial<Record<AppShotView, string>>
  /** The width the computer is busy with, also for a screen closed or a project left meanwhile. */
  taking: AppShotView | null
  /** The width to ask for once the computer has answered. */
  wanted: AppShotView | null
  setScope: (scope: AppShotScope | null) => void
  show: () => void
  close: () => void
  setView: (view: AppShotView) => void
  /** Take a new picture, and Try again. */
  retake: () => void
}

const keyOf = (s: AppShotScope | null): string => (s ? `${s.computer}\n${s.project}` : '')

export function createAppShotStore(deps: AppShotDeps) {
  // Bumped whenever the screen is opened, closed or moved to another project or computer: older answers are dropped.
  let epoch = 0
  let takingEpoch = 0
  return create<AppShotState>((set, get) => {
    const empty = (): Pick<AppShotState, 'pictures' | 'errors' | 'wanted'> => {
      epoch++
      return { pictures: {}, errors: {}, wanted: null }
    }

    // The computer takes one picture at a time and refuses a second, so only one is ever asked for here; the newest
    // wish waits for it.
    const pump = async (): Promise<void> => {
      const { taking, wanted, open, scope } = get()
      if (taking || !wanted || !open || !scope) return
      const mine = epoch
      takingEpoch = mine
      set({ taking: wanted, wanted: null })
      let picture: Picture | null = null
      let error = ''
      try {
        picture = readShot(await deps.take(scope.project, wanted), wanted)
        if (!picture) error = BAD_PICTURE_MESSAGE
      } catch (e) {
        error = deps.isLost(e) ? LOST_PICTURE_MESSAGE : deps.message(e)
      }
      set((s) => {
        if (mine !== epoch) return { taking: null }
        return picture ? { taking: null, pictures: { ...s.pictures, [wanted]: picture } } : { taking: null, errors: { ...s.errors, [wanted]: error } }
      })
      void pump()
    }

    const want = (view: AppShotView): void => {
      const { taking } = get()
      // Already on its way for this screen: nothing more to ask, and no other wish either.
      set((s) => ({ view, errors: { ...s.errors, [view]: undefined }, wanted: taking === view && takingEpoch === epoch ? null : view }))
      void pump()
    }

    return {
      scope: null,
      open: false,
      view: 'phone',
      pictures: {},
      errors: {},
      taking: null,
      wanted: null,

      setScope: (scope) => {
        if (keyOf(scope) === keyOf(get().scope)) return
        set({ ...empty(), scope, open: false })
      },
      show: () => {
        if (!get().scope) return
        set({ ...empty(), open: true })
        want('phone')
      },
      close: () => set({ ...empty(), open: false }),
      setView: (view) => {
        if (!get().open || view === get().view) return
        // A picture already here is shown at once; "Take a new picture" is there for a fresh one.
        if (get().pictures[view]) set({ view, wanted: null })
        else want(view)
      },
      retake: () => {
        if (get().open) want(get().view)
      }
    }
  })
}
