// The stage while Real skin is being set: one face of the picture that is shown, before and after, with a line between them.
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent, type RefObject } from 'react'
import { ChevronsLeftRight, LoaderCircle, UserRound } from 'lucide-react'
import type { Shot } from '@shared/geometry'
import type { Answer, OpenSource, Project, SkinRequest, SkinShot } from '@shared/types'
import { useFromFrame, useSize } from '../hooks'
import { panBy, placeOf, WHOLE, zoomAt, zoomTo, type View } from '../lib/compare'
import { isActive, resultSize, usesSize } from '../lib/jobtext'
import type { Store } from '../store'
import { Status } from '../ui/parts'

const WAIT = 250

interface Seen {
  shot: SkinShot | null
  problem: string | null
  busy: boolean
}

/** Asks for the newest wish only, one at a time: a slider that is moved asks for many pictures, and each takes about a second.
 *  again: the same wish is asked for once more when this changes. */
export function useSkinShot(store: Store, wish: SkinRequest | null, again: unknown = 0): Seen {
  const [seen, setSeen] = useState<Seen>({ shot: null, problem: null, busy: true })
  const now = useRef<{ next: SkinRequest | null; wanted: number; running: boolean; gone: boolean }>({ next: null, wanted: 0, running: false, gone: false })
  const key = JSON.stringify(wish)
  useEffect(() => {
    const mine = now.current
    mine.gone = false
    return () => {
      mine.gone = true
    }
  }, [])
  useEffect(() => {
    const mine = now.current
    const go = async (): Promise<void> => {
      if (mine.running) return
      mine.running = true
      while (mine.next && !mine.gone) {
        const [request, number] = [mine.next, mine.wanted]
        mine.next = null
        const a: Answer<SkinShot> = await store.api.skinShot(request).catch(() => ({ ok: false as const, message: 'The picture could not be made. Try it again.' }))
        if (mine.gone) break
        const busy = mine.wanted !== number // also when the newer wish still waits for the slider to rest
        setSeen((old) => (a.ok ? { shot: a.value, problem: null, busy } : { shot: busy ? old.shot : null, problem: busy ? null : a.message, busy }))
      }
      mine.running = false
    }
    if (key === 'null') return
    mine.wanted++
    setSeen((old) => ({ ...old, problem: null, busy: true }))
    const timer = setTimeout(() => {
      mine.next = JSON.parse(key) as SkinRequest
      void go()
    }, WAIT)
    return () => clearTimeout(timer)
  }, [store, key, again])
  return seen
}

/** The look can close under the hand that uses it, by Esc or undo. The keyboard then goes back to where it was opened. */
function useFocusBack(look: RefObject<HTMLDivElement | null>): void {
  useLayoutEffect(() => {
    const el = look.current
    return () => {
      if (!el?.contains(document.activeElement)) return
      setTimeout(() => {
        if (document.activeElement && document.activeElement !== document.body) return
        const back = document.querySelector<HTMLElement>('[data-skin-look]') ?? document.querySelector<HTMLElement>('[data-skin] [role="switch"]') ?? document.getElementById('vu-page')
        back?.focus({ preventScroll: true })
      })
    }
  }, [look])
}

const clamp = (x: number): number => Math.min(1, Math.max(0, x))

export function SkinLook(props: { store: Store; source: OpenSource; project: Project; shot: Shot; left: string | null }): React.JSX.Element {
  const { store, source, project, shot, left } = props
  const { info } = source
  const frame = useFromFrame(store.player, (f) => f)
  const playing = useFromFrame(store.player, () => store.player.getState().playing)
  const [face, setFace] = useState<[number, number] | null>(null)
  const { width } = resultSize(info, project)
  const { shot: made, problem, busy } = useSkinShot(store, source.looking ? null : { frame, shot: [shot.start, shot.end], skin: { ...project.skin, on: true }, width, face }, source.revision)
  const [wipe, setWipe] = useState(0.5)
  const [view, setView] = useState<View>(WHOLE)
  const area = useRef<HTMLDivElement>(null)
  const look = useRef<HTMLDivElement>(null)
  useFocusBack(look)
  const size = useSize(area)
  const pane = useMemo(() => ({ w: size.w, h: size.h }), [size.w, size.h])
  const media = useMemo(() => ({ w: made?.width ?? 0, h: made?.height ?? 0 }), [made?.width, made?.height])
  // A playing video has another picture 24 times a second.
  useEffect(() => {
    if (playing) store.lookAtSkin(false)
  }, [playing, store])
  useEffect(() => {
    const el = area.current
    if (!el) return
    const wheel = (e: WheelEvent): void => {
      e.preventDefault()
      const box = el.getBoundingClientRect()
      setView((v) => zoomAt(v, pane, media, e.clientX - box.left, e.clientY - box.top, e.deltaY < 0 ? 1.25 : 0.8))
    }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => el.removeEventListener('wheel', wheel)
  }, [pane, media])

  const drag = useRef<{ x: number; y: number; line: boolean } | null>(null)
  const down = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (e.button !== 0) return
    drag.current = { x: e.clientX, y: e.clientY, line: (e.target as HTMLElement).closest('[data-wipe]') !== null }
    e.currentTarget.setPointerCapture(e.pointerId)
  }
  const move = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const d = drag.current
    if (!d) return
    if (d.line) {
      const box = e.currentTarget.getBoundingClientRect()
      return setWipe(clamp((e.clientX - box.left) / box.width))
    }
    const [dx, dy] = [e.clientX - d.x, e.clientY - d.y]
    drag.current = { ...d, x: e.clientX, y: e.clientY }
    setView((v) => panBy(v, pane, media, dx, dy))
  }
  const up = (): void => {
    drag.current = null
  }
  const wipeKey = (e: ReactKeyboardEvent): void => {
    const by = e.shiftKey ? 0.1 : 0.02
    const to = { ArrowLeft: wipe - by, ArrowRight: wipe + by, Home: 0, End: 1 }[e.key]
    if (to === undefined) return
    e.preventDefault()
    e.stopPropagation()
    setWipe(clamp(to))
  }

  const place = placeOf(view, pane, media)
  const style: CSSProperties = { left: place.left, top: place.top, width: place.width, height: place.height }
  const nextFace = (): void => {
    if (made) setFace(made.faces[(made.face + 1) % made.faces.length] ?? null)
  }
  const early = usesSize(project.mode) || project.mode === 'objects'
  return (
    <div ref={look} className="vu-look" role="group" aria-label="Real skin on a face">
      <div ref={area} className={`vu-cmp${view.scale === null ? '' : ' is-zoomed'}`} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
        {made && (
          <>
            <div className="vu-cmp__pane" style={{ left: 0, width: pane.w }}>
              <img src={made.before} style={style} className="vu-media" alt="Before" draggable={false} />
              <span className="vu-tag vu-cmp__tag vu-cmp__tag--before" hidden={wipe < 0.08}>Before</span>
            </div>
            <div className="vu-cmp__pane" style={{ left: 0, width: pane.w, clipPath: `inset(0 0 0 ${wipe * 100}%)` }}>
              <img src={made.after} style={style} className="vu-media" alt="With Real skin" draggable={false} />
              <span className="vu-tag vu-cmp__tag vu-cmp__tag--after" hidden={wipe > 0.92}>Real skin</span>
            </div>
            <div className="vu-wipe" style={{ left: `${wipe * 100}%` }} data-wipe role="slider" tabIndex={0} aria-label="Line between before and after" aria-orientation="horizontal" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(wipe * 100)} onKeyDown={wipeKey}>
              <span className="vu-wipe__knob"><ChevronsLeftRight className="rz-icon" aria-hidden /></span>
            </div>
          </>
        )}
        {!made && <div className="vu-look__none">{problem ? <Status tone="warn" role="status">{problem}</Status> : <p role="status">{source.looking ? 'The app is still looking for the cuts.' : isActive(store.getState().app.job) ? 'Working on the face. A render is running, so this takes longer.' : 'Working on the face. This takes some seconds.'}</p>}</div>}
      </div>
      <div className="vu-look__bar">
        {made && (
          <>
            <button type="button" className="rz-chip" aria-pressed={view.scale === null} onClick={() => setView(WHOLE)}>Fit</button>
            <button type="button" className="rz-chip" aria-pressed={view.scale === 1} title="One pixel of the result is one pixel here" onClick={() => setView((v) => zoomTo(v, pane, media, 1))}>100%</button>
            {made.faces.length > 1 && <button type="button" className="rz-chip" onClick={nextFace}><UserRound className="rz-icon" aria-hidden />Face {made.face + 1} of {made.faces.length}: next</button>}
          </>
        )}
        {left && <span className="vu-tag vu-tag--strong">{left}</span>}
        {early && !left && made && <span className="vu-tag">This is your file, enlarged. The render comes before the skin.</span>}
        <span className="vu-grow" />
        {busy && !problem && made && <span className="vu-tag" role="status"><LoaderCircle className="rz-icon vu-spin" aria-hidden /> Updating</span>}
      </div>
    </div>
  )
}
