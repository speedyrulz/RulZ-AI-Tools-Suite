// Before and after on top of each other with a line to drag, or side by side. One zoom, one place and one time for both.
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from 'react'
import { ArrowLeft, ChevronsLeftRight, Columns2, FileVideo, FlipHorizontal2, FolderOpen, LocateFixed, Pause, Play, StepBack, StepForward, Trash2, Volume2, VolumeX, ZoomIn, ZoomOut } from 'lucide-react'
import type { Result, Spot } from '@shared/types'
import { useSize } from '../hooks'
import { belongsToTarget, isTextField } from '../keys'
import { clampWipe, fitScale, panBy, placeOf, scaleOf, spotTime, viewOfSpot, WHOLE, zoomAt, zoomTo, type View } from '../lib/compare'
import { dateText, timeText } from '../lib/format'
import { PairPlayer } from '../lib/sync'
import type { Store } from '../store'
import { Segments, Status } from '../ui/parts'
import { LinkButton } from '../dialogs/Dialogs'
import { resultFacts } from './ResultsPage'

type Look = 'wipe' | 'side'
const GAP = 8
/** Ctrl and an arrow look at what lies there. */
const PAN: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }
const PAN_STEP = 80

/** The pair player drawn into React: where it is and whether it plays, read once for every picture of the screen. */
function usePair(video: boolean, fps: number | null): { player: PairPlayer; time: number; duration: number; playing: boolean; muted: boolean; lead: (el: HTMLVideoElement | null) => void; follow: (el: HTMLVideoElement | null) => void; setMuted: (m: boolean) => void } {
  const [player] = useState(() => new PairPlayer(fps ? 1 / fps : undefined))
  const els = useRef<{ lead: HTMLVideoElement | null; follow: HTMLVideoElement | null }>({ lead: null, follow: null })
  const [shown, setShown] = useState({ time: 0, duration: 0, playing: false, muted: false })
  const lead = useCallback((el: HTMLVideoElement | null) => { els.current.lead = el; player.use(els.current.lead, els.current.follow) }, [player])
  const follow = useCallback((el: HTMLVideoElement | null) => { els.current.follow = el; player.use(els.current.lead, els.current.follow) }, [player])
  useEffect(() => {
    if (!video) return
    let raf = 0
    const step = (): void => {
      player.tick()
      const now = { time: player.time, duration: player.duration, playing: player.playing, muted: player.muted }
      setShown((old) => (old.time === now.time && old.duration === now.duration && old.playing === now.playing && old.muted === now.muted ? old : now))
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => {
      cancelAnimationFrame(raf)
      player.pause()
    }
  }, [player, video])
  useEffect(() => {
    const el = els.current.lead
    if (!video || !el?.requestVideoFrameCallback) return
    let handle = 0
    const see = (_now: number, f: VideoFrameCallbackMetadata): void => {
      player.seen(f.mediaTime)
      handle = el.requestVideoFrameCallback(see)
    }
    handle = el.requestVideoFrameCallback(see)
    return () => el.cancelVideoFrameCallback(handle)
  }, [player, video])
  return { player, ...shown, lead, follow, setMuted: (m) => player.setMuted(m) }
}

export function Compare(props: { store: Store; result: Result }): React.JSX.Element {
  const { store, result: r } = props
  const video = r.kind === 'video'
  const file = r.files[0]
  const after = file?.exists ? file.url : null
  const before = r.before.exists ? r.before.url : null
  const [look, setLook] = useState<Look>('wipe')
  const [wipe, setWipe] = useState(0.5)
  const [view, setView] = useState<View>(WHOLE)
  const [grabbing, setGrabbing] = useState(false)
  const [broken, setBroken] = useState<{ before?: true; after?: true }>({})
  const shown = after !== null && !broken.after
  const both = shown && before !== null && !broken.before
  const [which, setWhich] = useState(0)
  const pair = usePair(video && after !== null, r.fps)
  const stage = useRef<HTMLDivElement>(null)
  const size = useSize(stage)
  const side = look === 'side' && both
  const media = useMemo(() => ({ w: r.width, h: r.height }), [r.width, r.height])
  const pane = useMemo(() => ({ w: side ? Math.max(0, (size.w - GAP) / 2) : size.w, h: size.h }), [side, size.w, size.h])
  // One pixel of the result on one pixel of the screen, also where Windows enlarges everything.
  const real = 1 / (window.devicePixelRatio || 1)
  const place = placeOf(view, pane, media)
  const scale = scaleOf(view, pane, media)
  const whole = view.scale === null
  const larger = scale > fitScale(pane, media) * 1.0001

  // The wheel must not scroll the page, which React's own listener could not stop.
  useEffect(() => {
    const el = stage.current
    if (!el) return
    const wheel = (e: WheelEvent): void => {
      e.preventDefault()
      const box = el.getBoundingClientRect()
      const x = e.clientX - box.left
      setView((v) => zoomAt(v, pane, media, x > pane.w && side ? x - pane.w - GAP : x, e.clientY - box.top, e.deltaY < 0 ? 1.25 : 0.8))
    }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => el.removeEventListener('wheel', wheel)
  }, [pane, media, side])

  const drag = useRef<{ x: number; y: number; wipe: boolean } | null>(null)
  const down = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (e.button !== 0) return
    const line = (e.target as HTMLElement).closest('[data-wipe]') !== null
    drag.current = { x: e.clientX, y: e.clientY, wipe: line }
    setGrabbing(!line)
    e.currentTarget.setPointerCapture(e.pointerId)
  }
  const move = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const d = drag.current
    if (!d) return
    if (d.wipe) {
      const box = e.currentTarget.getBoundingClientRect()
      return setWipe(clampWipe((e.clientX - box.left) / box.width))
    }
    const [dx, dy] = [e.clientX - d.x, e.clientY - d.y]
    d.x = e.clientX
    d.y = e.clientY
    setView((v) => panBy(v, pane, media, dx, dy))
  }
  const up = (): void => {
    drag.current = null
    setGrabbing(false)
  }

  const wipeKey = (e: ReactKeyboardEvent): void => {
    if (e.ctrlKey) return // moves the picture
    const to = { ArrowLeft: wipe - (e.shiftKey ? 0.1 : 0.02), ArrowRight: wipe + (e.shiftKey ? 0.1 : 0.02), Home: 0, End: 1 }[e.key]
    if (to === undefined) return
    e.preventDefault()
    setWipe(clampWipe(to))
  }

  const zoom = useCallback((factor: number) => setView((v) => zoomAt(v, pane, media, pane.w / 2, pane.h / 2, factor)), [pane, media])

  const { player } = pair
  const dialogOpen = store.getState().dialog !== null
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      const way = PAN[e.key]
      if (way && e.ctrlKey && !e.altKey && !e.metaKey && !e.defaultPrevented && !dialogOpen && !isTextField(e.target as HTMLElement | null)) {
        e.preventDefault()
        return setView((v) => panBy(v, pane, media, -way[0] * PAN_STEP, -way[1] * PAN_STEP))
      }
      if (e.defaultPrevented || dialogOpen || e.ctrlKey || e.altKey || e.metaKey || belongsToTarget(e.target as HTMLElement | null, e.key, document.documentElement.dataset.focusBy === 'mouse')) return
      const step = e.shiftKey ? 10 : 1
      const act: Record<string, () => void> = {
        ' ': () => player.toggle(), ArrowLeft: () => player.step(-step), ArrowRight: () => player.step(step), '+': () => zoom(1.25), '=': () => zoom(1.25), '-': () => zoom(0.8), '0': () => setView(WHOLE),
        Escape: () => (whole ? store.backToResults() : setView(WHOLE))
      }
      const run = act[e.key]
      if (!run) return
      e.preventDefault()
      run()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [player, zoom, store, whole, dialogOpen, pane, media])

  const goTo = (spot: Spot): void => {
    const now = pair.duration > 0 ? pair.time / pair.duration : 0
    const at = video ? spotTime(spot, now) : 0
    if (video && at !== now) player.seek(at * pair.duration)
    setView(viewOfSpot(spot, at, pane, media))
  }

  const paneStyle = (right: boolean): CSSProperties =>
    side ? { left: right ? pane.w + GAP : 0, width: pane.w } : { left: 0, width: size.w, ...(right && both ? { clipPath: `inset(0 0 0 ${wipe * 100}%)` } : {}) }
  const mediaStyle: CSSProperties = { left: place.left, top: place.top, width: place.width, height: place.height }
  const problem =
    after === null ? (file?.exists ? 'This file cannot be shown here. Press Play to open it in your player.' : 'The file was moved or deleted, so there is nothing to show.')
      : broken.after ? 'This file cannot be shown here. Press Play to open it in your player.'
        : before === null ? (r.before.exists ? 'The original cannot be shown here, so you see only the result.' : 'The original was moved or deleted, so you see only the result.')
          : broken.before ? 'The original cannot be shown here, so you see only the result.' : null

  return (
    <div className="vu-compare">
      <header className="vu-head">
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Back to the results" title="Back to the results" onClick={() => store.backToResults()}><ArrowLeft className="rz-icon" aria-hidden /></button>
        <div className="vu-grow">
          <h1 className="vu-head__name" title={r.name}>{r.name}</h1>
          <p className="vu-head__facts">{resultFacts(r)}, {dateText(r.created)}</p>
        </div>
        {r.files.length > 1 && (
          <select className="rz-select vu-files" aria-label="File the buttons use" value={which} onChange={(e) => setWhich(Number(e.target.value))}>
            {r.files.map((f, i) => <option key={f.name} value={i}>{f.name}</option>)}
          </select>
        )}
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!r.files[which]?.exists} onClick={() => { player.pause(); void store.run(store.api.playResult(r.id, which)) }}><Play className="rz-icon" aria-hidden />{video ? 'Play' : 'Open'}</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!r.files[which]?.exists} onClick={() => void store.run(store.api.showResult(r.id, which))}><FolderOpen className="rz-icon" aria-hidden />Show in folder</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!file?.exists} title={r.files.length > 1 ? 'Work on the first file' : 'Work on this file'} onClick={() => void store.openResult(r.id)}><FileVideo className="rz-icon" aria-hidden />Open as source</button>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Remove" title="Remove" onClick={() => store.openDialog({ kind: 'remove', id: r.id })}><Trash2 className="rz-icon" aria-hidden /></button>
      </header>

      <div className="vu-tools">
        {both && (
          <Segments<Look> label="How to compare" value={look} onPick={setLook} options={[{ value: 'wipe', label: 'Wipe', icon: FlipHorizontal2 }, { value: 'side', label: 'Side by side', icon: Columns2 }]} />
        )}
        {r.spots.length > 0 && (
          <div className="vu-spots" role="group" aria-label="Look at a box">
            {r.spots.map((spot, i) => <button key={`${spot.name}-${i}`} type="button" className="rz-chip" onClick={() => goTo(spot)}><LocateFixed className="rz-icon" aria-hidden />{spot.name}</button>)}
          </div>
        )}
        <span className="vu-grow" />
        <div className="vu-zoom" role="group" aria-label="Zoom">
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Zoom out" title="Zoom out (-)" disabled={!larger} onClick={() => zoom(0.8)}><ZoomOut className="rz-icon" aria-hidden /></button>
          <span className="vu-zoom__now" role="status">{Math.round((scale / real) * 100)}%</span>
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Zoom in" title="Zoom in (+)" onClick={() => zoom(1.25)}><ZoomIn className="rz-icon" aria-hidden /></button>
          <button type="button" className="rz-chip" aria-pressed={whole} title="The whole picture (0)" onClick={() => setView(WHOLE)}>Fit</button>
          {[1, 2].map((n) => <button key={n} type="button" className="rz-chip" aria-pressed={!whole && Math.abs(scale / real - n) < 0.005} onClick={() => setView((v) => zoomTo(v, pane, media, n * real))}>{n * 100}%</button>)}
        </div>
      </div>

      <div
        ref={stage}
        className={`vu-cmp${grabbing ? ' is-grabbing' : ''}${larger ? ' is-zoomed' : ''}`}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
        onDoubleClick={() => setView(WHOLE)}
      >
        {both && (
          <div className="vu-cmp__pane" style={paneStyle(false)}>
            {video ? <video ref={pair.follow} src={before} style={mediaStyle} className="vu-media" muted playsInline preload="auto" aria-label="Before" onError={() => setBroken((b) => ({ ...b, before: true }))} />
              : <img src={before} style={mediaStyle} className="vu-media" alt="Before" draggable={false} onError={() => setBroken((b) => ({ ...b, before: true }))} />}
            <span className="vu-tag vu-cmp__tag vu-cmp__tag--before" hidden={!side && wipe < 0.08}>Before</span>
          </div>
        )}
        {shown && (
          <div className="vu-cmp__pane" style={paneStyle(true)}>
            {video ? <video ref={pair.lead} src={after} style={mediaStyle} className="vu-media" playsInline preload="auto" aria-label="After" onError={() => setBroken((b) => ({ ...b, after: true }))} />
              : <img src={after} style={mediaStyle} className="vu-media" alt="After" draggable={false} onError={() => setBroken((b) => ({ ...b, after: true }))} />}
            {both && <span className="vu-tag vu-cmp__tag vu-cmp__tag--after" hidden={!side && wipe > 0.92}>After</span>}
          </div>
        )}
        {both && !side && (
          <div className="vu-wipe" style={{ left: `${wipe * 100}%` }} data-wipe role="slider" tabIndex={0} aria-label="Line between before and after" aria-orientation="horizontal" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(wipe * 100)} onKeyDown={wipeKey}>
            <span className="vu-wipe__knob"><ChevronsLeftRight className="rz-icon" aria-hidden /></span>
          </div>
        )}
        {!shown && <div className="vu-cmp__none"><p>{problem}</p></div>}
      </div>

      {video && shown && (
        <div className="vu-transport">
          <input
            type="range" className="vu-range" data-frames min={0} max={pair.duration || 1} step={0.001} value={Math.min(pair.time, pair.duration)} disabled={pair.duration === 0}
            aria-label="Position in both videos" aria-valuetext={`${timeText(pair.time)} of ${timeText(pair.duration)}`}
            style={{ '--fill': `${pair.duration > 0 ? (pair.time / pair.duration) * 100 : 0}%` } as CSSProperties}
            onChange={(e) => { player.pause(); player.seek(Number(e.target.value)) }}
          />
          <div className="vu-transport__row">
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="One frame back" title="One frame back (Left)" onClick={() => player.step(-1)}><StepBack className="rz-icon" aria-hidden /></button>
            <button type="button" className="rz-iconbtn vu-play" aria-label={pair.playing ? 'Pause' : 'Play both'} title={pair.playing ? 'Pause (Space)' : 'Play both (Space)'} disabled={pair.duration === 0} onClick={() => player.toggle()}>
              {pair.playing ? <Pause className="rz-icon" aria-hidden /> : <Play className="rz-icon" aria-hidden />}
            </button>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="One frame forward" title="One frame forward (Right)" onClick={() => player.step(1)}><StepForward className="rz-icon" aria-hidden /></button>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={pair.muted ? 'Turn the sound on' : 'Turn the sound off'} title={pair.muted ? 'Sound on' : 'Sound off'} onClick={() => pair.setMuted(!pair.muted)}>
              {pair.muted ? <VolumeX className="rz-icon" aria-hidden /> : <Volume2 className="rz-icon" aria-hidden />}
            </button>
            <span className="vu-time"><b>{timeText(pair.time)}</b> of {timeText(pair.duration)}</span>
          </div>
        </div>
      )}
      <div className="vu-cmp__notes">
        {problem && shown && <Status tone="warn">{problem}</Status>}
        {r.files.length > 1 && shown && <p className="vu-hint">The comparison shows the first of the {r.files.length} files.</p>}
        {r.hdr && shown && <p className="vu-hint">This file is HDR. Here it looks paler than on an HDR screen, so press Play to see it in your player.</p>}
        {r.mode === 'taomate' && <p className="vu-hint"><b>Made by AI with MiniMax H3.</b> Say so when you show it to others. <LinkButton store={store} link="h3-report">Report forbidden use</LinkButton></p>}
        {r.skin && <p className="vu-hint">The skin on the faces comes from the scans of HSRD-100 (CC BY 4.0). Name them when you publish this. <LinkButton store={store} link="skins">The scans</LinkButton></p>}
        {r.note && <p className="vu-hint">{r.note}</p>}
      </div>
    </div>
  )
}

