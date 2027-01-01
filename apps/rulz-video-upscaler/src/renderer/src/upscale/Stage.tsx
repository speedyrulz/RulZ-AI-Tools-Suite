// The stage: the video or picture as large as it fits, and the boxes over it. Boxes are drawn with the engine's own arithmetic.
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { areaBox, centreAt, type Shot } from '@shared/geometry'
import type { Box, OpenSource, Project } from '@shared/types'
import { useFromFrame, usePlayer, useSize } from '../hooks'
import { boxesIn } from '../lib/boxes'
import { usesBoxes, usesShots } from '../lib/jobtext'
import { isIncluded, shotAt } from '../lib/shots'
import { fitRect, percentRect, shownMiddle, sizeFromCorner, toSource } from '../lib/stage'
import type { Store } from '../store'
import { SkinLook } from './SkinLook'

const STILL_WIDTH = 1280
const CORNERS = ['nw', 'ne', 'sw', 'se'] as const

type Drag = { kind: 'move'; box: Box; grab: [number, number]; from: [number, number]; tag: string; moved: boolean } | { kind: 'size'; box: Box; middle: [number, number]; tag: string }

let gesture = 0

/** One frame as a still picture, for files the window cannot play (yet). */
function useStill(store: Store, on: boolean, info: OpenSource['info']): string | null {
  const { stamp, fps, start } = info
  const [still, setStill] = useState<{ stamp: string; url: string | null }>({ stamp: '', url: null })
  const frame = useFromFrame(store.player, (f) => (on ? f : -1))
  useEffect(() => {
    if (!on || frame < 0) return
    let gone = false
    const timer = setTimeout(() => {
      store.api.thumbs([frame], STILL_WIDTH).then(
        (a) => { if (!gone && a.ok && a.value[0]) setStill({ stamp, url: a.value[0] }) },
        () => undefined
      )
    }, 120)
    return () => {
      gone = true
      clearTimeout(timer)
    }
    // The same number is another picture when the video got another clock.
  }, [store, on, stamp, frame, fps, start])
  return still.stamp === stamp ? still.url : null
}

/** In the middle third of an element, both ways. */
function inMiddle(el: HTMLElement, at: { clientX: number; clientY: number }): boolean {
  const r = el.getBoundingClientRect()
  return Math.abs(at.clientX - r.left - r.width / 2) < r.width / 6 && Math.abs(at.clientY - r.top - r.height / 2) < r.height / 6
}

function BoxView(props: { box: Box; frame: number; shot: Shot; info: OpenSource['info']; chosen: boolean; store: Store }): React.JSX.Element {
  const { box, frame, shot, info, chosen, store } = props
  const [cx, cy] = centreAt(box, frame, shot)
  const rect = areaBox(info.width, info.height, cx, cy, box.size)
  const el = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (chosen && document.activeElement?.closest('[data-stage]')) el.current?.focus({ preventScroll: true })
  }, [chosen])
  const hasKey = box.moves && box.keys[String(frame)] !== undefined
  return (
    <div
      ref={el}
      className={`vu-box${chosen ? ' is-chosen' : ''}`}
      style={percentRect(rect, info)}
      data-box={box.id}
      role="button"
      tabIndex={0}
      aria-pressed={chosen}
      aria-label={`${box.name || 'Box without a name'}. The arrow keys move it, Delete removes it.`}
      onFocus={() => store.chooseBox(box.id)}
    >
      <span className={`vu-box__name${rect.y / info.height < 0.12 ? ' is-inside' : ''}`}>
        {hasKey && <i className="vu-key" aria-hidden />}
        <span className="vu-cut">{box.name || 'No name'}</span>
      </span>
      {chosen && CORNERS.map((c) => <i key={c} className={`vu-box__corner vu-box__corner--${c}`} data-corner={c} aria-hidden />)}
    </div>
  )
}

export function Stage(props: { store: Store; source: OpenSource; project: Project; shots: Shot[]; boxId: string | null; adding: boolean; skinLook: boolean }): React.JSX.Element {
  const { store, source, project, shots, boxId, adding, skinLook } = props
  const { info, url } = source
  const { frame } = usePlayer(store.player)
  const view = useRef<HTMLDivElement>(null)
  const pic = useRef<HTMLDivElement>(null)
  const drag = useRef<Drag | null>(null)
  const [dragging, setDragging] = useState<Drag['kind'] | null>(null)
  const [broken, setBroken] = useState<string | null>(null)
  const size = useSize(view)
  const fit = fitRect(size.w, size.h, info.width, info.height)
  const plays = url !== null && broken !== url
  const still = useStill(store, info.kind === 'video' && !plays, info)

  const index = shotAt(shots, frame)
  const shot = shots[index] ?? { start: 0, end: info.frames }
  const boxes = usesBoxes(project.mode) ? boxesIn(project, shots, index) : []
  // Under the look at a face nothing can be pointed at, also not with Tab.
  const shown = skinLook ? [] : boxes

  // The video can be closed while the mouse still holds a box.
  useEffect(() => () => store.hold(false), [store])

  const point = (e: { clientX: number; clientY: number }): [number, number] => toSource((pic.current as HTMLDivElement).getBoundingClientRect(), e.clientX, e.clientY, info)

  const down = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (e.button !== 0 || !usesBoxes(project.mode)) return
    if (adding) {
      // Also on a box that is there: things can lie on each other.
      e.preventDefault()
      return store.addBoxAt(point(e))
    }
    const target = e.target as HTMLElement
    const el = target.closest<HTMLElement>('[data-box]')
    const box = boxes.find((b) => b.id === el?.dataset.box)
    if (!el || !box) return store.chooseBox(null)
    store.player.pause()
    store.chooseBox(box.id)
    const middle = shownMiddle(info, centreAt(box, frame, shot), box.size)
    const tag = `drag-${++gesture}`
    // The corners of a small box lie over all of it, so its middle still moves it.
    if (target.dataset.corner && !inMiddle(el, e)) drag.current = { kind: 'size', box, middle, tag }
    else {
      const at = point(e)
      drag.current = { kind: 'move', box, grab: [at[0] - middle[0], at[1] - middle[1]], from: [e.clientX, e.clientY], tag, moved: false }
    }
    setDragging(drag.current.kind)
    store.hold(true)
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  const move = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const d = drag.current
    if (!d) return
    const at = point(e)
    if (d.kind === 'size') return store.patchBox(d.box.id, { size: sizeFromCorner(d.middle, at, info) }, d.tag)
    // A click with a shaking hand is not a move: it would set a key where none was meant.
    if (!d.moved && Math.hypot(e.clientX - d.from[0], e.clientY - d.from[1]) < 3) return
    d.moved = true
    store.moveBox(d.box.id, [at[0] - d.grab[0], at[1] - d.grab[1]], d.tag)
  }

  const up = (): void => {
    drag.current = null
    setDragging(null)
    store.hold(false)
  }

  return (
    <div className="vu-stage" ref={view} data-stage>
      <div
        ref={pic}
        className={`vu-pic${adding ? ' is-adding' : ''}${dragging ? ` is-${dragging}` : ''}`}
        style={{ left: fit.x, top: fit.y, width: fit.w, height: fit.h }}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
        onLostPointerCapture={up}
        onDoubleClick={(e) => {
          // The first press took the mouse for the whole picture, so the event does not say what is under it.
          if (!document.elementFromPoint(e.clientX, e.clientY)?.closest('[data-box]')) store.addBoxAt(point(e))
        }}
      >
        {info.kind === 'image' ? (
          url && <img className="vu-media" src={url} alt={info.name} draggable={false} />
        ) : plays ? (
          <video key={url} className="vu-media" ref={store.player.attach} src={url} preload="auto" playsInline onError={() => setBroken(url)} aria-label={info.name} />
        ) : (
          still && <img className="vu-media" src={still} alt={`${info.name}, frame ${frame + 1}`} draggable={false} />
        )}
        {shown.map((box) => (
          <BoxView key={box.id} box={box} frame={frame} shot={shot} info={info} chosen={box.id === boxId} store={store} />
        ))}
      </div>
      {skinLook && <SkinLook store={store} source={source} project={project} shot={shot} left={!isIncluded(project, shot) && shots.length > 1 ? 'This shot is left as it is, so it gets no skin.' : project.mode === 'objects' && boxes.length === 0 ? 'This shot has no box, so it gets no skin.' : null} />}
      <div className="vu-stage__notes" hidden={skinLook}>
        {adding && <p className="vu-tag vu-tag--strong">Click on the thing you want to box, or press Enter. Esc ends it.</p>}
        {usesShots(project.mode) && !isIncluded(project, shot) && shots.length > 1 && <p className="vu-tag">This shot is left as it is</p>}
        {info.kind === 'video' && !plays && (
          <p className="vu-tag">{source.preview === 'making' ? 'Making a small copy so it can play here' : 'This file cannot play here, but it can be rendered'}</p>
        )}
      </div>
    </div>
  )
}
