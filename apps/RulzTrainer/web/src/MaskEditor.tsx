// "Ignore areas": the full-window editor of one photo. Painted parts add nothing to the training loss; the photo is never
// changed. Opened from a picture card (DatasetParts.tsx), saved through /datasets/{id}/mask/{name}. The rules are in
// maskModel.ts; styles (.me-) in datasets.css.
import { useCallback, useEffect, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKeys, type PointerEvent as ReactPointer } from 'react'
import * as I from './icons'
import { ApiError, getJson, putRaw, sendJson } from './api'
import { Dialog, useModal } from './ui'
import { errText, imageUrl } from './datasetModel'
import type { MaskDraft } from './datasetStore'
import { readMaskBits } from './maskImage'
import {
  HEAVY, SIZE_DEFAULT, SIZE_MAX, SIZE_MIN, UNDO_MAX, brushRadius, encodeMaskPng, ignoredText, maskPath, pack, paintedCount,
  sameBits, stroke, unpack, workSize, type Box, type MaskAnswer, type Point
} from './maskModel'

type Tool = 'brush' | 'eraser'
interface Meta { width: number; height: number; w: number; h: number; stamp: string; photo: string; problem: string | null }
/** `changed`: the saved mask is not the one read; `picture`: the photo itself changed. */
interface Failure { text: string; kind: 'changed' | 'picture' | 'other' }

const ARROWS: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }

export function MaskEditor({ id, name, drafts, onSaved, onClose }: {
  id: string
  name: string
  /** Paint that was not saved when the page left (the browser's Back): kept here and taken up again. */
  drafts: Map<string, MaskDraft>
  onSaved: () => void
  onClose: () => void
}) {
  const box = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [meta, setMeta] = useState<Meta | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [tries, setTries] = useState(0)
  const [tool, setTool] = useState<Tool>('brush')
  const [size, setSize] = useState(SIZE_DEFAULT)
  const [painted, setPainted] = useState(0)
  const [dirty, setDirty] = useState(false)
  const [undos, setUndos] = useState(0)
  const [saving, setSaving] = useState(false)
  const [done, setDone] = useState<string | null>(null)
  const [failure, setFailure] = useState<Failure | null>(null)
  const [asking, setAsking] = useState(false)
  /** Paint kept from before: it is back, or it was dropped as the photo or its saved areas are others now. */
  const [kept, setKept] = useState<'back' | 'dropped' | null>(null)
  const [noPicture, setNoPicture] = useState(false)
  const [cursor, setCursor] = useState<Point | null>(null)
  const bits = useRef<Uint8Array>(new Uint8Array(0))
  const saved = useRef<Uint8Array>(new Uint8Array(0))
  const undo = useRef<Uint8Array[]>([])
  const live = useRef<{ pointer: number | 'key'; last: Point; before: Uint8Array; changed: boolean } | null>(null)
  const left = useRef<{ meta: Meta | null; dirty: boolean }>({ meta: null, dirty: false })
  left.current = { meta, dirty }

  /** Draw the paint of a box (all of it without one) in the accent colour; the sheet makes it see-through. */
  const draw = useCallback((w: number, h: number, part?: Box) => {
    const el = canvas.current
    const ctx = el?.getContext('2d')
    if (!el || !ctx) return
    const { x0, y0, x1, y1 } = part ?? { x0: 0, y0: 0, x1: w, y1: h }
    const tint = (getComputedStyle(el).color.match(/\d+/g) ?? []).map(Number)
    const img = ctx.createImageData(x1 - x0, y1 - y0)
    for (let y = y0, at = 0; y < y1; y++) {
      for (let x = x0; x < x1; x++, at += 4) {
        if (!bits.current[y * w + x]) continue
        img.data[at] = tint[0] ?? 0
        img.data[at + 1] = tint[1] ?? 0
        img.data[at + 2] = tint[2] ?? 0
        img.data[at + 3] = 255
      }
    }
    ctx.putImageData(img, x0, y0)
  }, [])

  useEffect(() => {
    let dead = false
    setMeta(null)
    setLoadError(null)
    setFailure(null)
    void (async () => {
      try {
        const a = await getJson<MaskAnswer>(maskPath(id, name))
        const [w, h] = workSize(a.width, a.height)
        const read = a.png ? await readMaskBits(a.png, w, h) : new Uint8Array(w * h)
        if (dead) return
        const draft = drafts.get(name)
        const mine = draft && draft.stamp === a.stamp && draft.photo === a.photo && draft.width === a.width && draft.height === a.height ? draft.bits : null
        drafts.delete(name)
        saved.current = read
        bits.current = mine ?? read.slice()
        undo.current = []
        live.current = null
        setKept(mine ? 'back' : draft ? 'dropped' : null)
        setDirty(!!mine && !sameBits(mine, read))
        setUndos(0)
        setPainted(paintedCount(bits.current))
        setCursor(null)
        setMeta({ width: a.width, height: a.height, w, h, stamp: a.stamp, photo: a.photo, problem: a.problem ?? null })
      } catch (e) {
        if (!dead) setLoadError(errText(e, 'The painted areas could not be read'))
      }
    })()
    return () => { dead = true }
  }, [id, name, tries, drafts])

  // the canvas is there once a read is in: draw it (not after a save, which changes only the stamp)
  const shown = meta ? `${tries} ${meta.w} ${meta.h}` : ''
  useEffect(() => { if (meta) draw(meta.w, meta.h) }, [shown, draw]) // eslint-disable-line react-hooks/exhaustive-deps

  // unsaved paint: the browser asks before a reload, and a page that leaves keeps it for the next opening
  const keep = useRef(true)
  useEffect(() => {
    const ask = (e: BeforeUnloadEvent) => { if (left.current.dirty) { e.preventDefault(); e.returnValue = '' } }
    window.addEventListener('beforeunload', ask)
    keep.current = true
    return () => {
      window.removeEventListener('beforeunload', ask)
      const { meta: m, dirty: d } = left.current
      if (keep.current && m && d) drafts.set(name, { bits: bits.current, width: m.width, height: m.height, stamp: m.stamp, photo: m.photo })
    }
  }, [drafts, name])

  // ---- painting
  const begin = (pointer: number | 'key', at: Point) => {
    live.current = { pointer, last: at, before: pack(bits.current), changed: false }
    move(at)
  }
  const move = (at: Point) => {
    const s = live.current
    if (!s || !meta) return
    const r = stroke(bits.current, meta.w, meta.h, s.last, at, brushRadius(size, meta.w, meta.h), tool === 'brush' ? 1 : 0)
    s.last = at
    if (!r.changed || !r.box) return
    s.changed = true
    setPainted((n) => n + r.changed)
    setDone(null)
    draw(meta.w, meta.h, r.box)
  }
  const remember = (before: Uint8Array) => {
    undo.current.push(before)
    if (undo.current.length > UNDO_MAX) undo.current.shift()
    setUndos(undo.current.length)
    setDirty(!sameBits(bits.current, saved.current))
  }
  const end = () => {
    const s = live.current
    live.current = null
    if (s?.changed) remember(s.before)
  }
  const takeBack = () => {
    end()
    // (asked before the step is taken off the list: a Ctrl+Z while a save runs must not lose it)
    if (!meta || saving) return
    const before = undo.current.pop()
    if (!before) return
    bits.current = unpack(before, meta.w * meta.h)
    setUndos(undo.current.length)
    setPainted(paintedCount(bits.current))
    setDirty(!sameBits(bits.current, saved.current))
    setDone(null)
    draw(meta.w, meta.h)
  }
  const clear = () => {
    end()
    if (!meta || saving || !painted) return
    const before = pack(bits.current)
    bits.current = new Uint8Array(meta.w * meta.h)
    setPainted(0)
    setDone(null)
    remember(before)
    draw(meta.w, meta.h)
  }

  // ---- saving. A mask that cannot be used any more (`problem`) is replaced, or removed, without painting first
  const canSave = !!meta && !saving && (dirty || (!!meta.problem && meta.stamp !== 'none'))
  const put = async (m: Meta, stamp: string): Promise<boolean> => {
    setSaving(true)
    setFailure(null)
    setDone(null)
    try {
      const now = bits.current.slice()
      const url = `${maskPath(id, name)}?stamp=${encodeURIComponent(stamp)}&photo=${encodeURIComponent(m.photo)}`
      const r = paintedCount(now)
        ? await putRaw<{ stamp: string }>(url, new Blob([await encodeMaskPng(now, m.w, m.h, m.width, m.height) as Uint8Array<ArrayBuffer>]))
        : await sendJson<{ stamp: string }>('DELETE', url)
      saved.current = now
      setDirty(false)
      setKept(null)
      setMeta({ ...m, stamp: r.stamp, problem: null })
      setDone(r.stamp === 'none' ? 'Saved. Nothing is ignored in this photo.' : 'Saved.')
      onSaved()
      return true
    } catch (e) {
      const kind = e instanceof ApiError && (e.code === 'changed' || e.code === 'picture') ? e.code : 'other'
      setFailure({ text: errText(e, 'The painted areas could not be saved'), kind })
      return false
    } finally {
      setSaving(false)
    }
  }
  const save = async () => { end(); if (meta && canSave) await put(meta, meta.stamp) }
  /** After "changed": read the mask again, then save this one over it. */
  const saveOver = async () => {
    if (!meta) return
    try {
      const a = await getJson<MaskAnswer>(maskPath(id, name))
      if (a.photo !== meta.photo) { setFailure({ text: 'The picture changed: open it again.', kind: 'picture' }); return }
      await put(meta, a.stamp)
    } catch (e) {
      setFailure({ text: errText(e, 'The painted areas could not be read'), kind: 'changed' })
    }
  }
  const reopen = () => { drafts.delete(name); bits.current = saved.current.slice(); setDirty(false); setDone(null); setTries((n) => n + 1) }
  const leave = () => { keep.current = false; drafts.delete(name); onClose() }
  // (a stroke still under way when Escape is pressed counts: end() has not reached `dirty` yet)
  const askClose = () => { if (saving) return; end(); if (!sameBits(bits.current, saved.current)) setAsking(true); else leave() }
  useModal(box, askClose)

  // ---- keys that work wherever the focus is in the editor
  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined)
  keys.current = (e: KeyboardEvent) => {
    if (asking) return
    const k = e.key.toLowerCase()
    if (e.ctrlKey || e.metaKey) {
      if (k === 'z' && !e.shiftKey) { e.preventDefault(); takeBack() } else if (k === 's') { e.preventDefault(); void save() }
      return
    }
    if (e.altKey) return
    if (k === 'b') setTool('brush')
    else if (k === 'e') setTool('eraser')
    else if (k === '[') setSize((n) => Math.max(SIZE_MIN, n - 1))
    else if (k === ']') setSize((n) => Math.min(SIZE_MAX, n + 1))
  }
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e)
    document.addEventListener('keydown', on)
    return () => document.removeEventListener('keydown', on)
  }, [])

  // ---- the painting area: mouse, pen and touch, or the arrow keys
  const locked = !meta || saving
  const pointAt = (e: ReactPointer<HTMLElement>): Point => {
    const r = e.currentTarget.getBoundingClientRect()
    return { x: ((e.clientX - r.left) / (r.width || 1)) * (meta?.w ?? 0), y: ((e.clientY - r.top) / (r.height || 1)) * (meta?.h ?? 0) }
  }
  const down = (e: ReactPointer<HTMLDivElement>) => {
    if (locked || live.current || e.button > 0) return // (one finger at a time; the right button paints nothing)
    e.preventDefault()
    e.currentTarget.focus()
    e.currentTarget.setPointerCapture?.(e.pointerId)
    const at = pointAt(e)
    setCursor(at)
    begin(e.pointerId, at)
  }
  const over = (e: ReactPointer<HTMLDivElement>) => {
    if (locked || (live.current && live.current.pointer !== e.pointerId)) return // (a second finger does not move the brush)
    const at = pointAt(e)
    setCursor(at)
    if (live.current) move(at)
  }
  const up = (e: ReactPointer<HTMLDivElement>) => { if (live.current?.pointer === e.pointerId) end() }
  const areaKeys = (e: ReactKeys<HTMLDivElement>) => {
    if (locked || e.ctrlKey || e.metaKey || e.altKey || !meta) return
    const arrow = ARROWS[e.key]
    if (!arrow && e.key !== ' ' && e.key !== 'Enter') return
    e.preventDefault()
    const at = cursor ?? { x: meta.w / 2, y: meta.h / 2 }
    if (!arrow) { setCursor(at); begin('key', at); end(); return }
    const step = Math.max(1, brushRadius(size, meta.w, meta.h))
    const next = { x: Math.max(0, Math.min(meta.w, at.x + arrow[0] * step)), y: Math.max(0, Math.min(meta.h, at.y + arrow[1] * step)) }
    setCursor(next)
    if (e.shiftKey) { begin('key', at); move(next); end() }
  }

  const share = meta ? painted / (meta.w * meta.h) : 0
  const radius = meta ? brushRadius(size, meta.w, meta.h) : 0
  return (
    // (it takes the focus of a click on its text itself: a side panel behind would take that, and its Escape closes it)
    <div className="me" role="dialog" aria-modal="true" aria-label={`Ignore areas of ${name}`} ref={box} tabIndex={-1}>
      <div className="me__bar">
        <b className="me__name">Ignore areas: {name}</b>
        <button type="button" className="rz-btn rz-btn--primary rz-btn--sm" disabled={!canSave} onClick={() => { void save() }}><I.Save className="rz-icon" aria-hidden />Save</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={saving} data-autofocus onClick={askClose}><I.X className="rz-icon" aria-hidden />Close</button>
      </div>
      <p className="me__lede">Paint over what training should ignore, such as a watermark, a hand or another person. Save keeps it (Ctrl+S); the photo itself is never changed. The model still sees painted parts around the rest, so this makes learning them less likely and guarantees nothing.</p>
      <div className="me__state" role="status">
        {saving ? <span><I.Clock className="rz-icon" aria-hidden />Saving</span>
          : dirty ? <span><I.Pencil className="rz-icon" aria-hidden />Not saved yet</span>
            : done ? <span className="me__ok"><I.Check className="rz-icon" aria-hidden />{done}</span> : null}
        {meta && <span className="rz-tnum"><I.Brush className="rz-icon" aria-hidden />{ignoredText(share)}</span>}
      </div>
      {meta && share >= 1 && <p className="ds-note ds-note--warn me__note" role="alert"><I.Warn className="rz-icon" aria-hidden />The whole photo is painted over, so it is left out of training.</p>}
      {share > HEAVY && share < 1 && <p className="ds-note ds-note--warn me__note" role="alert"><I.Warn className="rz-icon" aria-hidden />More than 75% is ignored. The rest of this photo then trains several times harder in each spot. Paint less, or set the photo aside.</p>}
      {meta?.problem && <p className="ds-note ds-note--warn me__note"><I.Warn className="rz-icon" aria-hidden />{meta.problem}</p>}
      {kept === 'back' && dirty && <p className="ds-note me__note"><I.Info className="rz-icon" aria-hidden />Your unsaved paint from before is back.</p>}
      {kept === 'dropped' && <p className="ds-note ds-note--warn me__note"><I.Warn className="rz-icon" aria-hidden />Your unsaved paint from before was dropped: the picture or its saved areas changed since.</p>}
      {failure && (
        <div className="me__fail" role="alert">
          <p className="ds-err"><I.Error className="rz-icon" aria-hidden />Error: {failure.text}</p>
          {failure.kind === 'changed' && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={saving} onClick={() => { void saveOver() }}>Save mine over it</button>}
          {failure.kind !== 'other' && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={saving} onClick={reopen}>Open again, drop my paint</button>}
        </div>
      )}
      <div className="me__stage">
        {loadError && (
          <div className="me__fail" role="alert">
            <p className="ds-err"><I.Error className="rz-icon" aria-hidden />Error: {loadError}</p>
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => setTries((n) => n + 1)}>Try again</button>
          </div>
        )}
        {!meta && !loadError && <p className="rz-muted" role="status">Loading the picture.</p>}
        {meta && (
          <div className="me__frame" style={{ '--me-w': meta.width, '--me-h': meta.height } as CSSProperties}>
            {/* (the photo's own version in the address: a browser may show its old copy of a replaced one) */}
            <img src={`${imageUrl(id, name)}?v=${encodeURIComponent(meta.photo)}`} alt="" draggable={false} onError={() => setNoPicture(true)} />
            <canvas ref={canvas} width={meta.w} height={meta.h} aria-hidden />
            {cursor && <span className="me__cursor" aria-hidden style={{ left: `${(cursor.x / meta.w) * 100}%`, top: `${(cursor.y / meta.h) * 100}%`, width: `${((radius * 2) / meta.w) * 100}%` }} />}
            <div className="me__area" role="application" tabIndex={0} aria-label="Painting area" aria-describedby="me-keys" data-testid="paint-area"
              onPointerDown={down} onPointerMove={over} onPointerUp={up} onPointerCancel={up} onLostPointerCapture={up}
              onPointerLeave={() => { if (!live.current) setCursor(null) }} onKeyDown={areaKeys} />
          </div>
        )}
      </div>
      {noPicture && <p className="ds-err me__note" role="alert"><I.Error className="rz-icon" aria-hidden />This browser cannot show the picture.</p>}
      <p className="me__hint" id="me-keys">Drag with the mouse or a finger. With the painting area focused, arrow keys move the brush, Space or Enter paints a dot, and Shift with an arrow paints a line.</p>
      <div className="me__tools">
        <div className="me__tool">
          <div className="ds-tabs" role="group" aria-label="Tool">
            <button type="button" className="rz-chip" aria-pressed={tool === 'brush'} onClick={() => setTool('brush')}><I.Brush className="rz-icon" aria-hidden />Brush</button>
            <button type="button" className="rz-chip" aria-pressed={tool === 'eraser'} onClick={() => setTool('eraser')}><I.Eraser className="rz-icon" aria-hidden />Eraser</button>
          </div>
          <span className="ds-filter__hint">Brush paints, Eraser takes paint away. Keys B and E.</span>
        </div>
        <div className="me__tool me__tool--size">
          <label className="me__size"><span>Size {size}%</span>
            <input type="range" min={SIZE_MIN} max={SIZE_MAX} step={1} value={size} aria-label="Brush size" aria-valuetext={`${size} percent of the longer side`} onChange={(e) => setSize(Number(e.target.value))} />
          </label>
          <span className="ds-filter__hint">Width as a share of the longer side. Keys [ and ].</span>
        </div>
        <div className="me__tool">
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={locked || !undos} onClick={takeBack}><I.Undo2 className="rz-icon" aria-hidden />Undo</button>
          <span className="ds-filter__hint">Takes back one stroke. Ctrl+Z.</span>
        </div>
        <div className="me__tool">
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={locked || !painted} onClick={clear}><I.Trash className="rz-icon" aria-hidden />Clear</button>
          <span className="ds-filter__hint">Removes all paint. Undo brings it back.</span>
        </div>
      </div>
      {asking && (
        <Dialog title="Save the painted areas?" desc="They are not saved yet." onClose={() => setAsking(false)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setAsking(false)}>Keep painting</button>
            <button type="button" className="rz-btn rz-btn--secondary" onClick={leave}>Discard</button>
            <button type="button" className="rz-btn rz-btn--primary" onClick={() => { setAsking(false); if (meta) void put(meta, meta.stamp).then((ok) => { if (ok) leave() }) }}>Save and close</button>
          </>} />
      )}
    </div>
  )
}
