import { useEffect, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { useKept } from './kept'
import {
  captureLabel, colorize, Field, LEARNED_AS, LEARNED_AS_HINTS, LearnedAs, mapScale, MapsAnswer, mapSeries, MAP_HINTS, MAP_KINDS, MapKind, noMapNote, sigmaLabel
} from './mapsModel'
import { CheckBox } from './ui'
import type { Loaded } from './useRuns'

/** The picture with the map over it: the picture in grey (or colour), the map's colours blended in by value. */
function Overlay(props: { url: string; field: Field | null; kind: MapKind; top: number; opacity: number; smooth: boolean; colour: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    setFailed(false)
    const el = new Image()
    el.onload = () => setImg(el)
    el.onerror = () => setFailed(true)
    el.src = props.url
  }, [props.url])
  useEffect(() => {
    const c = canvas.current
    if (!c || !img) return
    const w = Math.min(768, img.naturalWidth || 768)
    const h = Math.max(1, Math.round(((img.naturalHeight || 768) * w) / Math.max(1, img.naturalWidth || 768)))
    c.width = w
    c.height = h
    const ctx = c.getContext('2d')
    if (!ctx) return
    ctx.imageSmoothingEnabled = true
    ctx.drawImage(img, 0, 0, w, h)
    if (!props.colour) {
      const d = ctx.getImageData(0, 0, w, h)
      for (let i = 0; i < d.data.length; i += 4) {
        const g = 0.299 * d.data[i] + 0.587 * d.data[i + 1] + 0.114 * d.data[i + 2]
        d.data[i] = d.data[i + 1] = d.data[i + 2] = g
      }
      ctx.putImageData(d, 0, 0)
    }
    if (props.field) {
      const small = document.createElement('canvas')
      small.width = props.field.w
      small.height = props.field.h
      const sctx = small.getContext('2d')
      if (sctx) {
        const rgba = colorize(props.field, props.kind, props.top, props.opacity)
        sctx.putImageData(new ImageData(rgba, props.field.w, props.field.h), 0, 0)
        ctx.imageSmoothingEnabled = props.smooth
        ctx.drawImage(small, 0, 0, w, h)
      }
    }
  }, [img, props.field, props.kind, props.top, props.opacity, props.smooth, props.colour])
  if (failed) return <div className="rp-empty"><I.Error className="rz-icon" aria-hidden /><span>The picture could not be loaded.</span></div>
  return <canvas ref={canvas} className="mv-canvas" role="img" aria-label="Training map over its picture" />
}

export function MapsView({ maps, state, id }: { maps: Loaded<MapsAnswer>; state: string; id?: string }) {
  const d = maps.data
  // what was chosen (the probe, the kind, the level, the look) comes back with the page; where in the series it stands does not
  const kk = `run:${id ?? ''}:maps`
  const [probe, setProbe] = useKept(`${kk}:probe`, '')
  const [kindSel, setKindSel] = useKept(`${kk}:kind`, 'learned')
  const [level, setLevel] = useKept(`${kk}:level`, 'all')
  const [how, setHow] = useKept<LearnedAs>(`${kk}:how`, 'amount')
  const [at, setAt] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const [smooth, setSmooth] = useKept(`${kk}:smooth`, true)
  const [colour, setColour] = useKept(`${kk}:colour`, false)
  const [opacity, setOpacity] = useKept(`${kk}:opacity`, 1)
  const caps = d?.captures ?? []
  const probes = d?.probes ?? []
  const words = d?.words ?? []
  const probeId = probes.some((p) => p.id === probe) ? probe : (probes[0]?.id ?? '')
  const kind: MapKind = kindSel.startsWith('attn') ? 'attn' : (kindSel as MapKind)
  const word = kindSel.startsWith('attn:') ? kindSel.slice(5) : ''
  const last = Math.max(0, caps.length - 1)
  const idx = at == null ? last : Math.min(at, last)
  const learnedHow: LearnedAs = kind === 'learned' ? how : 'amount'
  const series = useMemo(() => (probeId ? mapSeries(caps, probeId, kind, level, word, learnedHow) : []), [caps, probeId, kind, level, word, learnedHow])
  const top = useMemo(() => mapScale(series, kind, learnedHow), [series, kind, learnedHow])
  useEffect(() => {
    if (!playing) return
    const t = setInterval(() => {
      setAt((a) => {
        const n = (a ?? last) + 1
        if (n > last) {
          setPlaying(false)
          return last
        }
        return n
      })
    }, 700)
    return () => clearInterval(t)
  }, [playing, last])

  if (state === 'queued') return <div className="rp-empty rp-empty--page"><I.Clock className="rz-icon" aria-hidden /><span>Training maps appear when the run starts, if they are switched on.</span></div>
  if (!maps.loaded) return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>Loading the training maps.</span></div>
  if (maps.error && !d) return <div className="rp-empty rp-empty--page"><I.Error className="rz-icon" aria-hidden /><span>The maps could not be read: {maps.error}</span></div>
  if (!d || !caps.length || !probes.length) {
    return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>This run has no training maps. Turn on Training maps (Train, Previews and saving) before a run: a few training pictures are checked before training and about once an epoch.</span></div>
  }
  const probeRec = probes.find((p) => p.id === probeId)
  const field = series[idx] ?? null
  const kinds: [string, string][] = Object.entries(MAP_KINDS)
  if (words.length > 1) {
    const i = kinds.findIndex(([k]) => k === 'attn')
    kinds.splice(i, 1, ['attn', 'Trigger word: all'], ...words.map((w): [string, string] => [`attn:${w}`, `Trigger word: ${w}`]))
  }
  const note = noMapNote(kind, idx, !!field)
  const bleed = caps[idx]?.bleed
  return (
    <div className="mv">
      <p className="cv-hint">{d.source === 'kept' ? 'The run\'s folder is gone: these are the maps kept with its record. ' : ''}{caps.length} {caps.length === 1 ? 'capture' : 'captures'} of {probes.length} {probes.length === 1 ? 'picture' : 'pictures'}. They only observe: training is the same with them on.</p>
      <div className="mv-controls">
        <label className="mv-f"><span className="rz-faint">Picture</span>
          <select className="rz-select" value={probeId} onChange={(e) => setProbe(e.target.value)}>
            {probes.map((p) => <option key={p.id} value={p.id}>{`${Number(p.id) + 1}. ${(p.source ?? p.image ?? '').split(/[\\/]/).pop() ?? ''}${p.pair ? ' (side-by-side pair)' : ''}`}</option>)}
          </select>
        </label>
        <label className="mv-f"><span className="rz-faint">Map</span>
          <select className="rz-select" value={kindSel} onChange={(e) => setKindSel(e.target.value)}>
            {kinds.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
        </label>
        <label className="mv-f"><span className="rz-faint">{d.sigma_labels ? 'Hidden' : 'Noise'}</span>
          <select className="rz-select" value={level} onChange={(e) => setLevel(e.target.value)}>
            <option value="all">All levels</option>
            {d.sigmas.map((s) => <option key={s} value={String(s)}>{sigmaLabel(String(s), d.sigma_labels)}</option>)}
          </select>
        </label>
        {kind === 'learned' && (
          <label className="mv-f"><span className="rz-faint">Learned, measured as</span>
            <select className="rz-select" value={how} onChange={(e) => setHow(e.target.value as LearnedAs)}>
              {Object.entries(LEARNED_AS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select>
          </label>
        )}
      </div>
      <div className="mv-controls">
        <button type="button" className="rz-iconbtn" aria-label={playing ? 'Pause' : 'Play through the captures'} title={playing ? 'Pause' : 'Play through the captures'} onClick={() => { if (!playing && idx >= last) setAt(0); setPlaying(!playing) }}>
          {playing ? <I.Pause className="rz-icon" aria-hidden /> : <I.Play className="rz-icon" aria-hidden />}
        </button>
        <input className="mv-slider" type="range" min={0} max={last} value={idx} aria-label="Capture" onChange={(e) => { setPlaying(false); setAt(Number(e.target.value)) }} />
        <span className="rz-tnum rp-small">{captureLabel(caps[idx])} ({idx + 1} of {caps.length})</span>
        <span className="grow" />
        <div className="rz-check mv-sw"><CheckBox checked={smooth} onChange={() => setSmooth(!smooth)} label="Smooth" /><span className="rz-check__label">Smooth</span></div>
        <div className="rz-check mv-sw"><CheckBox checked={colour} onChange={() => setColour(!colour)} label="Colour picture" /><span className="rz-check__label">Colour picture</span></div>
        <label className="mv-f mv-op"><span className="rz-faint">Map opacity</span><input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} /></label>
      </div>
      <p className="cv-hint">{note || (MAP_HINTS[kind] + (kind === 'learned' ? (LEARNED_AS_HINTS[how] ?? '') : ''))}</p>
      {bleed != null && <p className="cv-sum rz-tnum">Without the trigger word the LoRA acts x{bleed.toFixed(2)} as much (0 is tied to the trigger, 1 acts the same without it).</p>}
      <div className="mv-stage">
        {probeRec?.url ? <Overlay url={probeRec.url} field={field} kind={kind} top={top} opacity={opacity} smooth={smooth} colour={colour} /> : <div className="rp-empty"><I.Image className="rz-icon" aria-hidden /><span>The picture for this map is missing.</span></div>}
      </div>
    </div>
  )
}
