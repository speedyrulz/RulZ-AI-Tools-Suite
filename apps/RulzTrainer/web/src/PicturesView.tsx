import { useEffect, useMemo, useState } from 'react'
import * as I from './icons'
import { useKept } from './kept'
import { Viewer, ViewerItem } from './Viewer'
import { RemoteImg } from './RemoteFile'
import { groupInt, whenText } from './format'
import { pictureClarityText } from './clarityModel'
import type { PictureImage, PictureStep, Pictures } from './runTypes'
import type { Loaded } from './useRuns'

const COLS_KEY = 'rulz.samplecols'

function readCols(): number {
  try {
    const v = Number(localStorage.getItem(COLS_KEY))
    return v >= 2 && v <= 8 ? v : 4
  } catch {
    return 4
  }
}

export function scoreText(i: PictureImage): string {
  const parts: string[] = []
  if (i.combined != null) parts.push(`overall ${i.combined.toFixed(0)}%`)
  if (i.face != null) parts.push(`face ${i.face.toFixed(0)}%`)
  if (i.body != null) parts.push(`body ${i.body.toFixed(0)}%`)
  if (!parts.length && i.score != null) parts.push(`${i.score.toFixed(1)}%`)
  return parts.join(' | ')
}

function label(i: PictureImage, n: number, kind: 'sample' | 'probe'): string {
  if (kind === 'sample') return i.prompt ?? (i.prompt_index != null ? `Prompt ${i.prompt_index + 1}` : `Sample ${n + 1}`)
  return [i.person, i.kind ?? 'probe', i.seed != null ? `seed ${i.seed}` : ''].filter(Boolean).join(' ')
}

/** Images of a race grouped by configuration (side by side); everything else is one group. */
export function groupByRacer(images: PictureImage[]): { name: string; images: { image: PictureImage; n: number }[] }[] {
  const groups = new Map<string, { image: PictureImage; n: number }[]>()
  images.forEach((image, n) => {
    const k = image.racer ?? ''
    groups.set(k, [...(groups.get(k) ?? []), { image, n }])
  })
  return [...groups.entries()].map(([name, list]) => ({ name, images: list }))
}

function Gallery(props: { title: string; kind: 'sample' | 'probe'; steps: PictureStep[]; empty: string; cols: number; /** The run, so the step looked at comes back with the page. */ run?: string }) {
  const { steps, kind } = props
  const kk = `run:${props.run ?? ''}:pictures:${kind}`
  const [follow, setFollow] = useKept(`${kk}:follow`, true)
  const [pick, setPick] = useKept<number | null>(`${kk}:pick`, null)
  const [at, setAt] = useState<number | null>(null)
  const newest = steps.length - 1
  const idx = follow || pick == null || pick > newest ? newest : pick
  const cur: PictureStep | undefined = steps[idx]
  useEffect(() => {
    setAt(null)
  }, [idx])
  const items = useMemo<ViewerItem[]>(
    () => (cur?.images ?? []).map((i, n) => ({
      url: i.url, media: i.media, caption: `${[i.racer, label(i, n, kind)].filter(Boolean).join(' ')}, step ${groupInt(cur?.step ?? 0)}`, score: [scoreText(i), pictureClarityText(i)].filter(Boolean).join(' | ') || undefined
    })),
    [cur, kind]
  )
  const go = (n: number) => {
    setPick(Math.max(0, Math.min(newest, n)))
    setFollow(false)
  }
  const groups = groupByRacer(cur?.images ?? [])
  const raced = groups.length > 1 || (groups[0]?.name ?? '') !== ''
  return (
    <section className="rp-card pv-gal" aria-label={props.title}>
      <div className="rp-card__h">
        <h2>{props.title}</h2>
        {cur && <span className="rz-muted rp-small">{cur.summary}</span>}
        <span className="grow" />
        {steps.length > 0 && (
          <div className="pv-nav">
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Previous step" disabled={idx <= 0} onClick={() => go(idx - 1)}><I.ChevronLeft className="rz-icon" aria-hidden /></button>
            <select className="rz-select pv-step" aria-label={`${props.title}: step`} value={idx} onChange={(e) => go(Number(e.target.value))}>
              {steps.map((s, n) => <option key={s.step} value={n}>{`Step ${groupInt(s.step)}${n === newest ? ' (newest)' : ''}`}</option>)}
            </select>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Next step" disabled={idx >= newest} onClick={() => go(idx + 1)}><I.ChevronRight className="rz-icon" aria-hidden /></button>
            <button type="button" className="rz-chip" aria-pressed={follow && idx === newest} title="Show the newest step and follow new ones" onClick={() => { setFollow(true); setPick(null) }}>Newest</button>
          </div>
        )}
      </div>
      {steps.length > 1 && (
        <input className="pv-slider" type="range" min={0} max={newest} value={idx} aria-label={`${props.title}: step slider`} onChange={(e) => go(Number(e.target.value))} />
      )}
      {!cur ? (
        <div className="rp-empty"><I.Image className="rz-icon" aria-hidden /><span>{props.empty}</span></div>
      ) : (
        <div className={raced ? 'pv-race' : undefined}>
          {groups.map((g) => (
            <div key={g.name} className="pv-col">
              {raced && <div className="rp-grplabel">{g.name || 'winner'}</div>}
              <div className="pv-grid" style={{ ['--pv-cols' as string]: raced ? 2 : props.cols }}>
                {g.images.map(({ image, n }) => (
                  <figure key={image.url} className="pv-fig">
                    <button type="button" className="rp-pic" aria-label={`${label(image, n, kind)}, step ${cur.step}`} onClick={() => setAt(n)}>
                      <RemoteImg url={image.poster ?? image.url} />
                      {(image.media === 'video' || image.media === 'clip') && <span className="rp-pic__cap">{image.media}</span>}
                    </button>
                    <figcaption className="pv-cap">
                      <span>{label(image, n, kind)}</span>
                      {scoreText(image) && <span className="rz-faint">{scoreText(image)}</span>}
                      {pictureClarityText(image) && <span className="rz-faint" title="Clarity: how crisp this picture is, higher is crisper">{pictureClarityText(image)}</span>}
                    </figcaption>
                  </figure>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
      {at != null && <Viewer items={items} index={at} onIndex={setAt} onClose={() => setAt(null)} />}
    </section>
  )
}

export function PicturesView({ pictures, state, sampleEvery, id }: { pictures: Loaded<Pictures>; state: string; sampleEvery: number | null; id?: string }) {
  const [cols, setCols] = useState(readCols)
  const [at, setAt] = useState<number | null>(null)
  const d = pictures.data
  const newest = d?.newest ?? []
  const items = useMemo<ViewerItem[]>(() => newest.map((n) => ({ url: n.url, media: n.media === 'video' || n.media === 'clip' ? n.media : 'image', caption: n.name, score: n.score != null ? `${n.score.toFixed(1)}%` : undefined })), [newest])
  if (state === 'queued') return <div className="rp-empty rp-empty--page"><I.Clock className="rz-icon" aria-hidden /><span>Pictures appear when the run starts.</span></div>
  if (!pictures.loaded) return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>Loading the pictures.</span></div>
  if (pictures.error && !d) return <div className="rp-empty rp-empty--page"><I.Error className="rz-icon" aria-hidden /><span>The pictures could not be read: {pictures.error}</span></div>
  if (!d || d.source === 'none') return <div className="rp-empty rp-empty--page"><I.Image className="rz-icon" aria-hidden /><span>This run kept no pictures.</span></div>
  const setColsKept = (n: number) => {
    setCols(n)
    try {
      localStorage.setItem(COLS_KEY, String(n))
    } catch {
      /* blocked storage */
    }
  }
  return (
    <div className="pv">
      {d.source === 'kept' && <p className="rz-muted rp-small pv-note"><I.Info className="rz-icon" aria-hidden /> The run's folder is gone: these are the probe pictures kept with its record. Samples were not kept.</p>}
      <Gallery run={id} title="Probe pictures" kind="probe" steps={d.probes} cols={cols} empty="Probe pictures appear after the first likeness probe." />
      <Gallery run={id} title="Sample pictures" kind="sample" steps={d.samples} cols={cols} empty={sampleEvery ? `Samples appear every ${groupInt(sampleEvery)} steps.` : 'Samples appear every "Sample every" steps.'} />
      {newest.length > 0 && (
        <section className="rp-card pv-gal" aria-label="Newest sample files">
          <div className="rp-card__h">
            <h2>Newest sample files</h2>
            <span className="rz-muted rp-small">{newest.length} newest, newest first</span>
            <span className="grow" />
            <label className="pv-cols rp-small">Pictures per row
              <select className="rz-select pv-colsel" value={cols} onChange={(e) => setColsKept(Number(e.target.value))}>
                {[2, 3, 4, 5, 6, 8].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
          </div>
          <div className="pv-grid" style={{ ['--pv-cols' as string]: cols }}>
            {newest.map((n, i) => (
              <figure key={n.url} className="pv-fig">
                <button type="button" className="rp-pic" aria-label={n.name} onClick={() => setAt(i)}>
                  <RemoteImg url={n.poster ?? n.url} />
                  {(n.media === 'video' || n.media === 'clip') && <span className="rp-pic__cap">{n.media}</span>}
                </button>
                <figcaption className="pv-cap"><span>{n.name}</span><span className="rz-faint">{whenText(n.modified)}{n.score != null ? ` | ${n.score.toFixed(1)}%` : ''}</span></figcaption>
              </figure>
            ))}
          </div>
          {at != null && <Viewer items={items} index={at} onIndex={setAt} onClose={() => setAt(null)} />}
        </section>
      )}
    </div>
  )
}
