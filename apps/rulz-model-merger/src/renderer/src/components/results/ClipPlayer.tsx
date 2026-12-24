import { AlertTriangle, Loader2, Pause, Play, Volume2, VolumeX } from 'lucide-react'
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import type { GridCellRef, GridJob } from '@shared/grid'
import { errText, invoke } from '../../lib/api'
import { cellClip, clipProblems, clipTime, ClipPlayer, leaveScrubBar, openClip } from '../../lib/clips'
import { cn } from '../../lib/format'
import { IconButton } from '../ui'

interface LayerOptions {
  hidden?: boolean
  style?: CSSProperties
  className?: string
}
/** Draws the clip of one cell over its image. */
export type ClipLayer = (o?: LayerOptions) => ReactNode

interface LoadedClip {
  url: string | null
  error: string | null
  sound: boolean
}

/** The clip of one cell as a blob URL, fetched while the cell is on screen only. Null: the cell has none. */
function useClip(job: GridJob, cell: GridCellRef | null): LoadedClip | null {
  const clip = cellClip(job, cell)
  const [got, setGot] = useState<{ key: string; url: string | null; error: string | null } | null>(null)
  const key = clip ? `${job.id}/${clip.file}/${clip.bytes}` : null
  const file = clip?.file
  const id = job.id
  useEffect(() => {
    if (!key || !file) return
    return openClip(
      () => invoke('grid:clip', id, file),
      (url) => setGot({ key, url, error: null }),
      (e) => setGot({ key, url: null, error: errText(e) }),
      () => setGot(null)
    )
  }, [key, id, file])
  if (!clip) return null
  // What an earlier cell had is not shown.
  const mine = got?.key === key ? got : null
  return { url: mine?.url ?? null, error: mine?.error ?? null, sound: clip.sound === true }
}

const reducedMotion = (): boolean => typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

/**
 * The clips of the given cells, played from one control. `layers[i]` goes over the image of cell i, which stays below it: it
 * gives the size and is what is seen until the clip plays, or when it cannot. `hidden`: still played, in step, but not shown.
 */
export function useClips(
  job: GridJob,
  cells: [GridCellRef | null, GridCellRef | null],
  opts: { /** The cell that is heard. */ heard?: number; /** Something covers the clips. */ covered?: boolean } = {}
): { layers: ClipLayer[]; controls: ReactNode } {
  const clips = [useClip(job, cells[0]), useClip(job, cells[1])]
  const els = useRef<Array<HTMLVideoElement | null>>([null, null])
  const [playing, setPlaying] = useState(() => !reducedMotion())
  const [sound, setSound] = useState(false)
  const [broken, setBroken] = useState<Record<string, true>>({})
  const [at, setAt] = useState<{ time: number; duration: number } | null>(null)
  const player = useRef<ClipPlayer | null>(null)
  player.current ??= new ClipPlayer(playing)

  const urls = clips.map((c) => (c?.url && !broken[c.url] ? c.url : null))
  const [urlA, urlB] = urls
  const covered = opts.covered === true
  // Only one of the two is heard: the one that is looked at, or the other when that one has no sound.
  const withSound = [0, 1].filter((i) => urls[i] && clips[i]?.sound)
  const heard = withSound.includes(opts.heard ?? 0) ? (opts.heard ?? 0) : withSound[0]

  useEffect(() => {
    if (!urlA && !urlB) {
      setAt(null)
      return
    }
    const p = player.current as ClipPlayer
    let frame = 0
    const step = (): void => {
      const shown = els.current.filter((e) => e !== null)
      p.use(shown, sound && heard !== undefined ? els.current[heard] : null)
      p.playing = playing && !covered
      const now = p.tick()
      setAt((old) => (old && now && Math.abs(old.time - now.time) < 0.05 && old.duration === now.duration ? old : now))
      frame = requestAnimationFrame(step)
    }
    step()
    return () => cancelAnimationFrame(frame)
  }, [urlA, urlB, playing, covered, sound, heard])

  const layers = [0, 1].map((i): ClipLayer => ({ hidden = false, style, className } = {}) => {
    const url = urls[i]
    return url ? (
      <video
        key={url}
        ref={(el) => {
          els.current[i] = el
        }}
        src={url}
        muted
        playsInline
        preload="auto"
        aria-hidden="true"
        style={style}
        className={cn('pointer-events-none absolute inset-0 size-full', hidden && 'invisible', className)}
        onError={() => setBroken((b) => ({ ...b, [url]: true }))}
      />
    ) : null
  })

  const loading = clips.some((c) => c && !c.url && !c.error)
  const any = clips.some((c) => c !== null)
  const two = cells[0] !== null && cells[1] !== null
  const problems = clipProblems(clips.map((c) => ({ error: c?.error ?? null, broken: !!c?.url && !!broken[c.url] })), two)
  const missing = two && any && clips.some((c) => c === null)

  const controls = any ? (
    <div className="mt-2 space-y-1">
      {(urlA || urlB) && (
        <div className="flex items-center gap-2">
          <IconButton label={playing ? 'Pause' : 'Play'} disabled={!at} onClick={() => setPlaying(!playing)}>
            {playing ? <Pause size={16} /> : <Play size={16} />}
          </IconButton>
          <input
            type="range"
            aria-label="Position in the clip"
            aria-valuetext={at ? `${clipTime(at.time)} of ${clipTime(at.duration)}` : undefined}
            disabled={!at}
            min={0}
            max={at?.duration ?? 1}
            // About one frame for one press of an arrow key.
            step={0.05}
            value={at?.time ?? 0}
            onChange={(e) => {
              const time = Number(e.target.value)
              player.current?.seek(time)
              setAt((old) => (old ? { ...old, time } : old))
            }}
            // The arrow keys move the clip here, not to the next cell.
            onKeyDown={(e) => e.stopPropagation()}
            onPointerUp={(e) => leaveScrubBar(e.currentTarget)}
            className="h-9 min-w-0 flex-1 cursor-pointer accent-accent disabled:cursor-not-allowed disabled:opacity-40"
          />
          <span className="text-xs whitespace-nowrap text-muted tabular-nums">
            {clipTime(at?.time ?? 0)} / {clipTime(at?.duration ?? 0)}
          </span>
          {withSound.length > 0 && (
            <IconButton label={sound ? 'Turn sound off' : 'Turn sound on'} onClick={() => setSound(!sound)}>
              {sound ? <Volume2 size={16} /> : <VolumeX size={16} />}
            </IconButton>
          )}
        </div>
      )}
      {loading && (
        <p className="flex items-center justify-center gap-1.5 text-xs text-muted">
          <Loader2 size={14} className="animate-spin" />
          Loading clip
        </p>
      )}
      {problems.map((p) => (
        <p key={p} className="flex items-start gap-1.5 text-left text-xs text-warn-text">
          <AlertTriangle size={14} className="mt-px shrink-0" />
          {p}
        </p>
      ))}
      {missing && <p className="text-xs text-faint">{clips[0] ? 'B' : 'A'} has no clip; its image is shown.</p>}
      {two && sound && heard !== undefined && <p className="text-xs text-faint">You hear {heard === 1 ? 'B' : 'A'}.</p>}
    </div>
  ) : null

  return { layers, controls }
}
