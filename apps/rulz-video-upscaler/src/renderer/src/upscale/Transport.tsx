// Under the stage: the time bar with the cuts and the places of the chosen box, play, single frames, and "Add box".
import { Pause, Play, SquareDashedMousePointer, StepBack, StepForward, Volume2, VolumeX, X } from 'lucide-react'
import type { CSSProperties } from 'react'
import type { Shot } from '@shared/geometry'
import type { Box, SourceInfo } from '@shared/types'
import { usePlayer } from '../hooks'
import { keysIn, MANY_KEYS } from '../lib/boxes'
import { timeText } from '../lib/format'
import { shotAt } from '../lib/shots'
import type { Store } from '../store'

export function AddBoxButton(props: { store: Store; adding: boolean }): React.JSX.Element {
  const { store, adding } = props
  return (
    <button type="button" className={`rz-btn rz-btn--sm ${adding ? 'rz-btn--outline' : 'rz-btn--secondary'}`} aria-pressed={adding} title={adding ? 'Stop adding a box (Esc)' : 'Add a box (B)'} onClick={(e) => store.pressAdd(e.detail === 0)}>
      {adding ? <X className="rz-icon" aria-hidden /> : <SquareDashedMousePointer className="rz-icon" aria-hidden />}
      {adding ? 'Cancel' : 'Add box'}
    </button>
  )
}

export function Transport(props: { store: Store; info: SourceInfo; shots: Shot[]; box: Box | null; adding: boolean; canBox: boolean; canPlay: boolean }): React.JSX.Element {
  const { store, info, shots, box, adding, canBox, canPlay } = props
  const { player } = store
  const { frame, playing, muted } = usePlayer(player)
  const last = Math.max(info.frames - 1, 1)
  const at = (f: number): string => `${(f / last) * 100}%`
  const shot = shots[shotAt(shots, frame)]
  const keys = box?.moves && shot ? keysIn(box, shot) : []
  return (
    <div className={`vu-transport${box?.moves ? ' is-counting' : ''}`}>
      <div className="vu-scrub">
        <input
          type="range"
          className="vu-range"
          data-frames
          min={0}
          max={last}
          step={1}
          value={frame}
          aria-label="Position in the video"
          aria-valuetext={`Frame ${frame + 1} of ${info.frames}, ${timeText(frame / info.fps)}`}
          style={{ '--fill': at(frame) } as CSSProperties}
          onChange={(e) => player.seek(Number(e.target.value))}
        />
        <div className="vu-scrub__marks" aria-hidden>
          {shots.slice(1).map((s) => <i key={s.start} className="vu-scrub__cut" style={{ left: at(s.start) }} />)}
          {keys.length > MANY_KEYS && <i className="vu-scrub__path" style={{ left: at(keys[0] as number), right: `calc(100% - ${at(keys[keys.length - 1] as number)})` }} />}
          {keys.filter((k) => keys.length <= MANY_KEYS || k === frame).map((k) => <i key={`k${k}`} className={`vu-key${k === frame ? ' is-here' : ''}`} style={{ left: at(k) }} />)}
        </div>
      </div>
      <div className="vu-transport__row">
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="One frame back" title="One frame back (Left)" onClick={() => player.step(-1)}><StepBack className="rz-icon" aria-hidden /></button>
        <button type="button" className="rz-iconbtn vu-play" aria-label={playing ? 'Pause' : 'Play'} title={playing ? 'Pause (Space)' : 'Play (Space)'} disabled={!canPlay} onClick={() => player.toggle()}>
          {playing ? <Pause className="rz-icon" aria-hidden /> : <Play className="rz-icon" aria-hidden />}
        </button>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="One frame forward" title="One frame forward (Right)" onClick={() => player.step(1)}><StepForward className="rz-icon" aria-hidden /></button>
        {info.audio && (
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={muted ? 'Turn the sound on' : 'Turn the sound off'} title={muted ? 'Sound on' : 'Sound off'} onClick={() => player.setMuted(!muted)}>
            {muted ? <VolumeX className="rz-icon" aria-hidden /> : <Volume2 className="rz-icon" aria-hidden />}
          </button>
        )}
        <span className="vu-time"><b>{timeText(frame / info.fps)}</b> of {timeText(info.frames / info.fps)}</span>
        <span className="vu-time vu-time--frame">Frame {frame + 1} of {info.frames}</span>
        <span className="vu-grow" />
        {canBox && <AddBoxButton store={store} adding={adding} />}
      </div>
    </div>
  )
}
