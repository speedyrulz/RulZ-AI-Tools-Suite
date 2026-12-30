// The shots of the video as a strip of small pictures. A tick means that the shot is rendered.
import { useEffect, useRef } from 'react'
import { Check, Combine, LoaderCircle, ScanSearch, Scissors } from 'lucide-react'
import type { Shot } from '@shared/geometry'
import type { OpenSource, Project } from '@shared/types'
import { useFromFrame } from '../hooks'
import { countText, lengthText } from '../lib/format'
import { usesShots } from '../lib/jobtext'
import { isIncluded, pictureFrame, shotAt } from '../lib/shots'
import type { Store } from '../store'

export function Shots(props: { store: Store; source: OpenSource; project: Project; shots: Shot[]; thumbs: Record<number, string | null> }): React.JSX.Element {
  const { store, source, project, shots, thumbs } = props
  const { info, looking } = source
  const current = useFromFrame(store.player, (f) => shotAt(shots, f))
  const list = useRef<HTMLUListElement>(null)
  useEffect(() => {
    const item = list.current?.children[current] as HTMLElement | undefined
    item?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [current])
  const choose = usesShots(project.mode)
  const out = choose ? shots.filter((s) => !isIncluded(project, s)).length : 0
  const several = shots.length > 1
  const title = looking ? 'Looking for the cuts' : several ? `${countText(shots.length, 'shot')}${out > 0 ? `, ${out} left out` : ''}` : 'One shot'
  return (
    <section className="vu-shots" aria-label="Shots">
      <div className="vu-shots__head">
        <h2 className="vu-shots__title" role="status">{looking && <LoaderCircle className="rz-icon vu-spin" aria-hidden />}{title}</h2>
        <span className="vu-grow" />
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={looking} title="The frame on the stage becomes the first one of a new shot (C)" onClick={() => store.cutHere()}><Scissors className="rz-icon" aria-hidden />Cut here</button>
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={looking || current === 0} title="Join this shot with the one before it" onClick={() => store.removeCut()}><Combine className="rz-icon" aria-hidden />Remove cut</button>
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={looking} title="Finds the cuts anew and forgets your corrections" onClick={() => void store.findCuts()}><ScanSearch className="rz-icon" aria-hidden />Look for cuts again</button>
      </div>
      {several ? (
        <ul className="vu-shots__list" ref={list}>
          {shots.map((shot, i) => {
            const picture = thumbs[pictureFrame(shot)]
            const on = !choose || isIncluded(project, shot)
            return (
              <li key={shot.start} className={`vu-shot${on ? '' : ' is-out'}`} aria-current={i === current ? 'true' : undefined}>
                <button type="button" className="vu-shot__go" aria-label={`Shot ${i + 1}, ${lengthText((shot.end - shot.start) / info.fps)}. Go to it.`} onClick={() => store.player.seek(shot.start)}>
                  <span className="vu-shot__pic">{picture && <img src={picture} alt="" draggable={false} />}</span>
                  <span className="vu-shot__text"><b>{i + 1}</b><span>{lengthText((shot.end - shot.start) / info.fps)}</span></span>
                </button>
                {choose && (
                  <button type="button" role="checkbox" className="rz-check__box vu-shot__tick" aria-checked={on} aria-label={`Render shot ${i + 1}`} title={on ? 'Leave this shot out' : 'Render this shot'} onClick={() => store.toggleShot(shot.start)}>
                    {on && <Check className="rz-icon" aria-hidden />}
                  </button>
                )}
              </li>
            )
          })}
        </ul>
      ) : (
        <p className="vu-hint vu-shots__one">
          {looking ? 'You can already add boxes. The shots appear here in a moment.' : !project.cuts ? 'The cuts could not be looked for. Press Look for cuts again.' : 'No cuts were found. If there is one, go to the first frame after it and press Cut here.'}
        </p>
      )}
    </section>
  )
}
