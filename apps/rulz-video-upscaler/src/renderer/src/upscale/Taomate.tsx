// What TaoMate can be told: photos of who or what is in the video, words, and how much it redraws.
import { BookmarkPlus, ImagePlus, X } from 'lucide-react'
import type { Shot } from '@shared/geometry'
import { MAX_TAOMATE_PHOTOS, MAX_TAOMATE_TEXT, REPAINT, type Known, type Project, type TaomatePhoto } from '@shared/types'
import { useKeptFocus } from '../hooks'
import type { Store } from '../store'
import { LinkButton } from '../dialogs/Dialogs'
import { Slider } from '../ui/parts'
import { usePhotoDrop } from './photodrop'
import { UseKnown } from './UseKnown'

const repaintText = (share: number): string => (share < 0.45 ? 'A little' : share <= 0.7 ? 'Normal' : 'A lot')

function PhotoRow(props: { store: Store; photo: TaomatePhoto; number: number; shots: Shot[] }): React.JSX.Element {
  const { store, photo, number, shots } = props
  // A photo whose shot is gone counts for every shot, as in the engine.
  const shot = shots.some((s) => s.start === photo.shot) ? photo.shot : null
  const { over, drop } = usePhotoDrop(store, (file) => void store.replaceTaomatePhoto(photo.id, file))
  const name = photo.text || `photo ${number}`
  return (
    <li className="vu-taophoto" {...drop}>
      <div className={`vu-photo${over ? ' is-over' : ''}`}>
        <img src={photo.photo.url} alt="" />
        <span className="vu-photo__name" title={photo.photo.name}>{photo.photo.name}</span>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remember ${name} for other videos`} title="Remember it for other videos" onClick={() => store.openDialog({ kind: 'remember', given: { name: '', text: photo.text, photo: photo.photo } })}><BookmarkPlus className="rz-icon" aria-hidden /></button>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove ${name}`} title="Remove the photo" onClick={() => store.removeTaomatePhoto(photo.id)}><X className="rz-icon" aria-hidden /></button>
      </div>
      <input
        className="rz-input" type="text" maxLength={MAX_TAOMATE_TEXT} value={photo.text} placeholder="the woman in the red coat" aria-label={`Who or what is on photo ${number}`}
        onChange={(e) => store.patchTaomatePhoto(photo.id, { text: e.target.value })}
      />
      {shots.length > 1 && (
        <select className="rz-select" aria-label={`Shots for photo ${number}`} value={shot ?? ''} onChange={(e) => store.patchTaomatePhoto(photo.id, { shot: e.target.value === '' ? null : Number(e.target.value) })}>
          <option value="">In every shot</option>
          {shots.map((s, i) => <option key={s.start} value={s.start}>Only in shot {i + 1}</option>)}
        </select>
      )}
    </li>
  )
}

export function Taomate(props: { store: Store; project: Project; shots: Shot[]; known: Known[] }): React.JSX.Element {
  const { store, project, shots, known } = props
  const { photos, text, repaint } = project.taomate
  const { over, drop } = usePhotoDrop(store, (file) => void store.dropTaomatePhoto(file))
  const kept = useKeptFocus<HTMLElement>('.vu-taophoto input, .vu-photo--empty')
  return (
    <>
      <section className="vu-section" aria-labelledby="vu-tao-h" {...drop} {...kept}>
        <h2 id="vu-tao-h">Photos</h2>
        <p className="vu-hint">Sharp photos of the people and things in the video. TaoMate copies their real detail, so use only photos of people who agreed. You can also start without any.</p>
        {photos.length > 0 && <ul className="vu-taophotos">{photos.map((p, i) => <PhotoRow key={p.id} store={store} photo={p} number={i + 1} shots={shots} />)}</ul>}
        {photos.length < MAX_TAOMATE_PHOTOS ? (
          <button type="button" className={`vu-photo vu-photo--empty${over ? ' is-over' : ''}`} onClick={() => void store.pickTaomatePhoto()}>
            <ImagePlus className="rz-icon" aria-hidden />
            Add a photo, or drop one here
          </button>
        ) : <p className="vu-hint">TaoMate takes {MAX_TAOMATE_PHOTOS} photos at most.</p>}
        {photos.length < MAX_TAOMATE_PHOTOS && <UseKnown label="Add a remembered one" button="Add" known={known} fits={(k) => k.photo !== null} onUse={(k) => store.addKnownPhoto(k)} />}
      </section>
      <section className="vu-section">
        <div className="vu-field">
          <label className="vu-field__label" htmlFor="vu-tao-text">What happens in the video? (optional)</label>
          <textarea id="vu-tao-text" className="rz-input vu-text" rows={3} maxLength={2000} value={text} placeholder="A woman sings on a small stage at night" onChange={(e) => store.patchTaomate({ text: e.target.value })} />
        </div>
        <Slider
          label="How much it redraws" value={repaint} min={REPAINT.min} max={REPAINT.max} step={0.05} text={repaintText(repaint)} ends={['Less', 'More']}
          hint="More gives more new detail, and can change a face more. The light and the colors always stay those of your clip."
          onChange={(value) => store.patchTaomate({ repaint: Math.round(value * 100) / 100 })}
        />
      </section>
      <section className="vu-section">
        <p className="vu-hint">TaoMate draws with <b>MiniMax H3</b>. Its own files are for academic research and demonstration only, not for commercial use. <LinkButton store={store} link="h3-licence">The license</LinkButton></p>
      </section>
    </>
  )
}
