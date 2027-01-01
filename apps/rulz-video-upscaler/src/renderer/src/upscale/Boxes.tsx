// The boxes of the shot on the stage: the list, and everything one box can be told.
import { useEffect, useRef, useState } from 'react'
import { BookmarkPlus, ChevronDown, Copy, ImagePlus, ScanFace, Trash2, X } from 'lucide-react'
import type { Shot } from '@shared/geometry'
import type { Box, Known, OpenSource, Project } from '@shared/types'
import { useFromFrame, useKeptFocus } from '../hooks'
import { boxesIn, keysIn, MANY_KEYS } from '../lib/boxes'
import { shotAt } from '../lib/shots'
import { maxBox, MIN_BOX } from '../lib/stage'
import type { State, Store } from '../store'
import { Progress, Slider, Switch } from '../ui/parts'
import { usePhotoDrop } from './photodrop'
import { AddBoxButton } from './Transport'
import { UseKnown } from './UseKnown'

const trustText = (trust: number): string => (trust >= 0.975 ? 'Closest' : trust >= 0.8 ? 'Close' : trust >= 0.6 ? 'Freer' : 'Freest')

function PhotoField(props: { store: Store; box: Box }): React.JSX.Element {
  const { store, box } = props
  const { over, drop } = usePhotoDrop(store, (file) => void store.dropPhoto(box.id, file))
  const empty = !box.photo && box.text.trim() === ''
  return (
    <div className="vu-field">
      <span className="vu-field__label" id={`photo-${box.id}`}>A photo of it</span>
      {box.photo ? (
        <div className={`vu-photo${over ? ' is-over' : ''}`} {...drop}>
          <img src={box.photo.url} alt="" />
          <span className="vu-photo__name" title={box.photo.name}>{box.photo.name}</span>
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-label="Change the photo" onClick={() => void store.pickPhoto(box.id)}>Change</button>
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Remove the photo" title="Remove the photo" onClick={() => store.patchBox(box.id, { photo: null })}><X className="rz-icon" aria-hidden /></button>
        </div>
      ) : (
        <button type="button" className={`vu-photo vu-photo--empty${over ? ' is-over' : ''}`} aria-describedby={`photo-${box.id}`} {...drop} onClick={() => void store.pickPhoto(box.id)}>
          <ImagePlus className="rz-icon" aria-hidden />
          Add a photo, or drop one here
        </button>
      )}
      <p className="vu-hint">Use a photo of a person only if they agreed.</p>
      <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm vu-start" disabled={empty} title={empty ? 'Add a few words or a photo first' : undefined} onClick={() => store.openDialog({ kind: 'remember', given: { name: box.name, text: box.text, photo: box.photo } })}>
        <BookmarkPlus className="rz-icon" aria-hidden />Remember it for other videos
      </button>
    </div>
  )
}

/** The box goes with a face by itself. */
export function FollowFace(props: { store: Store; box: Box; source: OpenSource; note: string | null }): React.JSX.Element {
  const { store, box, note, source: { following, looking } } = props
  const mine = following?.box === box.id
  const wait = looking ? 'Wait until the cuts are found' : following && !mine ? 'Another box is being followed' : undefined
  // Enter that is still held would start and cancel in turns.
  const once = (e: React.KeyboardEvent): void => {
    if (e.key === 'Enter' && e.repeat) e.preventDefault()
  }
  return (
    <div className="vu-followface" onKeyDown={once}>
      {mine ? (
        <>
          <div className="vu-row">
            <span className="vu-hint vu-grow">Following the face</span>
            <span className="vu-hint" aria-hidden>{Math.floor(following.share * 100)} %</span>
            <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => store.stopFollowing()}>Cancel</button>
          </div>
          <Progress label="Following the face" share={following.share} />
        </>
      ) : (
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm vu-start" aria-describedby={`face-${box.id}`} disabled={!!wait} title={wait} onClick={() => void store.followFace(box.id)}>
          <ScanFace className="rz-icon" aria-hidden />Follow the face
        </button>
      )}
      <p className={note && !mine ? 'vu-hint' : 'vu-sr'} role="status">{mine ? 'Following the face' : note}</p>
      <p className="vu-hint" id={`face-${box.id}`}>Put the box on a face, and it goes with it through the whole shot. Signs and objects have to be placed by hand.</p>
    </div>
  )
}

/** So many places that a list of them helps nobody. */
function ManyKeys(props: { store: Store; box: Box; keys: number[]; here: number }): React.JSX.Element {
  const { store, box, keys, here } = props
  return (
    <>
      <p className="vu-hint">The box has {keys.length} places, from frame {(keys[0] as number) + 1} to {(keys[keys.length - 1] as number) + 1}. Drag it where it is off: the places close by move along.</p>
      <div className="vu-row">
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" title="Forget all other places" onClick={() => store.keepPlace(box.id)}>Keep only this place</button>
        {here >= 0 && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => store.dropKey(box.id, here)}>Remove the place on frame {here + 1}</button>}
      </div>
    </>
  )
}

function Follow(props: { store: Store; box: Box; source: OpenSource; shot: Shot; note: string | null }): React.JSX.Element {
  const { store, box, source, shot, note } = props
  const keys = keysIn(box, shot)
  const kept = useKeptFocus<HTMLDivElement>('.vu-followface button')
  const here = useFromFrame(store.player, (f) => keys.includes(f) ? f : -1)
  return (
    <div className="vu-field" {...kept}>
      <Switch label="Follows it" hint="For things that move." on={box.moves} onChange={(on) => store.setMoves(box.id, on)} />
      <FollowFace store={store} box={box} source={source} note={note} />
      {box.moves && keys.length > MANY_KEYS && <ManyKeys store={store} box={box} keys={keys} here={here} />}
      {box.moves && keys.length <= MANY_KEYS && (
        <>
          <p className="vu-hint">{keys.length < 2 ? 'Go to another frame and drag the box onto the same thing. The box glides from one place to the next.' : 'The box glides between these frames. Drag it on any frame to add one.'}</p>
          <ul className="vu-keys" aria-label="Places of the box">
            {keys.map((k) => (
              <li key={k} className={`vu-keychip${k === here ? ' is-here' : ''}`}>
                <button type="button" aria-label={`Go to frame ${k + 1}`} aria-current={k === here ? 'true' : undefined} onClick={() => store.player.seek(k)}><i className="vu-key" aria-hidden />{k + 1}</button>
                {keys.length > 1 && <button type="button" className="vu-keychip__x" aria-label={`Remove the place on frame ${k + 1}`} title="Remove this place" onClick={() => store.dropKey(box.id, k)}><X className="rz-icon" aria-hidden /></button>}
              </li>
            ))}
          </ul>
          {keys.length < 2 && shot.end - 1 > shot.start && (
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm vu-start" onClick={() => store.player.seek(shot.end - 1)}>Go to the last frame of the shot</button>
          )}
        </>
      )}
    </div>
  )
}

function CopyTo(props: { store: Store; box: Box; shots: Shot[]; index: number }): React.JSX.Element {
  const { store, box, shots, index } = props
  const others = shots.map((_s, i) => i).filter((i) => i !== index)
  const [to, setTo] = useState(others[0] ?? 0)
  const target = others.includes(to) ? to : (others[0] ?? 0)
  return (
    <div className="vu-copy">
      <select className="rz-select" aria-label="Shot to copy the box to" value={target} onChange={(e) => setTo(Number(e.target.value))}>
        {others.map((i) => <option key={i} value={i}>Shot {i + 1}</option>)}
      </select>
      <button type="button" className="rz-btn rz-btn--secondary" onClick={() => store.copyBox(box.id, target)}><Copy className="rz-icon" aria-hidden />Copy there</button>
    </div>
  )
}

function BoxEditor(props: { store: Store; box: Box; source: OpenSource; project: Project; shots: Shot[]; index: number; known: Known[]; note: string | null }): React.JSX.Element {
  const { store, box, source, project, shots, index, known, note } = props
  const shot = shots[index] as Shot
  return (
    <div className="vu-boxedit">
      <div className="vu-field">
        <label className="vu-field__label" htmlFor={`name-${box.id}`}>Name</label>
        <input id={`name-${box.id}`} className="rz-input" type="text" maxLength={60} value={box.name} spellCheck={false} onChange={(e) => store.patchBox(box.id, { name: e.target.value })} />
      </div>
      <UseKnown label="Use a remembered one" button="Use it" known={known} fits={(k) => k.text !== '' || k.photo !== null} onUse={(k) => store.useKnown(box.id, k)} />
      <div className="vu-field">
        <label className="vu-field__label" htmlFor={`text-${box.id}`}>What is it, in a few words?</label>
        <textarea id={`text-${box.id}`} className="rz-input vu-text" rows={3} maxLength={2000} value={box.text} placeholder="A round green sign with white letters" onChange={(e) => store.patchBox(box.id, { text: e.target.value })} />
      </div>
      <PhotoField store={store} box={box} />
      <Slider label="Size of the box" value={box.size} min={MIN_BOX} max={maxBox(source.info)} step={0.01} text={`${Math.round(box.size * 100)} %`} onChange={(size) => store.patchBox(box.id, { size })} />
      <Slider
        label="Keep to the video" value={box.trust} min={0.4} max={1} step={0.05} text={trustText(box.trust)} ends={['Freer', 'Closer']}
        hint={project.faithful && (box.trust < 0.975 || box.photo)
          ? `Stay true to the ${source.info.kind === 'image' ? 'picture' : 'clip'} is on and takes back what changes much. Switch it off above to see all of it.`
          : 'Leave it at Closer. Go down only when the result keeps something you do not want.'}
        onChange={(trust) => store.patchBox(box.id, { trust: Math.round(trust * 100) / 100 })}
      />
      {source.info.kind === 'video' && <Follow store={store} box={box} source={source} shot={shot} note={note} />}
      {shots.length > 1 && <CopyTo store={store} box={box} shots={shots} index={index} />}
      <button type="button" className="rz-btn rz-btn--ghost vu-start" title="Remove this box (Delete)" onClick={() => store.removeBox(box.id)}><Trash2 className="rz-icon" aria-hidden />Remove this box</button>
    </div>
  )
}

export function Boxes(props: { store: Store; source: OpenSource; project: Project; shots: Shot[]; boxId: string | null; adding: boolean; known: Known[]; note: State['followNote'] }): React.JSX.Element {
  const { store, source, project, shots, boxId, adding, known, note } = props
  const index = useFromFrame(store.player, (f) => shotAt(shots, f))
  const here = boxesIn(project, shots, index)
  const elsewhere = project.boxes.length - here.length
  const several = shots.length > 1
  const needed = project.mode === 'objects'
  const list = useRef<HTMLUListElement>(null)
  // The box that is chosen on the stage opens here, so its fields come into view.
  useEffect(() => {
    if (boxId) list.current?.querySelector(`[data-row="${boxId}"]`)?.scrollIntoView({ block: 'start' })
  }, [boxId])
  return (
    <section className="vu-section" aria-labelledby="vu-boxes-h">
      <h2 id="vu-boxes-h">{several ? `Boxes in shot ${index + 1}` : 'Boxes'}</h2>
      {here.length === 0 ? (
        <>
          <p className="vu-hint">
            {needed ? 'Put a box around each thing you want to have redrawn. Everything outside stays as it is.' : 'Put a box around a face, a sign or anything that needs more care. It gets its own words and photo. You can also start without boxes.'}
          </p>
          <div className="vu-row"><AddBoxButton store={store} adding={adding} /></div>
        </>
      ) : (
        <ul className="vu-boxlist" ref={list}>
          {here.map((box) => {
            const open = box.id === boxId
            return (
              <li key={box.id} data-row={box.id} className={`vu-boxrow${open ? ' is-open' : ''}`}>
                <button type="button" className="vu-boxrow__head" aria-expanded={open} onClick={() => (open ? store.chooseBox(null) : store.showBox(box.id))}>
                  {box.photo ? <img className="vu-boxrow__pic" src={box.photo.url} alt="" /> : <span className="vu-boxrow__frame" aria-hidden />}
                  <span className="vu-boxrow__name">{box.name || 'No name'}</span>
                  <ChevronDown className="rz-icon vu-boxrow__chevron" aria-hidden />
                </button>
                {open && <BoxEditor store={store} box={box} source={source} project={project} shots={shots} index={index} known={known} note={note?.box === box.id ? note.text : null} />}
              </li>
            )
          })}
        </ul>
      )}
      {elsewhere > 0 && <p className="vu-hint">{elsewhere === 1 ? 'One more box is' : `${elsewhere} more boxes are`} in the other shots.</p>}
    </section>
  )
}
