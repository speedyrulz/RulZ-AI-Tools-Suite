import { FolderOpen, Redo2, Save, Undo2, X } from 'lucide-react'
import { Helper, HelperButton } from '../helper/Helper'
import { useFromFrame, useWide } from '../hooks'
import { boxOf } from '../lib/boxes'
import { bytesText, fpsText, lengthText, sizeText } from '../lib/format'
import { usesBoxes } from '../lib/jobtext'
import { shotAt, shotList } from '../lib/shots'
import { shotOfBox, type Shot } from '@shared/geometry'
import type { OpenSource, Project, SourceInfo } from '@shared/types'
import type { State, Store } from '../store'
import { Empty } from './Empty'
import { Panel } from './Panel'
import { Shots } from './Shots'
import { Stage } from './Stage'
import { AddBoxButton, Transport } from './Transport'

const facts = (info: SourceInfo): string =>
  (info.kind === 'image'
    ? ['Picture', sizeText(info), bytesText(info.bytes)]
    : [sizeText(info), fpsText(info.fps), lengthText(info.seconds), info.audio ? 'with sound' : 'no sound', ...(info.hdr ? ['HDR'] : [])]
  ).join(', ')

/** The open file: its name, the picture, the time bar and the shots. */
function FileMain(props: { store: Store; s: State; source: OpenSource; project: Project; shots: Shot[]; here: string | null }): React.JSX.Element {
  const { store, s, source, project, shots, here } = props
  const { app } = s
  const { info } = source
  const video = info.kind === 'video'
  return (
    <div className="vu-main">
      <header className="vu-head">
        <div className="vu-grow">
          <h1 className="vu-head__name" title={info.name}>{info.name}</h1>
          <p className="vu-head__facts">{facts(info)}</p>
        </div>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Undo" title="Undo (Ctrl+Z)" disabled={!s.canUndo} onClick={() => store.undo()}><Undo2 className="rz-icon" aria-hidden /></button>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Redo" title="Redo (Ctrl+Y)" disabled={!s.canRedo} onClick={() => store.redo()}><Redo2 className="rz-icon" aria-hidden /></button>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Save a copy as a file" title={source.looking ? 'Wait until the cuts are found' : 'Save a copy as a file (Ctrl+S)'} aria-disabled={s.savingFile || undefined} disabled={source.looking} onClick={() => void store.saveFile()}><Save className="rz-icon" aria-hidden /></button>
        <HelperButton store={store} s={s} />
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" title="Open another file (O)" disabled={app.opening !== null} onClick={() => void store.open()}><FolderOpen className="rz-icon" aria-hidden />{app.opening !== null ? 'Opening' : 'Open file'}</button>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Close this file" title="Close this file" onClick={() => void store.close()}><X className="rz-icon" aria-hidden /></button>
      </header>
      <Stage key={info.stamp} store={store} source={source} project={project} shots={shots} boxId={here} adding={s.adding} skinLook={s.skinLook} />
      {video ? (
        <Transport store={store} info={info} shots={shots} box={boxOf(project, here)} adding={s.adding} canBox={usesBoxes(project.mode)} canPlay={source.url !== null} />
      ) : (
        usesBoxes(project.mode) && <div className="vu-transport vu-transport--picture"><AddBoxButton store={store} adding={s.adding} /></div>
      )}
      {video && <Shots store={store} source={source} project={project} shots={shots} thumbs={s.thumbs} />}
    </div>
  )
}

/** From here on the helper has a column of its own. The same number is in app.css. */
const WIDE = 1500

export function UpscalePage(props: { store: Store; s: State }): React.JSX.Element {
  const { store, s } = props
  const { app, project } = s
  const source = app.source
  const shots = source && project ? shotList(project, source.info) : []
  // The box the person chose, as long as its shot is the one on the stage.
  const here = useFromFrame(store.player, (f) => {
    const box = boxOf(project, s.boxId)
    return box && project && usesBoxes(project.mode) && shotOfBox(box, shots) === shotAt(shots, f) ? box.id : null
  })
  const over = !useWide(WIDE)
  return (
    <div className={`vu-work${s.helperOpen ? ' has-helper' : ''}${source && project ? '' : ' is-empty'}`}>
      {source && project ? <FileMain store={store} s={s} source={source} project={project} shots={shots} here={here} /> : <Empty store={store} s={s} />}
      {/* One place for it in the tree, so that nothing in it is lost when a file opens or the window gets wider. */}
      {s.helperOpen && <Helper store={store} s={s} over={over} />}
      {source && project && <Panel store={store} s={{ ...s, boxId: here }} app={app} source={source} project={project} shots={shots} covered={s.helperOpen && over} />}
    </div>
  )
}
