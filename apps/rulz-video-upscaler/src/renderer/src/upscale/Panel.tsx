// The right column: what to do with the open file, and at its foot the Start button or the running render.
import { FileVideo, Files, ImageUpscale, SquareDashed, ScanFace, SunMedium, UserRoundSearch } from 'lucide-react'
import { HDR_LONGEST, SIZES, type Shot } from '@shared/geometry'
import type { AppState, How, Mode, OpenSource, Project, SizeId, Speed } from '@shared/types'
import { sizeText } from '../lib/format'
import { hdrProblem, sizeMade, skinProblem, smallerNote, takesSkin, taomateProblem, usesBoxes, usesFaithful, usesShots, usesSize, usesSpeed } from '../lib/jobtext'
import type { State, Store } from '../store'
import { Options, Switch } from '../ui/parts'
import { Boxes } from './Boxes'
import { RealSkin } from './RealSkin'
import { StartArea } from './StartArea'
import { Taomate } from './Taomate'

export function Panel(props: { store: Store; s: State; app: AppState; source: OpenSource; project: Project; shots: Shot[]; /** The helper lies over the settings. */ covered: boolean }): React.JSX.Element {
  const { store, s, app, source, project, shots, covered } = props
  const { info } = source
  const made = (size: SizeId): string => sizeText(sizeMade(info, project.mode, size))
  const several = shots.length > 1 && usesShots(project.mode)
  const smaller = smallerNote(info, project)
  return (
    <aside className="vu-panel" aria-label="What to do">
      <div className="vu-panel__scroll" inert={covered}>
        <section className="vu-section" aria-labelledby="vu-mode-h">
          <h2 id="vu-mode-h">What to do</h2>
          <Options<Mode>
            label="What to do" labelledBy="vu-mode-h" value={project.mode} onPick={(mode) => store.choose({ mode })}
            options={[
              { value: 'upscale', title: 'Upscale', icon: ImageUpscale, text: 'Everything bigger and sharper.' },
              { value: 'objects', title: 'Refine objects', icon: SquareDashed, text: 'Redraws only what is in your boxes.' },
              { value: 'hdr', title: 'HDR', icon: SunMedium, badge: 'Experimental', text: 'Turns a normal video into HDR10.', off: hdrProblem(info) },
              { value: 'taomate', title: 'TaoMate', icon: UserRoundSearch, badge: 'Experimental', text: 'Takes real detail from photos of the person. Drawn by MiniMax H3.', off: taomateProblem(info) },
              { value: 'skin', title: 'Real skin', icon: ScanFace, text: 'Pores and fine skin from scans of real people, on the faces only. Does not use the graphics card.', off: skinProblem(info) }
            ]}
          />
        </section>
        {usesSize(project.mode) ? (
          <section className="vu-section" aria-labelledby="vu-size-h">
            <h2 id="vu-size-h">Size</h2>
            <Options<SizeId>
              label="Size" labelledBy="vu-size-h" row value={project.size} onPick={(size) => store.choose({ size })}
              options={(['fullhd', '2k'] as const).map((id) => ({ value: id, title: SIZES[id].label, text: made(id) }))}
            />
            {smaller && <p className="vu-hint">{smaller}</p>}
          </section>
        ) : (
          <section className="vu-section" aria-labelledby="vu-size-h">
            <h2 id="vu-size-h">Size</h2>
            <p className="vu-hint">It stays at {sizeText(info)}, the size it has now.</p>
          </section>
        )}
        {usesSpeed(project.mode) && (
          <section className="vu-section" aria-labelledby="vu-speed-h">
            <h2 id="vu-speed-h">Speed</h2>
            <Options<Speed>
              label="Speed" labelledBy="vu-speed-h" value={project.speed} onPick={(speed) => store.choose({ speed })}
              options={[
                { value: 'fast', title: 'Fast', text: 'Starts from your clip and stays closest to it.' },
                { value: 'full', title: 'Full', text: 'Redraws more, 2 to 3 times slower.' }
              ]}
            />
          </section>
        )}
        {usesFaithful(project.mode) && (
          <section className="vu-section">
            <Switch
              label={info.kind === 'image' ? 'Stay true to the picture' : 'Stay true to the clip'}
              hint={project.faithful
                ? `Where the model changes what ${info.kind === 'image' ? 'the picture shows, such as a small face' : 'the clip shows, such as a fast-moving face'}, yours is kept.`
                : `Everything is shown as the model draws it. Faces and ${info.kind === 'image' ? 'other small things' : 'fast movement'} can change.`}
              on={project.faithful} onChange={(faithful) => store.choose({ faithful })}
            />
          </section>
        )}
        {several && (
          <section className="vu-section" aria-labelledby="vu-how-h">
            <h2 id="vu-how-h">What you get</h2>
            <Options<How>
              label="What you get" labelledBy="vu-how-h" value={project.how} onPick={(how) => store.choose({ how })}
              options={[
                { value: 'one', title: 'One video', icon: FileVideo, text: project.mode === 'objects' || project.mode === 'skin' ? 'Left-out shots stay as they are.' : 'Left-out shots are only enlarged.' },
                { value: 'apart', title: 'Each shot as its own file', icon: Files, text: 'Left-out shots are not saved.' }
              ]}
            />
          </section>
        )}
        {(project.mode === 'skin' || takesSkin(project.mode)) && <RealSkin store={store} source={source} project={project} looking={s.skinLook} />}
        {project.mode === 'skin' ? null : usesBoxes(project.mode) ? (
          <Boxes store={store} source={source} project={project} shots={shots} boxId={s.boxId} adding={s.adding} known={app.known} note={s.followNote} />
        ) : project.mode === 'taomate' ? (
          <Taomate store={store} project={project} shots={shots} known={app.known} />
        ) : (
          <section className="vu-section" aria-labelledby="vu-boxes-h">
            <h2 id="vu-boxes-h">Boxes and shots</h2>
            <p className="vu-hint">HDR always turns the whole video into one file, up to {HDR_LONGEST} frames. Your boxes come back with Upscale and Refine objects, and the shots you left out with every choice but HDR.</p>
          </section>
        )}
      </div>
      <StartArea store={store} s={s} app={app} source={source} project={project} />
    </aside>
  )
}
