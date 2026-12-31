// Real skin: whose skin goes on the faces, and how much of it.
import { Eye, EyeOff, RotateCcw, Shuffle } from 'lucide-react'
import { NO_SKIN, SKIN_MOST_SEED, SKINS, type OpenSource, type Project, type Skin, type SkinId } from '@shared/types'
import { LinkButton } from '../dialogs/Dialogs'
import { noSkin } from '../lib/jobtext'
import type { Store } from '../store'
import { Slider, Status, Switch } from '../ui/parts'

const KINDS: Record<string, string> = { woman: 'Woman', man: 'Man', person: 'Person' }
/** 'woman-41' is a woman of 41. */
export const skinName = (id: SkinId): string => {
  const [kind = '', age] = id.split('-')
  return `${KINDS[kind] ?? kind}, ${age}`
}

type Part = 'sharp' | 'strength' | 'pores' | 'lines' | 'freckles' | 'shine'
const SLIDERS: { key: Part; label: string; ends?: [string, string]; hint?: string }[] = [
  { key: 'strength', label: 'Pores', hint: 'Judge it while the video plays: what looks right in a still picture is often too much.' },
  { key: 'pores', label: 'Size of the pores', ends: ['Finer', 'Coarser'] },
  { key: 'sharp', label: 'Sharper skin', hint: 'Brings out the skin that is in the video already.' },
  { key: 'lines', label: 'Fine lines' },
  { key: 'freckles', label: 'Freckles' },
  { key: 'shine', label: 'Shine', hint: 'Up to 100% only the pores catch light. Above that the skin gets oily.' }
]

export function RealSkin(props: { store: Store; source: OpenSource; project: Project; looking: boolean }): React.JSX.Element {
  const { store, source, project, looking } = props
  const { skin } = project
  const alone = project.mode === 'skin'
  const open = alone || skin.on
  const changed = (Object.keys(NO_SKIN) as (keyof Skin)[]).some((k) => k !== 'on' && k !== 'who' && skin[k] !== NO_SKIN[k])
  const another = (): void => store.patchSkin({ seed: (skin.seed + 1) % (SKIN_MOST_SEED + 1) })
  const intro = 'The face stays the same person. Eyes, lips and everything around the face are not touched. Eyebrows and stubble can get a little crisper.'
  return (
    <section className="vu-section" data-skin aria-labelledby={alone ? 'vu-skin-h' : undefined} aria-label={alone ? undefined : 'Real skin'}>
      {alone ? (
        <>
          <h2 id="vu-skin-h">Skin</h2>
          <p className="vu-hint">{intro}</p>
        </>
      ) : (
        <Switch label="Real skin on faces" hint={open ? intro : 'Lays pores and fine skin from scans of real people on the faces, after the render.'} on={skin.on} onChange={(on) => store.patchSkin({ on }, null)} />
      )}
      {open && (
        <>
          <button type="button" data-skin-look className="rz-btn rz-btn--secondary vu-wide" aria-pressed={looking} disabled={source.looking} onClick={() => store.lookAtSkin(!looking)}>
            {looking ? <EyeOff className="rz-icon" aria-hidden /> : <Eye className="rz-icon" aria-hidden />}{looking ? 'Back to the whole picture' : 'Look at it on a face'}
          </button>
          <div className="vu-field">
            <label className="vu-field__label" htmlFor="vu-skin-who">Whose skin</label>
            <select id="vu-skin-who" className="rz-select" value={skin.who} onChange={(e) => store.patchSkin({ who: e.target.value as SkinId })}>
              {SKINS.map((id) => <option key={id} value={id}>{skinName(id)}</option>)}
            </select>
          </div>
          {SLIDERS.map(({ key, ...words }) => (
            <Slider key={key} {...words} value={skin[key]} min={0} max={2} step={0.05} text={`${Math.round(skin[key] * 100)}%`} onChange={(value) => store.patchSkin({ [key]: Math.round(value * 100) / 100 })} />
          ))}
          <div className="vu-row">
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" title="Lays the pores and freckles in other places" onClick={another}><Shuffle className="rz-icon" aria-hidden />Another pattern</button>
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!changed} onClick={() => store.patchSkin({ ...NO_SKIN, on: skin.on, who: skin.who }, null)}><RotateCcw className="rz-icon" aria-hidden />Reset the sliders</button>
          </div>
          {!alone && noSkin(skin) && <Status tone="warn">Every slider is at zero, so the faces stay as they are.</Status>}
          <p className="vu-hint">It works on every face that is at least 90 pixels high in the finished picture and not turned fully to the side, up to 8 at a time. Dark skin, full beards and glasses are hardly tried yet: look at a face first.</p>
          <p className="vu-hint">The skins are scans from HSRD-100 by Digital Reality Lab (CC BY 4.0). Name them when you publish the result. <LinkButton store={store} link="skins">The scans</LinkButton></p>
        </>
      )}
    </section>
  )
}
