// What was made so far, and the comparison of one of them.
import { Images, Play, FolderOpen, Trash2, ImageUpscale } from 'lucide-react'
import type { Result } from '@shared/types'
import { countText, dateText, sizeText, tookText } from '../lib/format'
import { MODE_NAMES } from '../lib/jobtext'
import type { State, Store } from '../store'
import { Compare } from './Compare'

export const resultFacts = (r: Result): string =>
  `${MODE_NAMES[r.mode]}, ${sizeText(r)}${r.mode === 'upscale' && r.speed === 'full' ? ', Full' : ''}${r.faithful ? '' : ', as the model drew it'}${r.skin && r.mode !== 'skin' ? ', Real skin' : ''}${r.mode === 'taomate' ? ', made by AI with MiniMax H3' : ''}`

function Card(props: { store: Store; result: Result }): React.JSX.Element {
  const { store, result: r } = props
  const gone = !r.files.some((f) => f.exists)
  const first = Math.max(0, r.files.findIndex((f) => f.exists))
  return (
    <li className="vu-card">
      <button type="button" className="vu-card__go" aria-label={`Compare ${r.name}`} onClick={() => store.compare(r.id)}>
        <span className="vu-card__pic">{r.thumb ? <img src={r.thumb} alt="" draggable={false} /> : <Images className="rz-icon" aria-hidden />}</span>
        <span className="vu-card__name" title={r.name}>{r.name}</span>
        <span className="vu-card__facts">{resultFacts(r)}</span>
        <span className="vu-card__facts">{dateText(r.created)}</span>
        <span className="vu-card__facts">Took {tookText(r.seconds)}{r.files.length > 1 ? `, ${countText(r.files.length, 'file')}` : ''}</span>
        {gone && <span className="vu-card__gone">{r.files.length > 1 ? 'The files were moved or deleted' : 'The file was moved or deleted'}</span>}
      </button>
      <div className="vu-card__acts">
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" disabled={gone} aria-label={`Play ${r.name}`} title={r.kind === 'image' ? 'Open in your picture viewer' : 'Play in your video player'} onClick={() => void store.run(store.api.playResult(r.id, first))}><Play className="rz-icon" aria-hidden /></button>
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" disabled={gone} aria-label={`Show ${r.name} in its folder`} title="Show in folder" onClick={() => void store.run(store.api.showResult(r.id, first))}><FolderOpen className="rz-icon" aria-hidden /></button>
        <span className="vu-grow" />
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove ${r.name}`} title="Remove" onClick={() => store.openDialog({ kind: 'remove', id: r.id })}><Trash2 className="rz-icon" aria-hidden /></button>
      </div>
    </li>
  )
}

export function ResultsPage(props: { store: Store; s: State }): React.JSX.Element {
  const { store, s } = props
  const { results } = s.app
  const chosen = results.find((r) => r.id === s.resultId)
  if (chosen) return <Compare key={chosen.id} store={store} result={chosen} />
  return (
    <div className="vu-page">
      <div className="rz-pagehead">
        <div className="rz-pagehead__t">
          <h1>Results</h1>
          {results.length > 0 && <p>Choose one to compare it with the original.</p>}
        </div>
      </div>
      {results.length === 0 ? (
        <div className="vu-none">
          <Images className="rz-icon" aria-hidden />
          <h2>Nothing here yet</h2>
          <p>What you render is listed here, ready to compare with the original.</p>
          <button type="button" className="rz-btn rz-btn--secondary" onClick={() => store.go('upscale')}><ImageUpscale className="rz-icon" aria-hidden />Go to Upscale</button>
        </div>
      ) : (
        <ul className="vu-cards">{results.map((r) => <Card key={r.id} store={store} result={r} />)}</ul>
      )}
    </div>
  )
}
