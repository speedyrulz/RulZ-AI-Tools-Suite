import { Place } from './router'
import { PillModel } from './pill'
import { PLACE_ICON } from './components'

const PAGES: Record<Place, { title: string; text: string; release: string }> = {
  train: { title: 'Train', text: 'Start a training run: every setting, a summary and the start button.', release: 'Phase 3' },
  runs: { title: 'Runs', text: 'Every run, the one that is training now, its pictures, log and files.', release: 'Phase 2' },
  compare: { title: 'Compare', text: 'Put runs and checkpoints side by side to see which one is better.', release: 'Phase 4' },
  datasets: { title: 'Datasets', text: 'Your image sets: captions, checks and what is in them.', release: 'Phase 5' },
  gpus: { title: 'GPUs', text: 'This PC and your vast.ai machines: free memory and disk, renting and sending runs.', release: 'Phase 6' }
}

export function PlacePage({ place, pill, showRun, stale, loading }: { place: Place; pill: PillModel; showRun: boolean; stale: boolean; loading: boolean }) {
  const p = PAGES[place]
  const Icon = PLACE_ICON[place]
  const runLine = [pill.name, pill.stateLabel !== 'Idle' ? pill.stateLabel : '', pill.stepText, pill.etaText && `${pill.etaText} left`, pill.queuedText]
    .filter(Boolean)
    .join(' · ')
  const runText = loading ? 'Loading' : stale ? `${runLine} · reconnecting` : runLine
  return (
    <div className="rz-page">
      <h1 className="rz-h1"><Icon className="rz-icon rz-icon-lg" aria-hidden />{p.title}</h1>
      <p className="rz-lede">{p.text} It comes in {p.release.toLowerCase()} of the new UI.</p>
      {showRun && <p className="rz-runline" data-testid="runline"><span className="rz-muted">Current run</span> {runText}</p>}
      <p><a className="rz-btn rz-btn--secondary" href="/classic">Open the classic UI</a></p>
    </div>
  )
}
