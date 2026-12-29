// The Workflows window (stage 3 of docs/workflow-pilot-plan.md). Its own entry page and stylesheet: the guide's new look
// gives new values to the variable names the launcher's own window uses, so the two never load together.
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './guide/tokens.css'
import './guide/components.css'
import './flow.css'
import { FlowApp } from './App'
import { makeFakeFlow } from './fake'
import { LIVE_PHASES } from './fake/rented'

// In the launcher, the preload gives the window `window.flow`. In a plain browser (to build and look at the screens) there
// is none, and a fake with made-up runs takes its place. Add ?gpus=2, ?options=error or ?theme=light to the address to try those cases;
// ?machine=looking, asked, starting, running, held or ending for what the working run does with its rented machine, with
// ?captions=1 the one for its captions; ?rent=no, ?rent=old or ?rent=captioner for a launcher, a Trainer or a Captioner that
// cannot rent; ?odd=1 for more than one machine and other rare cases.
if (!window.flow) {
  const q = new URLSearchParams(window.location.search)
  const rent = q.get('rent')
  window.flow = makeFakeFlow({
    odd: q.get('odd') === '1', machine: LIVE_PHASES.find((p) => p === q.get('machine')), captions: q.get('captions') === '1',
    noRent: rent === 'no' ? 'launcher' : rent === 'old' ? 'trainer' : rent === 'captioner' ? 'captioner' : undefined,
    delay: 60, twoGpus: q.get('gpus') === '2', optionsError: q.get('options') === 'error', theme: q.get('theme') === 'light' ? 'light' : 'dark'
  })
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <FlowApp flow={window.flow} />
  </StrictMode>
)
