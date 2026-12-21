// The Workflows window (stage 3 of docs/workflow-pilot-plan.md). Its own entry page and stylesheet: the guide's new look
// gives new values to the variable names the launcher's own window uses, so the two never load together.
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './guide/tokens.css'
import './guide/components.css'

function FlowApp(): React.JSX.Element {
  return <main>Workflows</main>
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <FlowApp />
  </StrictMode>
)
