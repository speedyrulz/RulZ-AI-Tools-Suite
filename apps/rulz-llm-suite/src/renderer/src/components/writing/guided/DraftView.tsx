import { toLf, beatLabel } from '../../../lib/guidedSceneView'
import { useGuidedScene } from '../../../stores/guidedScene'
import { CodeEditor } from '../CodeEditor'
import { Section } from './SceneParts'

/** Step 3: the text as it is written. Read-only; the strip above has Stop. */
export function DraftView() {
  const text = useGuidedScene((s) => s.text)
  const job = useGuidedScene((s) => s.job)
  const beats = beatLabel(job)
  const words = text.text.trim() ? text.text.trim().split(/\s+/).length : 0
  return (
    <Section title="Drafting" hint={`${beats ? `${beats}. ` : ''}${words.toLocaleString('en-US')} ${words === 1 ? 'word' : 'words'} so far. Stop keeps what is written.`}>
      <CodeEditor path={`guided-draft:${text.versionId ?? 'none'}`} text={toLf(text.text)} readOnly prose placeholder="Waiting for the model to begin." onChange={() => undefined} className="h-80 min-h-0 overflow-hidden rounded-lg border border-border" />
    </Section>
  )
}
