import { MoreVertical, Square, Volume2 } from 'lucide-react'
import { memo } from 'react'
import type { Adventure, AdventureJob, AdventureNode, NodeInput } from '@shared/adventure'
import { childForChoice } from '@shared/adventure'
import { cn } from '../../lib/format'
import { readingStyle } from '../../lib/readingPrefs'
import { limitChips, type Chip } from '../../lib/stateChips'
import { useApp } from '../../stores/app'
import { Button, Field, IconButton, Textarea } from '../ui'

/** (Not drawn again for every key typed under it, nor while the next passage comes in.) */
export const PassageCard = memo(function PassageCard({ node, next, chips, speaking, onMenu, onSpeak }: {
  node: AdventureNode
  next?: NodeInput
  chips: Chip[]
  /** This passage is the one being read aloud. */
  speaking: boolean
  onMenu: (id: string) => void
  onSpeak: (id: string) => void
}) {
  const textSize = useApp((s) => s.textSize)
  const lineSpacing = useApp((s) => s.lineSpacing)
  return (
    <article className="rounded-xl border border-border bg-panel p-4">
      <div className="-mt-2 -mr-2 flex justify-end">
        <IconButton label="Read aloud" className={cn(speaking && 'text-accent')} onClick={() => onSpeak(node.id)}><Volume2 size={18} /></IconButton>
        <IconButton label="Passage menu" onClick={() => onMenu(node.id)}><MoreVertical size={18} /></IconButton>
      </div>
      <p className="whitespace-pre-wrap" style={readingStyle(textSize, lineSpacing)}>{node.text}</p>
      <ChangeChips chips={chips} />
      {next && next.kind !== 'start' && (
        <p className="mt-4 text-sm text-muted">{next.kind === 'choice' ? 'You chose: ' : 'You: '}{next.text}</p>
      )}
    </article>
  )
})

const CHIP_TONES: Record<Chip['kind'], string> = {
  add: 'border-ok/25 bg-ok/10 text-ok-text',
  remove: 'border-subtle-border bg-subtle text-muted',
  change: 'border-subtle-border bg-subtle text-text'
}

function ChangeChips({ chips }: { chips: Chip[] }) {
  if (!chips.length) return null
  const { shown, more } = limitChips(chips)
  return (
    <ul aria-label="What changed" className="mt-3 flex flex-wrap items-center gap-1.5">
      {shown.map((chip) => (
        <li key={chip.key} className={cn('max-w-full rounded-full border px-2.5 py-0.5 text-[12px] break-words', CHIP_TONES[chip.kind])}>
          <span aria-hidden>{chip.text}</span>
          <span className="sr-only">{chip.spoken}</span>
        </li>
      ))}
      {more > 0 && <li className="text-[12px] text-faint">and {more} more</li>}
    </ul>
  )
}

export function JobStatus({ job, onStop }: { job: AdventureJob, onStop: () => void }) {
  return (
    <div className="space-y-2 rounded-xl bg-panel-2 p-4">
      {job.status === 'waiting' && (
        <p>Reading the story{job.progress !== null ? `… ${Math.round(job.progress * 100)}%` : '…'}</p>
      )}
      {job.text && job.status !== 'choosing' && <p className="whitespace-pre-wrap">{job.text}</p>}
      {job.status === 'choosing' && <p className="text-muted">Preparing choices…</p>}
      <Button onClick={onStop}><Square size={16} /> Stop</Button>
    </div>
  )
}

export function ChoiceList({ adventure, node, busy, onMove, onWrite, onMenu }: {
  adventure: Adventure
  node: AdventureNode
  busy: boolean
  onMove: (id: string) => void
  onWrite: (id: string) => void
  onMenu: (id: string) => void
}) {
  return node.choices.map((choice) => {
    const visited = childForChoice(adventure, node.id, choice.id)
    return (
      <div key={choice.id} className="flex gap-1">
        <Button
          className="min-w-0 flex-1 whitespace-normal text-left"
          disabled={busy}
          onClick={() => visited ? onMove(visited.id) : onWrite(choice.id)}
        >
          {choice.text}{visited && ' · Visited'}
        </Button>
        {visited && (
          <IconButton label={`More options for ${choice.text}`} onClick={() => onMenu(choice.id)}>
            <MoreVertical size={18} />
          </IconButton>
        )}
      </div>
    )
  })
}

export function ActionBox({ action, busy, onChange, onSubmit }: {
  action: string
  busy: boolean
  onChange: (value: string) => void
  onSubmit: () => void
}) {
  return (
    <>
      <Field label="Or type what you do…">
        <Textarea aria-label="Or type what you do" rows={3} value={action} onChange={(e) => onChange(e.target.value)} />
      </Field>
      <Button variant="primary" className="w-full" disabled={!action.trim() || busy} onClick={onSubmit}>
        Do it
      </Button>
    </>
  )
}
