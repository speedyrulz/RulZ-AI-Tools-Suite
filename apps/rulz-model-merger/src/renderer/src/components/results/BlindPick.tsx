import { EyeOff } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { GridJob } from '@shared/grid'
import { blindPlan, type BlindChoice } from '../../lib/blind'
import { useBlind } from '../../stores/blind'
import { useFavourites } from '../../stores/results'
import { Button, Dialog, Field, SELECT_CLASS } from '../ui'
import { BlindDialog } from './BlindDialog'

/** The Blind pick button of a grid, with the question what to compare and the voting dialog. */
export function BlindPick({ job }: { job: GridJob }) {
  const plan = blindPlan(job, useFavourites(job))
  /** The question before the voting: about the starred settings, or what to compare. */
  const [asking, setAsking] = useState<'starred' | 'choose' | null>(null)
  const [choiceId, setChoiceId] = useState('')
  const open = useBlind((s) => s.job?.id === job.id)
  const start = useBlind((s) => s.open)

  // Leaving the grid or the page closes the dialog.
  useEffect(() => () => useBlind.getState().close(), [])

  const groups: { label: string; choices: BlindChoice[] }[] =
    plan.kind === 'choose' || plan.kind === 'starred'
      ? [
          { label: 'One row value (compares the columns)', choices: plan.rows },
          { label: 'One column (compares the row values)', choices: plan.cols }
        ].filter((g) => g.choices.length > 0)
      : []
  const all = groups.flatMap((g) => g.choices)
  const choice = all.find((c) => c.id === choiceId) ?? all[0]
  // A count only: the names would tell which settings the pictures can have been made with.
  const starred = plan.kind === 'starred' ? plan.candidates.length : 0

  return (
    <>
      <Button
        size="sm"
        disabled={plan.kind === 'off'}
        title={plan.kind === 'off' ? plan.reason : 'Compare settings without seeing which is which'}
        onClick={() => {
          if (plan.kind === 'off') return
          useBlind.getState().pin(job.id)
          if (plan.kind === 'go') void start(job, plan.candidates)
          else setAsking(plan.kind)
        }}
      >
        <EyeOff size={14} />
        Blind pick
      </Button>
      {/* One dialog for both questions, so the keyboard stays in it when the first leads to the second. */}
      <Dialog
        open={asking === 'starred' ? plan.kind === 'starred' : asking === 'choose' && all.length > 0}
        onOpenChange={(o) => {
          if (!o) setAsking(null)
        }}
        title={asking === 'starred' ? `Comparing the ${starred} starred settings` : 'What to compare'}
        footer={
          <>
            <Button onClick={() => setAsking(null)}>Cancel</Button>
            {asking === 'starred' && all.length > 0 && <Button onClick={() => setAsking('choose')}>Choose a row or column instead</Button>}
            <Button
              variant="primary"
              onClick={() => {
                setAsking(null)
                const candidates = asking === 'starred' ? (plan.kind === 'starred' ? plan.candidates : null) : choice?.candidates
                if (candidates) void start(job, candidates)
              }}
            >
              Start
            </Button>
          </>
        }
      >
        {asking === 'starred' ? (
          <p className="text-[13px]">Blind pick compares only the settings of the starred cells.</p>
        ) : (
          <Field label="Compare within" hint={starred ? 'The stars are not used here, and they stay as they are.' : 'You can also star cells of 2 to 8 settings and press Blind pick again.'}>
            <select aria-label="Compare within" className={SELECT_CLASS} value={choice?.id ?? ''} onChange={(e) => setChoiceId(e.target.value)}>
              {groups.map((g) => (
                <optgroup key={g.label} label={g.label}>
                  {g.choices.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </Field>
        )}
      </Dialog>
      {/* The live grid for its stars and images; the settings compared stay those of the moment it was opened. */}
      {open && <BlindDialog job={job} />}
    </>
  )
}
