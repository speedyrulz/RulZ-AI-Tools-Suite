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
  const [choosing, setChoosing] = useState(false)
  const [choiceId, setChoiceId] = useState('')
  const open = useBlind((s) => s.job?.id === job.id)
  const start = useBlind((s) => s.open)

  // Leaving the grid or the page closes the dialog.
  useEffect(() => () => useBlind.getState().close(), [])

  const groups: { label: string; choices: BlindChoice[] }[] =
    plan.kind === 'choose'
      ? [
          { label: 'One row value (compares the columns)', choices: plan.rows },
          { label: 'One column (compares the row values)', choices: plan.cols }
        ].filter((g) => g.choices.length > 0)
      : []
  const all = groups.flatMap((g) => g.choices)
  const choice = all.find((c) => c.id === choiceId) ?? all[0]

  return (
    <>
      <Button
        size="sm"
        disabled={plan.kind === 'off'}
        title={plan.kind === 'off' ? plan.reason : 'Compare settings without seeing which is which'}
        onClick={() => {
          if (plan.kind === 'go') void start(job, plan.candidates)
          else if (plan.kind === 'choose') setChoosing(true)
        }}
      >
        <EyeOff size={14} />
        Blind pick
      </Button>
      <Dialog
        open={choosing && plan.kind === 'choose'}
        onOpenChange={setChoosing}
        title="What to compare"
        footer={
          <>
            <Button onClick={() => setChoosing(false)}>Cancel</Button>
            <Button
              variant="primary"
              onClick={() => {
                setChoosing(false)
                if (choice) void start(job, choice.candidates)
              }}
            >
              Start
            </Button>
          </>
        }
      >
        <Field label="Compare within" hint="You can also star cells of 2 to 8 settings and press Blind pick again.">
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
      </Dialog>
      {/* The live grid for its stars and images; the settings compared stay those of the moment it was opened. */}
      {open && <BlindDialog job={job} />}
    </>
  )
}
