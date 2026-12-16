import { List } from 'lucide-react'
import { liveLine } from '../../lib/wildcards'
import { useCreate } from '../../stores/create'
import { usePresets } from '../../stores/presets'
import { Button, Segmented, Switch } from '../ui'

/** Inside the Prompt card: the Wildcards switch, how the picks are made, the live line (what the batch will be, or what is
 *  wrong with the prompt) and the way to the lists. Everything is secondary: the page keeps one red button. */
export function WildcardFields() {
  const wildcards = useCreate((s) => s.wildcards)
  const pickMode = useCreate((s) => s.pickMode)
  const setWildcards = useCreate((s) => s.setWildcards)
  const setPickMode = useCreate((s) => s.setPickMode)
  const prompt = useCreate((s) => String(s.values.prompt ?? ''))
  const before = useCreate((s) => s.before)
  const after = useCreate((s) => s.after)
  const seed = useCreate((s) => s.seed)
  const seedMode = useCreate((s) => s.seedMode)
  const count = useCreate((s) => s.count)
  const lists = usePresets((s) => s.lists)
  const setListsOpen = usePresets((s) => s.setListsOpen)
  // In Random seed mode the first seed is rolled at Generate, so what the line shows is only an example of the picks.
  const line = liveLine({ prompt, before, after, wildcards, pickMode, lists, seed, count }, seedMode !== 'random')

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-3">
        <Switch id="wildcards" label="Wildcards" checked={wildcards} onCheckedChange={setWildcards} />
        <label htmlFor="wildcards" className="text-[13px] font-medium">
          Wildcards
        </label>
      </div>
      {wildcards && (
        <>
          <Segmented
            label="How the picks are made"
            value={pickMode}
            options={[
              { value: 'random', label: 'Random' },
              { value: 'every', label: 'Every combination' }
            ]}
            onChange={setPickMode}
          />
          {line.kind === 'error' && (
            <p role="alert" className="text-xs text-danger-text">
              {line.text}
            </p>
          )}
          {line.kind === 'info' && (
            <p role="status" className="text-xs text-muted">
              {line.text}
            </p>
          )}
          <p className="text-xs text-faint">{'{beach|city} picks one, __name__ picks a line from a list.'}</p>
          <Button size="sm" onClick={() => setListsOpen(true)}>
            <List size={14} />
            Wildcard lists
          </Button>
        </>
      )}
    </div>
  )
}
