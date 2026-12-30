import { Dices, Pencil, Plus, Trash2, X } from 'lucide-react'
import { useRef, useState } from 'react'
import { MAX_SEED } from '@shared/types'
import { parseSeed } from '../../lib/create'
import { MAX_TEST_SEEDS, TEST_PROMPTS_ID, newTestSeed, parsePromptLines, promptsFor, promptSetProblem, savedPromptSetId } from '../../lib/test-spec'
import { useTests } from '../../stores/tests'
import { useDiscard } from '../DiscardChanges'
import { Badge, Button, Card, ConfirmDialog, Dialog, Field, Input, Select, Textarea } from '../ui'

/** What typing a seed does: the new list, or a short message that says why nothing was added. */
export function seedAddResult(text: string, seeds: number[], maxCount: number): { seeds: number[] } | { message: string } {
  const n = parseSeed(text)
  if (n === null) return { message: `A whole number from 0 to ${MAX_SEED}` }
  if (seeds.includes(n)) return { message: 'Already in the list' }
  if (seeds.length >= maxCount) return { message: `At most ${maxCount} seeds` }
  return { seeds: [...seeds, n] }
}

function PromptSetDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const sets = useTests((s) => s.promptSets)
  const save = useTests((s) => s.savePromptSet)
  const remove = useTests((s) => s.removePromptSet)
  const [id, setId] = useState('')
  const [name, setName] = useState('')
  const [text, setText] = useState('')
  const [problem, setProblem] = useState<string | null>(null)
  const [confirm, setConfirm] = useState(false)
  const [saving, setSaving] = useState(false)
  // set at once, so a second click in the same tick (before the re-render) is ignored
  const saveInFlight = useRef(false)

  const choose = (setId_: string): void => {
    const found = sets.find((p) => p.id === setId_)
    setId(setId_)
    setName(found?.name ?? '')
    setText(found ? found.prompts.join('\n') : '')
    setProblem(null)
  }
  const prompts = parsePromptLines(text)
  const kept = sets.find((p) => p.id === id)
  // Closing keeps the form as it is (it lives outside the window), so only another set asks.
  const dirty = name.trim() !== (kept?.name ?? '') || prompts.join('\n') !== parsePromptLines((kept?.prompts ?? []).join('\n')).join('\n')
  const { ask, question } = useDiscard()

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Prompt sets"
      size="xl"
      footer={<Button onClick={() => onOpenChange(false)}>Close</Button>}
    >
      <div className="grid gap-5 md:grid-cols-[220px_1fr]">
        <div className="space-y-2">
          <Button autoFocus size="sm" className="w-full" onClick={() => ask(dirty, () => choose(''))}>
            <Plus size={14} />
            New set
          </Button>
          <ul className="space-y-1" aria-label="Saved prompt sets">
            {sets.map((p) => (
              <li key={p.id}>
                <button
                  type="button"
                  aria-current={p.id === id ? 'true' : undefined}
                  onClick={() => ask(dirty, () => choose(p.id))}
                  className={`flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[13px] ${p.id === id ? 'bg-panel-2 shadow-[inset_0_0_0_1px_var(--border-strong)]' : 'hover:bg-hover'}`}
                >
                  <span className="min-w-0 truncate">{p.name}</span>
                  <span className="shrink-0 text-xs text-faint tabular-nums">{p.prompts.length}</span>
                </button>
              </li>
            ))}
            {sets.length === 0 && <li className="px-2 text-xs text-faint">No sets yet.</li>}
          </ul>
        </div>
        <div className="space-y-3">
          <Field label="Name">
            <Input aria-label="Set name" value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label="Prompts" hint={`One prompt per line, at most 50. ${prompts.length} now.`}>
            <Textarea aria-label="Prompts, one per line" rows={10} value={text} onChange={(e) => setText(e.target.value)} />
          </Field>
          {problem && <p className="text-xs text-danger-text">{problem}</p>}
          <div className="flex flex-wrap gap-2">
            <Button
              variant="primary"
              size="sm"
              disabled={saving}
              onClick={async () => {
                if (saveInFlight.current) return
                const why = promptSetProblem(name, prompts)
                setProblem(why)
                if (why) return
                const before = useTests.getState().promptSets.map((p) => p.id)
                saveInFlight.current = true
                setSaving(true)
                try {
                  if (await save({ ...(id ? { id } : {}), name: name.trim(), prompts })) {
                    if (!id) {
                      // select the set that is new, not one that happens to have the same name
                      const added = savedPromptSetId(before, useTests.getState().promptSets, '')
                      if (added) setId(added)
                    }
                  }
                } finally {
                  saveInFlight.current = false
                  setSaving(false)
                }
              }}
            >
              {id ? 'Save changes' : 'Save as a new set'}
            </Button>
            {id && (
              <Button size="sm" variant="danger" onClick={() => setConfirm(true)}>
                <Trash2 size={14} />
                Delete this set
              </Button>
            )}
          </div>
        </div>
      </div>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Delete prompt set"
        confirmLabel="Delete"
        danger
        onConfirm={async () => {
          await remove(id)
          choose('')
        }}
      >
        The set &quot;{name}&quot; is deleted. Tests that already ran keep their pictures.
      </ConfirmDialog>
      {question}
    </Dialog>
  )
}

/** Prompt set and seeds: they add rows under every column. */
export function PromptsSeeds() {
  const sets = useTests((s) => s.promptSets)
  const setId = useTests((s) => s.promptSetId)
  const setSetId = useTests((s) => s.setPromptSetId)
  const testPrompts = useTests((s) => s.testPrompts)
  const seeds = useTests((s) => s.seeds)
  const setSeeds = useTests((s) => s.setSeeds)
  const x = useTests((s) => s.x)
  const y = useTests((s) => s.y)
  const mode = useTests((s) => s.mode)
  const [open, setOpen] = useState(false)
  const [text, setText] = useState('')
  const [seedMessage, setSeedMessage] = useState<string | null>(null)
  const seedOnAxis = mode === 'xy' && (x?.kind === 'seed' || y?.kind === 'seed')
  const chosen = promptsFor(sets, setId, testPrompts)

  const addTyped = (): void => {
    const r = seedAddResult(text, seeds, MAX_TEST_SEEDS)
    if ('message' in r) {
      setSeedMessage(r.message)
      return
    }
    setSeeds(r.seeds)
    setSeedMessage(null)
    setText('')
  }

  return (
    <Card title="Prompts and seeds" description="Each prompt and each seed adds rows. Every column gets the same ones.">
      <div className="grid gap-5 md:grid-cols-2">
        <Field label="Prompt set" hint={chosen.length > 0 ? `${chosen.length} ${chosen.length === 1 ? 'prompt replaces' : 'prompts replace'} the base prompt, one row each.` : 'No set: every picture uses the base prompt.'}>
          <div className="flex gap-2">
            <Select aria-label="Prompt set" value={setId} onChange={(e) => setSetId(e.target.value)}>
              <option value="">None (use the base prompt)</option>
              {testPrompts && <option value={TEST_PROMPTS_ID}>Prompts from this test ({testPrompts.length})</option>}
              {sets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} ({p.prompts.length})
                </option>
              ))}
            </Select>
            <Button onClick={() => setOpen(true)}>
              <Pencil size={14} />
              Manage sets
            </Button>
          </div>
        </Field>
        <Field label={`Seeds (${seeds.length} of ${MAX_TEST_SEEDS})`} hint={seedOnAxis ? 'Not used: a seed is on a column or row.' : 'Each seed is one row, so you see how steady a result is.'}>
          <div className="space-y-2">
            <ul className="flex flex-wrap gap-1.5" aria-label="Seeds">
              {seeds.map((sd) => (
                <li key={sd}>
                  <Badge className="font-mono tabular-nums">
                    {sd}
                    <button
                      type="button"
                      aria-label={`Remove seed ${sd}`}
                      disabled={seeds.length <= 1}
                      className="text-faint hover:text-text disabled:opacity-45"
                      onClick={() => setSeeds(seeds.filter((x2) => x2 !== sd))}
                    >
                      <X size={12} />
                    </button>
                  </Badge>
                </li>
              ))}
            </ul>
            <div className="flex flex-wrap gap-2">
              <Input
                aria-label="Add a seed"
                placeholder="Type a seed, then Enter"
                className="w-48"
                value={text}
                onChange={(e) => {
                  setText(e.target.value)
                  setSeedMessage(null)
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') addTyped()
                }}
              />
              <Button size="sm" disabled={seeds.length >= MAX_TEST_SEEDS} onClick={() => setSeeds([...seeds, newTestSeed(seeds)])}>
                <Dices size={14} />
                Add random seed
              </Button>
            </div>
            {seedMessage && <p className="text-xs text-danger-text">{seedMessage}</p>}
          </div>
        </Field>
      </div>
      <PromptSetDialog open={open} onOpenChange={setOpen} />
    </Card>
  )
}
