import { AlertTriangle, Plus } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { familyLabel } from '../../lib/create'
import { splitFile } from '../../lib/format'
import { DEFAULT_STRENGTHS, MODE_LABELS, checkpointBase, effectiveCard, visibleGroups, type TestMode } from '../../lib/test-spec'
import { useCatalog } from '../../stores/catalog'
import { useRental } from '../../stores/rental'
import { selectOnlineIds, useServers } from '../../stores/servers'
import { useTests } from '../../stores/tests'
import { Button, Card, Checkbox, Field, Segmented, Select } from '../ui'
import { AxisEditor, LoraSlotSelect } from './AxisEditor'
import { FileChips, LoraFilePicker, NumberChips } from './parts'

function Note({ children }: { children: React.ReactNode }) {
  return <p className="rounded-lg border border-border bg-panel-2 p-3 text-[13px] text-muted">{children}</p>
}

function StrengthEditor() {
  const base = useTests((s) => s.base)
  const slot = useTests((s) => s.strengthSlot)
  const values = useTests((s) => s.strengthValues)
  const setSlot = useTests((s) => s.setStrengthSlot)
  const setValues = useTests((s) => s.setStrengthValues)
  if (!base) return <Note>Take the settings first.</Note>
  if (base.loras.length === 0) return <Note>The base settings have no LoRA. Add one on the Create page, or use another kind of test.</Note>
  return (
    <div className="space-y-3">
      <LoraSlotSelect base={base} value={slot} onChange={setSlot} />
      <Field label="Strengths" hint="One column per strength, from -2 to 2. Strength 0 shows the picture without the LoRA's effect.">
        <NumberChips label="strength" values={values} min={-2} max={2} onChange={setValues}>
          <Button size="sm" variant="ghost" onClick={() => setValues([...DEFAULT_STRENGTHS])}>
            Reset to the usual six
          </Button>
        </NumberChips>
      </Field>
    </div>
  )
}

function CheckpointEditor() {
  const base = useTests((s) => s.base)
  const slot = useTests((s) => s.ckptSlot)
  const files = useTests((s) => s.ckptFiles)
  const none = useTests((s) => s.ckptNone)
  const stem = useTests((s) => s.ckptGroupStem)
  const groups = useTests((s) => s.groups)
  const groupsLoading = useTests((s) => s.groupsLoading)
  const card = useTests((s) => s.card)
  const setSlot = useTests((s) => s.setCkptSlot)
  const setFiles = useTests((s) => s.setCkptFiles)
  const setNone = useTests((s) => s.setCkptNone)
  const pickGroup = useTests((s) => s.pickGroup)
  const toggle = useTests((s) => s.toggleCkptFile)
  const loadGroups = useTests((s) => s.loadGroups)
  const loras = useCatalog((s) => s.loras)
  const recipes = useCatalog((s) => s.recipes)
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const [hand, setHand] = useState(false)
  const recipe = recipes.find((r) => r.id === base?.recipeId)
  const rental = useRental((s) => s.state?.rental ?? null)
  const gpu = effectiveCard(card, servers, statuses, rental)
  const serverId = gpu === 'both' ? undefined : gpu
  const online = selectOnlineIds({ servers, statuses }).join(',')

  // The run list comes from the server the test will use.
  useEffect(() => {
    void loadGroups(serverId)
  }, [loadGroups, serverId, online])

  const shown = useMemo(() => (recipe ? visibleGroups(groups, loras, recipe.family) : []), [groups, loras, recipe])
  const group = groups.find((g) => g.stem === stem)
  const fit = shown.find((g) => g.group.stem === stem)?.fit

  if (!base) return <Note>Take the settings first.</Note>
  const effective = base.loras.length > 0 ? base : checkpointBase(base, files, loras)

  return (
    <div className="space-y-3">
      {base.loras.length === 0 ? (
        <Note>The base settings have no LoRA, so the first file you choose is added to them at strength 1.0, with its trigger words.</Note>
      ) : (
        <LoraSlotSelect base={base} value={slot} onChange={setSlot} />
      )}
      <Field label="Training run" hint="Saved steps of one run, from the LoRA list of the server.">
        <Select aria-label="Training run" value={stem} onChange={(e) => pickGroup(e.target.value)} disabled={groupsLoading && shown.length === 0}>
          <option value="">{groupsLoading ? 'Looking for runs' : shown.length === 0 ? 'No run found for this recipe' : 'Choose a run'}</option>
          {shown.map(({ group: g, fit: f }) => (
            <option key={g.stem} value={g.stem}>
              {g.stem} ({g.files.length} steps{f === 'unknown' ? ', family unknown' : ''})
            </option>
          ))}
        </Select>
      </Field>
      {fit === 'unknown' && recipe && (
        <p className="flex items-start gap-1.5 text-xs text-warn-text">
          <AlertTriangle size={14} className="mt-px shrink-0" />
          The family of these files is not known, so they may not suit {familyLabel(recipe.family)}.
        </p>
      )}
      {group && (
        <Field label="Steps to compare" hint="All are ticked. Untick the ones you do not need.">
          <ul className="grid gap-x-4 gap-y-1 sm:grid-cols-2">
            {group.files.map((f) => (
              <li key={f.file}>
                <Checkbox checked={files.includes(f.file)} onChange={() => toggle(f.file)}>
                  <span title={f.file}>
                    step {f.step} <span className="text-xs text-faint">{splitFile(f.file).name}</span>
                  </span>
                </Checkbox>
              </li>
            ))}
          </ul>
        </Field>
      )}
      <Field label="Files that will run" hint="One column each, in this order.">
        <FileChips files={files} onRemove={(f) => setFiles(files.filter((x) => x !== f))} />
      </Field>
      <div className="flex flex-wrap items-center gap-3">
        <Button size="sm" onClick={() => setHand((h) => !h)} aria-expanded={hand}>
          <Plus size={14} />
          Pick LoRA files by hand
        </Button>
        <Checkbox checked={none} onChange={setNone}>
          Add a column without the LoRA
        </Checkbox>
      </div>
      {hand && <LoraFilePicker selected={files} loras={loras} onToggle={toggle} />}
      {base.loras.length === 0 && effective.loras.length > 0 && (
        <p className="text-xs text-faint">
          The base will use {splitFile(effective.loras[0].file).name} at 1.0
          {effective.loras[0].triggers.length > 0 ? `, with trigger words ${effective.loras[0].triggers.join(', ')}` : ''}.
        </p>
      )}
    </div>
  )
}

function XyEditor() {
  const base = useTests((s) => s.base)
  const x = useTests((s) => s.x)
  const y = useTests((s) => s.y)
  const setX = useTests((s) => s.setX)
  const setY = useTests((s) => s.setY)
  const promptSetId = useTests((s) => s.promptSetId)
  const loras = useCatalog((s) => s.loras)
  const recipe = useCatalog((s) => s.recipes.find((r) => r.id === base?.recipeId))
  if (!base) return <Note>Take the settings first.</Note>
  return (
    <div className="grid gap-3 lg:grid-cols-2">
      <AxisEditor label="Columns (X)" draft={x} onChange={setX} base={base} recipe={recipe} loras={loras} hasPromptSet={promptSetId !== ''} />
      <AxisEditor label="Rows (Y)" draft={y} onChange={setY} base={base} recipe={recipe} loras={loras} optional hasPromptSet={promptSetId !== ''} />
    </div>
  )
}

/** What could not be brought back, or was taken out because the chosen card does not have it. */
function SetupNotes() {
  const notes = useTests((s) => s.setupNotes)
  const missing = useTests((s) => s.missingFiles)
  const files = useTests((s) => s.ckptFiles)
  const x = useTests((s) => s.x)
  const y = useTests((s) => s.y)
  const dismiss = useTests((s) => s.dismissSetupNotes)
  // a file that was picked again is not missing any more
  const gone = missing.filter((f) => !files.includes(f) && !x?.files.includes(f) && !y?.files.includes(f))
  if (notes.length === 0 && gone.length === 0) return null
  return (
    <div role="status" className="flex items-start gap-2 rounded-lg border border-border bg-panel-2 p-3 text-[13px] text-warn-text">
      <AlertTriangle size={14} className="mt-0.5 shrink-0" aria-hidden />
      <ul className="min-w-0 flex-1 space-y-1 break-words">
        {gone.length > 0 && (
          <li>
            Not on the chosen card, so taken out of the test: {gone.join(', ')}
          </li>
        )}
        {notes.map((n) => (
          <li key={n}>{n}</li>
        ))}
      </ul>
      <Button size="sm" variant="ghost" onClick={dismiss}>
        Dismiss
      </Button>
    </div>
  )
}

/** The three kinds of test. */
export function ModePanel() {
  const mode = useTests((s) => s.mode)
  const setMode = useTests((s) => s.setMode)
  return (
    <Card title="What to test">
      <div className="space-y-4">
        <SetupNotes />
        <Segmented<TestMode>
          label="Kind of test"
          value={mode}
          onChange={setMode}
          options={(Object.keys(MODE_LABELS) as TestMode[]).map((m) => ({ value: m, label: MODE_LABELS[m] }))}
        />
        {mode === 'strength' && <StrengthEditor />}
        {mode === 'checkpoints' && <CheckpointEditor />}
        {mode === 'xy' && <XyEditor />}
      </div>
    </Card>
  )
}
