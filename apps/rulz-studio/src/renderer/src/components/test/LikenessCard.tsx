import { AlertTriangle, Download, Loader2, Users } from 'lucide-react'
import { useEffect } from 'react'
import { scorerView } from '../../lib/likeness'
import { useLikeness } from '../../stores/likeness'
import { Button, Card, Field, Select, Switch } from '../ui'
import { PeopleDialog } from './PeopleDialog'

/** Score likeness: the switch, who to compare with, and the people window. Nothing downloads without a press. */
export function LikenessCard() {
  const scorer = useLikeness((s) => s.scorer)
  const people = useLikeness((s) => s.people)
  const enabled = useLikeness((s) => s.enabled)
  const personId = useLikeness((s) => s.personId)
  const downloading = useLikeness((s) => s.downloading)
  const setEnabled = useLikeness((s) => s.setEnabled)
  const setPersonId = useLikeness((s) => s.setPersonId)
  const setDialogOpen = useLikeness((s) => s.setDialogOpen)
  const download = useLikeness((s) => s.downloadModels)
  const refresh = useLikeness((s) => s.refreshScorer)
  const view = scorerView(scorer)
  const on = enabled && view.canScore

  // The Trainer may have been installed or updated since the app started.
  useEffect(() => {
    void refresh()
  }, [refresh])

  return (
    <Card
      title="Likeness"
      description="Each picture gets a face and body score against someone's photos. RulZ AI Trainer does the scoring on the processor, so your graphics cards stay free."
    >
      <div className="space-y-4">
        <div className="flex items-center gap-3">
          <Switch id="score-likeness" label="Score likeness" checked={on} disabled={!view.canScore} onCheckedChange={setEnabled} />
          <label htmlFor="score-likeness" className="text-[13px] font-medium">
            Score likeness
          </label>
        </div>
        {(view.note || view.download) && (
          <div className="flex flex-wrap items-center gap-3">
            {view.note && (
              <p className="flex items-center gap-1.5 text-[13px] text-warn-text" aria-live="polite">
                <AlertTriangle size={14} aria-hidden />
                {downloading ? 'Downloading' : view.note}
              </p>
            )}
            {view.download && (
              <Button size="sm" disabled={downloading} onClick={() => void download()}>
                {downloading ? <Loader2 size={14} className="animate-spin" /> : <Download size={14} />}
                {view.download}
              </Button>
            )}
          </div>
        )}
        <Field label="Compare with" hint={people.length === 0 ? 'Add someone first: their photos are what the pictures are compared with.' : undefined}>
          <div className="flex flex-wrap gap-2">
            <Select aria-label="Person" className="max-w-xs" value={personId} disabled={!on} onChange={(e) => setPersonId(e.target.value)}>
              <option value="">Choose a person</option>
              {people.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </Select>
            <Button onClick={() => setDialogOpen(true)}>
              <Users size={14} />
              Manage people
            </Button>
          </div>
        </Field>
      </div>
      <PeopleDialog />
    </Card>
  )
}
