import { GUIDED_PHONE_UPDATE_MESSAGE, GUIDED_QUESTIONS_PER_ROUND_MESSAGE } from '@shared/guided'
import { draftOfSettings, settingsDraftKey, settingsOfStory, settingsPatch, validQuestionsCount, type SettingsDraft } from '../../lib/guidedScene'
import { useGuided } from '../../stores/guided'
import { useGuidedScene } from '../../stores/guidedScene'
import { Button, Field, Input, Select, Sheet, Switch } from '../ui'
import { Line } from './SceneSheet'

/**
 * The per-story scene settings (12.1, 12.9 "Phone"): skip the questions, start the next scene by itself, questions per
 * round, draft method. Unsaved changes live in the store's drafts (per project): closing and reopening keeps them, and
 * they go only after a save of exactly those values or Discard.
 */
export function SettingsSheet() {
  const open = useGuidedScene((s) => s.settingsOpen)
  const setOpen = useGuidedScene((s) => s.setSettingsOpen)
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const draftText = useGuidedScene((s) => s.drafts[settingsDraftKey(folder)]?.text)
  const setDraft = useGuidedScene((s) => s.setSettingsDraft)
  const clearDraft = useGuidedScene((s) => s.clearSettingsDraft)
  const story = useGuided((s) => s.story)
  const saving = useGuided((s) => s.settingsSaving)
  const s4 = useGuided((s) => s.settingsS4)
  const save = useGuided((s) => s.saveSettings)
  if (!story) return null

  const base = settingsOfStory(story)
  // The draft holds only what the author touched here; the rest follows the story, so another screen's change is not put back.
  const touched = (draftText !== undefined ? draftOfSettings(draftText) : null) ?? {}
  const saved: SettingsDraft = { ...base, count: String(base.questionsPerRound) }
  const now: SettingsDraft = { ...saved, ...touched }
  const change = (over: Partial<SettingsDraft>): void => {
    // A setting put back to what is saved is not a change any more.
    const next = Object.entries({ ...touched, ...over }).filter(([k, v]) => v !== saved[k as keyof SettingsDraft])
    if (next.length > 0) setDraft(JSON.stringify(Object.fromEntries(next)))
    else clearDraft()
  }
  const n = Number(now.count)
  const countOk = now.count.trim() !== '' && validQuestionsCount(n)
  const patch = settingsPatch(base, { ...now, questionsPerRound: countOk ? n : base.questionsPerRound }, s4)

  return (
    <Sheet open={open} onOpenChange={setOpen} title="Scene settings" description="For this story">
      <div className="space-y-3 px-4 pb-6">
        {s4 && (
          <>
            <Field inline label="Skip the questions" hint="Start this scene makes the plan straight away.">
              <Switch checked={now.skipQuestions} disabled={saving} onCheckedChange={(v) => change({ skipQuestions: v })} label="Skip the questions" />
            </Field>
            <Field label="Questions per round" hint="1 to 8.">
              <Input inputMode="numeric" disabled={saving} value={now.count} onChange={(e) => change({ count: e.target.value.replace(/[^0-9]/g, '').slice(0, 2) })} aria-label="Questions per round" />
            </Field>
            {!countOk && <Line tone="warn">{GUIDED_QUESTIONS_PER_ROUND_MESSAGE}</Line>}
          </>
        )}
        <Field inline label="Start the next scene by itself" hint="After an approval, the next scene's questions start.">
          <Switch checked={now.autoQuestions} disabled={saving} onCheckedChange={(v) => change({ autoQuestions: v })} label="Start the next scene by itself" />
        </Field>
        <Field label="Draft method" hint="Beat by beat, or the whole scene in one request.">
          <Select value={now.draftMethod} disabled={saving} onChange={(e) => change({ draftMethod: e.target.value === 'whole' ? 'whole' : 'beats' })} aria-label="Draft method">
            <option value="beats">Beat by beat</option>
            <option value="whole">Whole scene</option>
          </Select>
        </Field>
        {!s4 && <Line tone="faint">{GUIDED_PHONE_UPDATE_MESSAGE}</Line>}
        {draftText !== undefined && !saving && <Line tone="faint">You have unsaved changes.</Line>}
        <Button
          variant="primary"
          className="w-full"
          disabled={saving || Object.keys(patch).length === 0 || (s4 && !countOk)}
          onClick={() => {
            const sent = draftText
            const sentFor = folder
            void save(patch).then((ok) => {
              // What was sent goes, from the project it was sent for; anything typed meanwhile stays, and the sheet stays open over it.
              if (!ok || !clearDraft(sent, sentFor)) return
              // The sheet closes only if that project is still the open one.
              if (settingsDraftKey(useGuidedScene.getState().folder ?? '') === settingsDraftKey(sentFor)) setOpen(false)
            })
          }}
        >
          Save
        </Button>
        {draftText !== undefined && (
          <Button variant="ghost" className="w-full" disabled={saving} onClick={() => clearDraft()}>
            Discard changes
          </Button>
        )}
      </div>
    </Sheet>
  )
}
