// The Guided view of the Train page (docs/new-ui-contract.md, "Phase 3, release 3a: Guided (server side)"): the goal and
// its focus, recipes, the recommendations with Use and Apply recommended, the basics (the settings of level `guided`,
// drawn with the same controls as All settings), and the experimental extras with their evidence. It edits the same
// draft as All settings; every write is one request and one Undo.
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react'
import * as I from './icons'
import { answerNote, deleteRecipe, guideCalls, useRecipes } from './guideCalls'
import {
  evidenceTone, gpuText, guidedSteps, iconName, isYours, nowText, offerLabel, pendingOffers, scanText, shownExtras, subItems, visibleOffers
} from './guideModel'
import { ControlConflicts, ControlView, ItemView } from './TrainControls'
import { useTrain, valueOf } from './trainCtx'
import { SuggestPrompts } from './RaceGrid'
import { runTrigger } from './raceGridModel'
import { RunAsCard } from './TrainRunAs'
import { HelperButton } from './TrainHelpers'
import { helperById } from './trainHelpersModel'
import { draftKey } from './trainModel'
import { draftStore } from './trainData'
import { showNote, type Call } from './trainActions'
import type { Draft, GuideCatalog, GuideExtra, Offer, RecipeInfo } from './trainTypes'
import { Dialog, useModal } from './ui'
import { fetchSetting, openSetting } from './helpStore'
import { FocusArt, GoalArt, OfferArt, hasFocusArt, hasGoalArt } from './GuidedArt'
import { SECTION_LOOK, type IconName, type Tint } from './trainParts'

type Confirm =
  | { kind: 'goal'; id: string; title: string }
  | { kind: 'apply'; keys: string[]; yours: string[] }
  | { kind: 'recipe'; recipe: RecipeInfo }
  | { kind: 'extras-off' }
  | { kind: 'delete'; recipe: RecipeInfo }

/** How many recommendations show before "Show N more": one row of cards on a desktop. */
export const OFFERS_SHOWN = 3

/** The head of a step's card: the icon tile in the step's tint, "Step N of M" and the title. */
export function StepHead({ n, of, icon, tint, id, children }: { n: number; of: number; icon: IconName; tint: Tint; id?: string; children: ReactNode }) {
  const Icon = I[icon]
  return (
    <div className="gv-card__top">
      <span className={`rz-tint rz-tint--${tint} gv-card__i`}><Icon className="rz-icon" aria-hidden /></span>
      <div className="gv-card__tt">
        <span className="gv-card__step">Step <span className="gv-card__n">{n}</span> of {of}</span>
        <h2 className="gv-card__h" id={id}>{children}</h2>
      </div>
    </div>
  )
}

const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`
/** Scan dataset sits in the photos step too: the classic Wizard's "Check my photos". */
const SCAN = helperById('scan')

function Evidence({ ex }: { ex: GuideExtra }) {
  const tone = evidenceTone(ex.badge)
  const Icon = tone === 'ok' ? I.Check : tone === 'warn' ? I.Warn : I.Info
  return (
    <span className={`rz-badge gv-badge${tone === 'neutral' ? '' : ` rz-badge--${tone}`}`} title={ex.badge_tip} data-evidence={ex.badge}>
      <Icon className="rz-icon" aria-hidden />{ex.badge_text}
    </span>
  )
}

/** "What is this?": the extra's own explanation. A bottom sheet on a phone, a dialog on a desktop. */
function WhatSheet({ ex, onClose }: { ex: GuideExtra; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null)
  useModal(box, onClose)
  const parts: [string, string][] = [['What it does', ex.what], ['What was tested', ex.tested], ['What it costs', ex.cost]]
  return (
    <div className="rz-overlay gv-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="rz-dialog gv-what" role="dialog" aria-modal="true" aria-label={`What is ${ex.title}?`} ref={box}>
        <div className="rz-dialog__head">
          <div className="gv-what__head">
            <h2 className="rz-dialog__title">{ex.title}</h2>
            <Evidence ex={ex} />
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" title="Close" onClick={onClose}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        <div className="rz-dialog__body">
          <p className="gv-what__tip">{ex.badge_tip}</p>
          <dl className="gv-what__list">
            {parts.filter(([, t]) => t).map(([h, t]) => (
              <div key={h}>
                <dt>{h}</dt>
                <dd>{t}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div className="rz-dialog__foot">
          <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  )
}

/** The Guided view. `remember` keeps Guided as the last choice. */
export function GuidedView({ cat, remember }: { cat: GuideCatalog; remember: () => void }) {
  const ctx = useTrain()
  const { draft, layout, schema, changed } = ctx
  const g = draft.guide!
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [confirm, setConfirm] = useState<Confirm | null>(null)
  const [what, setWhat] = useState<GuideExtra | null>(null)
  // "What is this?" opens the setting's full text in the Help panel (the one copy); a server with no text for it keeps the old sheet
  // The latest click wins; an answer that comes late (after another click, or after the view is gone) is dropped.
  const whatSeq = useRef(0)
  useEffect(() => () => { whatSeq.current = -1 }, [])
  const openWhat = (ex: GuideExtra) => {
    const mine = ++whatSeq.current
    const live = () => whatSeq.current === mine
    const from = document.activeElement instanceof HTMLElement ? document.activeElement : null
    fetchSetting(ex.key).then(
      (h) => { if (live()) (h ? openSetting(ex.key, from) : setWhat(ex)) },
      () => { if (live()) setWhat(ex) }
    )
  }
  const [recipe, setRecipe] = useState('')
  const [moreOffers, setMoreOffers] = useState(false)
  const lock = useRef(false)

  // A question (confirm) belongs to the draft it was asked on: when the draft's id or rev moves on (another tab, a
  // replacement) the question is closed, never answered against another draft. Deleting a recipe file does not depend on it.
  const key = draftKey(draft)
  const [confirmKey, setConfirmKey] = useState('')
  const ask = (c: Confirm) => {
    setConfirm(c)
    setConfirmKey(key)
  }
  useEffect(() => {
    if (confirm && confirm.kind !== 'delete' && confirmKey !== key) {
      setConfirm(null)
      setErr('The settings changed while the question was open, so it was closed. Ask again to see it for the settings now.')
    }
  }, [key, confirm, confirmKey])

  /** One Guide write: what waits is sent first, the answer's draft is taken, the note says what was done (with Undo). */
  const run = async (call: () => Promise<Call<{ draft: Draft }>>, done: string, quiet = false): Promise<boolean> => {
    if (lock.current) return false
    lock.current = true
    setBusy(true)
    if (!quiet) setErr(null)
    let r = await call()
    // a draft that moved on under a read-only refresh: once more on the draft it brought
    if (quiet && !r.ok && r.code === 'rev') r = await call()
    lock.current = false
    setBusy(false)
    if (r.ok) {
      if (quiet) {
        // a refresh has no Undo: say what it did (the scan's notices), if anything
        const ns = r.data.draft?.notices ?? []
        if (ns.length) showNote({ tone: ns.some((n) => n.type === 'warning' || n.type === 'negative' || n.level === 'warning') ? 'warn' : 'ok', message: ns[0].message, lines: ns.slice(1).map((n) => n.message), lists: [] })
      } else answerNote(r.data.draft, done)
      return true
    }
    if (quiet) return false
    setErr(r.message)
    // a refusal about what the Guide holds now (no offer, not set up): the page's draft may be older than the server's
    if (r.status === 409 && r.code !== 'rev') void draftStore.load()
    return false
  }

  // opening Guided reads the GPU rows (and the scan, once the host sends one) once, inside the same write lock
  const asked = useRef(false)
  useEffect(() => {
    if (asked.current) return
    asked.current = true
    void run(() => guideCalls.refresh(), '', true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const goalTitle =(id: string) => cat.goals.find((x) => x.id === id)?.title ?? id
  const setUp = async (id: string) => {
    remember()
    await run(() => guideCalls.setup(id), `Set up: ${goalTitle(id)}`)
  }
  const pickGoal = (id: string) => {
    if (busy) return
    if (g.set_up) ask({ kind: 'goal', id, title: goalTitle(id) })
    else void setUp(id)
  }
  const offers = visibleOffers(draft)
  const pending = pendingOffers(draft)
  const labelOf = (k: string) => offerLabel(k, layout, schema, draft)
  const applyAll = () => {
    if (busy || !pending.length) return
    const keys = pending.map((o) => o.key)
    const yours = pending.filter((o) => isYours(o.key, draft, changed)).map((o) => labelOf(o.key))
    if (yours.length) ask({ kind: 'apply', keys, yours })
    else void run(() => guideCalls.use(keys), 'Used the recommendations')
  }
  const recipes = useRecipes()
  const list = recipes.list?.recipes ?? []
  const chosen = list.find((r) => r.id === recipe) ?? null
  const steps = useMemo(() => guidedSteps(layout, draft), [layout, draft])
  const groups = shownExtras(cat, draft)

  const doConfirm = async () => {
    const c = confirm
    setConfirm(null)
    if (!c) return
    // (the effect above closes a stale question; this is the same check at the click itself)
    if (c.kind !== 'delete' && confirmKey !== key) return
    if (c.kind === 'goal') await setUp(c.id)
    else if (c.kind === 'apply') await run(() => guideCalls.use(c.keys), 'Used the recommendations')
    else if (c.kind === 'recipe') await run(() => guideCalls.applyRecipe(c.recipe.id), `Recipe: ${c.recipe.name}`)
    else if (c.kind === 'extras-off') await run(() => guideCalls.extras(false), 'No extras: every extra is off')
    else {
      const why = await deleteRecipe(c.recipe.id)
      if (why) setErr(why)
      else {
        if (recipe === c.recipe.id) setRecipe('')
        showNote({ tone: 'ok', message: `Deleted the recipe ${c.recipe.name}`, lines: [], lists: [] })
      }
    }
  }

  const confirmDialog = () => {
    if (!confirm) return null
    const close = () => setConfirm(null)
    const keep = <button type="button" className="rz-btn rz-btn--secondary" onClick={close}>Keep my settings</button>
    const go = (text: string) => <button type="button" className="rz-btn rz-btn--secondary" onClick={() => void doConfirm()}>{text}</button>
    switch (confirm.kind) {
      case 'goal':
        return confirm.id === g.goal
          ? <Dialog title={`Set up again: ${confirm.title}?`} desc="This puts the goal's recommended settings back over the ones it sets. Undo takes it back." onClose={close} foot={<>{keep}{go('Set up again')}</>} />
          : <Dialog title={`Set up for ${confirm.title}?`} desc="This puts the goal's recommended settings over yours, for the ones it sets. Undo takes it back." onClose={close} foot={<>{keep}{go('Set up')}</>} />
      case 'apply':
        return <Dialog title="Put the recommendations over your values?" desc={`You set ${confirm.yours.join(', ')}. Apply recommended puts the recommendation over ${confirm.yours.length === 1 ? 'it' : 'them'}. Undo takes it back.`} onClose={close} foot={<>{keep}{go('Apply anyway')}</>} />
      case 'recipe':
        return <Dialog title={`Apply the recipe ${confirm.recipe.name}?`} desc={confirm.recipe.builtin
          ? `This is the goal's set-up: it puts the settings of ${confirm.recipe.name} back over the ones it sets. Undo takes it back.`
          : `Applying ${confirm.recipe.name} sets its ${plural(confirm.recipe.count ?? 0, 'setting', 'settings')} and puts every other setting back to the app's value. Your job, folders, datasets, trigger word and files stay. Undo takes it back.`} onClose={close} foot={<>{keep}{go('Apply the recipe')}</>} />
      case 'extras-off':
        return <Dialog title="Switch every extra off?" desc="No switches every experimental extra off, including any you turned on yourself. Undo takes it back." onClose={close} foot={<>{keep}{go('Switch them off')}</>} />
      default:
        return <Dialog title={`Delete the recipe ${confirm.recipe.name}?`} desc="The recipe file is removed from this PC. This cannot be undone." onClose={close} foot={<><button type="button" className="rz-btn rz-btn--secondary" onClick={close}>Keep it</button>{go('Delete the recipe')}</>} />
    }
  }

  const offerRow = (o: Offer) => {
    const yours = !o.applied && isYours(o.key, draft, changed)
    const label = labelOf(o.key)
    const art = o.applied ? null : OfferArt({ k: o.key, now: draft.values[o.key], value: o.value })
    return (
      <li key={o.key} className="gv-offer" data-offer={o.key} data-applied={o.applied || undefined}>
        <div className="gv-offer__main">
          <div className="gv-offer__head">
            <span className="gv-offer__label">{label}</span>
            {yours && <span className="tf-yours"><span className="tf-yours__dot" aria-hidden />yours</span>}
          </div>
          {art && <div className="gv-offer__art">{art}</div>}
          <p className="gv-offer__vals">
            {o.applied ? <>In use: <b>{o.text}</b></> : <>Now <b>{nowText(o, draft)}</b>, recommended <b className="gv-offer__new">{o.text}</b></>}
          </p>
          <p className="gv-offer__why">{o.reason}</p>
          {yours && <p className="gv-offer__yours">You set this value. Use puts the recommendation over it.</p>}
        </div>
        {o.applied ? (
          <span className="rz-badge rz-badge--ok gv-badge"><I.Check className="rz-icon" aria-hidden />In use</span>
        ) : (
          <button type="button" className="rz-btn rz-btn--secondary gv-offer__use" aria-label={`Use the recommendation for ${label}`} disabled={busy} onClick={() => void run(() => guideCalls.use([o.key]), `Use: ${label}`)}>
            Use
          </button>
        )}
      </li>
    )
  }
  const own = list.filter((r) => !r.builtin)
  const idGoal = useId()
  const idRec = useId()
  const idRecipes = useId()
  const idExtras = useId()
  const idMore = useId()
  const shownOffers = moreOffers ? pending : pending.slice(0, OFFERS_SHOWN)
  const total = steps.length + 2
  const facts = (g.gpus.length > 0 || g.scan) && (
    <ul className="gv-facts" aria-label="This PC and your photos">
      {g.gpus.length > 0 && <li className="gv-facts__lead">Recommendations are for:</li>}
      {g.gpus.map((gpu) => <li key={gpu.index}><I.Cpu className="rz-icon" aria-hidden />GPU {gpu.index}: {gpuText(gpu)}</li>)}
      {g.scan && <li><I.Image className="rz-icon" aria-hidden />Photos: {scanText(g.scan)}</li>}
    </ul>
  )

  return (
    <div className="gv" data-busy={busy || undefined}>
      {err && <p className="gv-err" role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}

      <section className="gv-card gv-card--goal" aria-labelledby={idGoal} data-step="what" tabIndex={-1}>
        <StepHead n={1} of={total} icon="User" tint="neutral" id={idGoal}>What are you training?</StepHead>
        <div className="gv-goals" role="group" aria-label="Goal">
          {cat.goals.map((goal) => {
            const Icon = I[iconName(goal.icon)]
            const on = g.set_up && g.goal === goal.id
            return (
              <button key={goal.id} type="button" aria-pressed={on} className="gv-goal" data-goal={goal.id} disabled={busy} onClick={() => pickGoal(goal.id)}>
                <span className="gv-goal__pic" data-goal={goal.id}>{hasGoalArt(goal.id) ? <GoalArt goal={goal.id} /> : <Icon className="rz-icon gv-goal__i" aria-hidden />}</span>
                <span className="gv-goal__body">
                  <span className="gv-goal__t">{goal.title}</span>
                  <span className="gv-goal__x">{goal.text}</span>
                </span>
                {on && <span className="gv-goal__on"><I.Check className="rz-icon" aria-hidden /><span className="rz-sr">Set up</span></span>}
              </button>
            )
          })}
        </div>
        {g.set_up && g.goal === 'character' && (
          <div className="gv-focus">
            <h4 className="gv-focus__h">What should the likeness cover?</h4>
            <div className="gv-focus__row" role="group" aria-label="Focus">
              {cat.focuses.map((f) => {
                const Icon = I[iconName(f.icon)]
                const on = g.focus === f.id
                return (
                  <button key={f.id} type="button" aria-pressed={on} className="gv-opt" data-focus={f.id} disabled={busy} onClick={() => { if (!on) void run(() => guideCalls.focus(f.id), `Focus: ${f.title}`) }}>
                    {hasFocusArt(f.id) ? <FocusArt focus={f.id} /> : <Icon className="rz-icon" aria-hidden />}{f.title}
                  </button>
                )
              })}
            </div>
            {cat.focuses.filter((f) => f.id === g.focus).map((f) => (
              <p key={f.id} className="gv-text" data-focus-text>{f.text}<small className="gv-note">{f.note}</small></p>
            ))}
          </div>
        )}
      </section>

      <section className="gv-card gv-card--recipes" aria-labelledby={idRecipes}>
        <div className="gv-card__top">
          <span className="rz-tint gv-card__i"><I.BookmarkPlus className="rz-icon" aria-hidden /></span>
          <div className="gv-card__tt">
            <h2 className="gv-card__h" id={idRecipes}>Recipes</h2>
            <p className="gv-text">A recipe is a set of settings to start from. The built-in ones are the three goals. Save as recipe, in the Config menu, keeps your own.</p>
          </div>
        </div>
        <div className="gv-recipes">
          <select className="rz-select" aria-label="Recipe" value={recipe} onChange={(e) => setRecipe(e.target.value)}>
            <option value="">Choose a recipe</option>
            <optgroup label="Built in">
              {list.filter((r) => r.builtin).map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
            </optgroup>
            {own.length > 0 && (
              <optgroup label="Yours">
                {own.map((r) => <option key={r.id} value={r.id}>{r.name} ({plural(r.count ?? 0, 'setting', 'settings')})</option>)}
              </optgroup>
            )}
          </select>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={!chosen || busy} onClick={() => chosen && ask({ kind: 'recipe', recipe: chosen })}>
            <I.Download className="rz-icon" aria-hidden />Apply recipe
          </button>
          {chosen && !chosen.builtin && (
            <button type="button" className="rz-iconbtn" aria-label={`Delete the recipe ${chosen.name}`} title="Delete this recipe" disabled={busy} onClick={() => ask({ kind: 'delete', recipe: chosen })}>
              <I.Trash className="rz-icon" aria-hidden />
            </button>
          )}
        </div>
        {recipes.list && recipes.list.unreadable.length > 0 && (
          <p className="gv-quiet">{plural(recipes.list.unreadable.length, 'file in the recipes folder is', 'files in the recipes folder are')} not {recipes.list.unreadable.length === 1 ? 'a recipe' : 'recipes'} and {recipes.list.unreadable.length === 1 ? 'is' : 'are'} left out: {recipes.list.unreadable.join(', ')}.</p>
        )}
        {recipes.error && <p className="gv-quiet">The recipes could not be read: {recipes.error}</p>}
      </section>

      {offers.length === 0 && facts}
      {offers.length > 0 && (
        <section className="gv-rec" aria-labelledby={idRec}>
          <div className="gv-card__top">
            <span className="rz-tint rz-tint--amber gv-card__i"><I.Lightbulb className="rz-icon" aria-hidden /></span>
            <div className="gv-card__tt">
              <h2 className="gv-card__h" id={idRec}>Recommendations</h2>
              <p className="gv-text">For this model and your photos. Use takes one; Apply recommended takes every one that is not in use yet, as one step you can undo.</p>
            </div>
            <button type="button" className="rz-btn rz-btn--secondary gv-rec__all" disabled={busy || pending.length === 0} onClick={applyAll}>
              <I.Sparkles className="rz-icon" aria-hidden />Apply recommended{pending.length > 0 ? ` (${pending.length})` : ''}
            </button>
          </div>
          {facts}
          {pending.length > 0 && <ul className="gv-offers" id={idMore}>{shownOffers.map(offerRow)}</ul>}
          {pending.length > OFFERS_SHOWN && (
            <button type="button" className="rz-btn rz-btn--ghost gv-rec__more" aria-expanded={moreOffers} aria-controls={idMore} onClick={() => setMoreOffers(!moreOffers)}>
              {moreOffers ? <I.ChevronUp className="rz-icon" aria-hidden /> : <I.ChevronDown className="rz-icon" aria-hidden />}
              {moreOffers ? 'Show fewer' : `Show ${pending.length - OFFERS_SHOWN} more`}
            </button>
          )}
          {offers.length > pending.length && (
            <details className="gv-done">
              <summary>Already in use ({offers.length - pending.length})</summary>
              <ul className="gv-offers gv-offers--done">{offers.filter((o) => o.applied).map(offerRow)}</ul>
            </details>
          )}
        </section>
      )}

      {steps.map((s, i) => {
        const look = SECTION_LOOK[s.id]
        return (
          <section key={s.id} className="gv-card" aria-label={s.name} data-step={s.id} tabIndex={-1}>
            <StepHead n={i + 2} of={total} icon={look.icon} tint={look.tint}>{s.name}</StepHead>
            <div className="tf-grid">{s.items.map((it) => <ItemView key={it.id} item={it} />)}</div>
            {s.id === 'dataset' && SCAN && <HelperButton def={SCAN} />}
            {s.items.some((it) => it.id === 'sample_prompts') && (
              <SuggestPrompts goal={g.goal} focus={g.focus} trigger={runTrigger(valueOf(ctx, 'trigger_word'), valueOf(ctx, 'datasets'))} current={valueOf(ctx, 'sample_prompts')} disabled={busy} onWrite={(t) => draftStore.set('sample_prompts', t, false)} />
            )}
          </section>
        )
      })}

      <section className="gv-card" aria-labelledby={idExtras} data-step="extras" tabIndex={-1}>
        <StepHead n={total} of={total} icon="FlaskConical" tint="neutral" id={idExtras}>Experimental extras</StepHead>
        <p className="gv-text">Optional settings that are still being tested. Each says how well it has been tested, and what it costs.</p>
        {!g.extras_open ? (
          <div className="gv-yn">
            <span className="gv-yn__q" id={`${idExtras}-q`}>{g.extras_yes === false ? 'You chose no: every extra is off. Use any?' : 'Use any extras?'}</span>
            <div className="gv-yn__btns" role="group" aria-labelledby={`${idExtras}-q`}>
              <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void run(() => guideCalls.extras(true), 'Extras: yes')}>Yes, show them</button>
              <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => ask({ kind: 'extras-off' })}>No extras</button>
            </div>
          </div>
        ) : (
          <>
            <div className="gv-yn gv-yn--open">
              <span className="gv-yn__q">Extras are open. Switch one on to use it.</span>
              <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => ask({ kind: 'extras-off' })}>No extras</button>
            </div>
            {groups.length === 0 && <p className="gv-quiet">No extra applies to this model and goal.</p>}
            {groups.map((grp) => (
              <div key={grp.group} className="gv-group">
                <h3 className="gv-group__h">{grp.group}</h3>
                <ul className="gv-extras">
                  {grp.extras.map((ex) => {
                    const on = !!g.extras[ex.key]?.on
                    const subs = on ? subItems(ex, layout, draft) : []
                    const kind = ctx.schema?.controls?.[ex.key]?.kind
                    return (
                      <li key={ex.key} className="gv-extra" data-extra={ex.key} data-on={on || undefined}>
                        <div className="gv-extra__head">
                          <span className="gv-extra__title">{ex.title}</span>
                          <Evidence ex={ex} />
                        </div>
                        {ex.short && <p className="gv-extra__short">{ex.short}</p>}
                        <div className="gv-extra__ctl">
                          <ControlView k={ex.key} label={ex.title} />
                          {kind === 'switch' && <span className="gv-extra__state">{on ? 'On' : 'Off'}</span>}
                        </div>
                        <ControlConflicts k={ex.key} />
                        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm gv-extra__what" aria-haspopup="dialog" onClick={() => openWhat(ex)}>
                          <I.Help className="rz-icon" aria-hidden />What is this?
                        </button>
                        {subs.length > 0 && <div className="tf-grid gv-extra__sub">{subs.map((it) => <ItemView key={it.id} item={it} />)}</div>}
                      </li>
                    )
                  })}
                </ul>
              </div>
            ))}
          </>
        )}
      </section>

      <RunAsCard />

      {what && <WhatSheet ex={what} onClose={() => setWhat(null)} />}
      {confirmDialog()}
    </div>
  )
}
