// The inside of a card of Train > All settings: calm rows in one column, and for the big cards a main block (always open)
// followed by folded blocks. A folded block is one line: a chevron, its name, a summary of its values, "N yours", "Needs
// fixing" and, when it has an owner, the switch that turns it on. Which blocks are open is kept in blockOpen.ts.
import { useId } from 'react'
import * as I from './icons'
import { draftStore } from './trainData'
import { itemLabel, itemState, type Group, type Item } from './trainModel'
import { Switch, useTrain, valueOf } from './trainCtx'
import { blockKey, blockNeed, blockNeedsFixing, blockSummary, blockYours, layoutBlocks, type BlockView } from './cardBlocks'
import { useBlockOpen } from './blockOpen'
import { switchConflict } from './conflictsModel'
import { ConflictLines, ItemView, Notes, YoursMark, conflictEntries } from './TrainControls'
import { InfoButton } from './InfoButton'
import { HelpersAfter } from './TrainHelpers'

/** The tiles. A setting and what hangs under it (a readout, the presets, a check button) are one cell, so they stay together. */
function Rows({ items, shownIds }: { items: Item[]; shownIds: string[] }) {
  return (
    <div className="tf-rows">
      {items.map((it) => (
        <div className="tf-cell" key={it.id}>
          <ItemView item={it} rows />
          <HelpersAfter itemId={it.id} shown={shownIds} />
        </div>
      ))}
    </div>
  )
}

/** The owner's switch at the right end of a folded line: on opens the block, off folds it. */
function OwnerSwitch({ owner, controlKey, setOpen, blocked, describedBy }: { owner: Item; controlKey: string; setOpen: (on: boolean) => void; blocked: boolean; describedBy?: string }) {
  const ctx = useTrain()
  const id = useId()
  const label = itemLabel(owner, ctx.schema, ctx.draft) ?? controlKey
  const hint = owner.setting.hint
  const enabled = itemState(owner, ctx.draft, ctx.layout).enabled && ctx.draft.fields[controlKey]?.enabled !== false
  return (
    <span className="tf tbk__sw" data-key={controlKey} id={`set-${controlKey}`}>
      <YoursMark keys={owner.controls} label={label} />
      <InfoButton settingKey={owner.setting.key} label={label} hint={hint} />
      {hint && <span id={`${id}-h`} className="rz-sr">{hint}</span>}
      <Switch on={valueOf(ctx, controlKey) === true} label={label} disabled={!enabled || blocked || !!ctx.resetting[controlKey]} describedBy={[hint ? `${id}-h` : '', describedBy ?? ''].filter(Boolean).join(' ') || undefined} onChange={(v) => { draftStore.set(controlKey, v); setOpen(v) }} />
    </span>
  )
}

function Block({ cardId, view, shownIds }: { cardId: string; view: BlockView; shownIds: string[] }) {
  const ctx = useTrain()
  const id = useId()
  const [open, setOpen] = useBlockOpen(blockKey(cardId, view.def.id))
  const { def, owner } = view
  const yours = blockYours(view, ctx.changed)
  const fix = blockNeedsFixing(view, ctx.unsent, ctx.marks)
  const sum = open ? '' : blockSummary(view, ctx.draft, ctx.layout, ctx.schema)
  const need = blockNeed(def, ctx.draft)
  const ownerKeys = owner?.controls ?? []
  const notes = ownerKeys.map((k) => ctx.draft.fields[k]?.note).filter((n, i, a): n is string => !!n && a.indexOf(n) === i)
  const marks = ownerKeys.flatMap((k) => ctx.marks[k] ?? [])
  const ownerName = owner ? itemLabel(owner, ctx.schema, ctx.draft) ?? def.name : def.name
  // the owner's switch cannot be turned on now (the server's answer, never while it is on): greyed out, with the reason under the head
  const ownerKey = owner && def.owner ? def.owner : null
  const blocked = !!ownerKey && !!switchConflict(ctx.conflicts, ownerKey, valueOf(ctx, ownerKey))
  const why = blocked && ownerKey ? conflictEntries(ctx, [ownerKey], false) : []
  return (
    <div className="tbk" data-open={open} data-block={def.id} data-blocked={blocked || undefined}>
      <div className="tbk__head">
        <h4 className="tbk__h">
          <button type="button" className="tbk__btn" aria-expanded={open} aria-controls={open ? `${id}-b` : undefined} onClick={() => setOpen(!open)}>
            <I.ChevronRight className="rz-icon tbk__chev" aria-hidden />
            <span className="tbk__t">{def.name}</span>
            {yours > 0 && <span className="rz-badge rz-badge--sm rz-badge--accent">{yours} yours</span>}
            {fix && <span className="tp-mark tp-mark--warn"><I.Warn className="rz-icon" aria-hidden />Needs fixing</span>}
            <span className="tbk__s">{sum}</span>
          </button>
        </h4>
        {owner && def.owner && <OwnerSwitch owner={owner} controlKey={def.owner} setOpen={setOpen} blocked={blocked} describedBy={why.length ? `${id}-cx` : undefined} />}
      </div>
      {(notes.length > 0 || marks.length > 0 || why.length > 0) && (
        <div className="tbk__notes">
          <Notes id={`${id}-o`} notes={notes} marks={marks} />
          <ConflictLines id={`${id}-cx`} entries={why} />
        </div>
      )}
      {open && (
        <div className="tbk__body" id={`${id}-b`}>
          {need && <p className={`tbk__need${need.on ? '' : ' tbk__need--off'}`}>{need.on ? <I.Info className="rz-icon" aria-hidden /> : <I.Warn className="rz-icon" aria-hidden />}<span>{need.text}</span></p>}
          {owner && <HelpersAfter itemId={owner.id} shown={shownIds} />}
          {view.items.length > 0 ? <Rows items={view.items} shownIds={shownIds} /> : <p className="tbk__empty">Turn on {ownerName} to use these settings.</p>}
        </div>
      )}
    </div>
  )
}

/** The settings of a shown card: rows, or the card's blocks (main first) when it has them. */
export function CardBody({ group, items }: { group: Group; items: Item[] }) {
  const ctx = useTrain()
  const shownIds = items.map((it) => it.id)
  const views = layoutBlocks(group, ctx.draft, ctx.layout)
  if (!views) return <Rows items={items} shownIds={shownIds} />
  return (
    <div className="tbk-list">
      {views.map((v) => (v.main ? <Rows key={v.def.id} items={v.items} shownIds={shownIds} /> : <Block key={v.def.id} cardId={group.id} view={v} shownIds={shownIds} />))}
    </div>
  )
}
