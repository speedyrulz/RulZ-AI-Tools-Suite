// The block boxes under the Blocks setting (`lora_blocks`): the classic page's presets and one tick box per block,
// two-way with the text (docs/new-ui-contract.md, "Parity release 4.105.0, slice J"). Ticking writes the same compact
// text the classic page writes; typing in the text box moves the ticks; an empty text is every block ticked. The count of
// blocks is the draft's (`fields.lora_blocks.blocks`: it follows the model), so the boxes follow the model too.
import { useRef } from 'react'
import { TickBox, useTrain, valueOf } from './trainCtx'
import { draftStore } from './trainData'
import { PRESETS, countText, inverted, selectionOf, textOfPreset, toggled } from './blockPickerModel'
import './blockPicker.css'

export function BlockPicker({ k, disabled }: { k: string; disabled: boolean }) {
  const ctx = useTrain()
  const n = ctx.draft.fields[k]?.blocks
  const value = valueOf(ctx, k)
  const text = typeof value === 'string' ? value : value == null ? '' : String(value)
  // a text that cannot be read leaves the boxes as they were (the classic page does the same)
  const last = useRef<Set<number> | null>(null)
  if (!n || n < 1) return null
  const read = selectionOf(text, n)
  if (read) last.current = read
  const shown = read ?? last.current ?? selectionOf('', n)!
  const write = (t: string) => draftStore.set(k, t)
  return (
    <div className="bp" role="group" aria-label="Blocks to train">
      <div className="bp__presets" role="group" aria-label="Block presets">
        <span className="bp__lead rz-faint">Presets</span>
        {PRESETS.map((p) => (
          <button key={p.id} type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={disabled} onClick={() => write(textOfPreset(p.pick(n), n))}>{p.label}</button>
        ))}
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={disabled} onClick={() => write(textOfPreset(inverted(shown, n), n))}>Invert</button>
      </div>
      <div className="bp__grid">
        {Array.from({ length: n }, (_, i) => (
          <label key={i} className={`bp__cell${disabled ? ' bp__cell--off' : ''}`}>
            <TickBox on={shown.has(i)} disabled={disabled} label={`Block ${i}`} onChange={(v) => write(toggled(shown, i, v, n))} />
            <span>{i}</span>
          </label>
        ))}
      </div>
      <p className="bp__count rz-faint" aria-live="polite">{countText(shown, n)}</p>
    </div>
  )
}
