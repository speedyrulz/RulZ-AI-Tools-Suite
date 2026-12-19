// Under the face and body reference boxes: "Add a training dataset" (a menu of the run's ticked datasets; the one chosen is
// added as a line of the box, as on the classic page) and a Browse button that adds a folder the same way.
import { draftStore } from './trainData'
import { addRefPath } from './trainModel'
import { useTrain, valueOf } from './trainCtx'
import { PopMenu, type MenuItem } from './ui'
import { BrowseButton } from './PathBrowse'

export const REFS_KEYS = ['face_refs', 'body_refs']
export const NO_DATASET_TEXT = 'Tick a dataset under Dataset > Datasets first'

/** The folder name of a path: what the menu calls the dataset. */
function baseName(p: string): string {
  const parts = p.replace(/\\/g, '/').split('/').filter(Boolean)
  return parts[parts.length - 1] ?? p
}

export function RefsFromDataset({ k, disabled }: { k: string; disabled: boolean }) {
  const ctx = useTrain()
  const text = typeof valueOf(ctx, k) === 'string' ? (valueOf(ctx, k) as string) : ''
  const rows = valueOf(ctx, 'datasets')
  const paths = (Array.isArray(rows) ? rows : []).map((r) => (r && typeof r === 'object' ? String((r as Record<string, unknown>).path ?? '') : '')).filter(Boolean)
  const add = (path: string) => draftStore.set(k, addRefPath(text, path))
  const items: MenuItem[] = paths.map((p) => ({ label: baseName(p), title: p, onClick: () => add(p) }))
  const none = paths.length === 0
  return (
    <div className="tf-refs">
      {/* (from the button's left edge: the button is the first thing in its card, so a menu hung from its right edge reached
          past the card and was cut off at the page's edge) */}
      <PopMenu label="Add a training dataset" text="Add a training dataset" icon="ListPlus" small refocus align="left" items={items} disabled={disabled || none} />
      <BrowseButton kind="dir" label={`a ${k === 'body_refs' ? 'body' : 'face'} reference folder`} value={text.split(/\r?\n/).filter((l) => l.trim()).pop() ?? ''} disabled={disabled} onPick={add} />
      {none && <span className="tf-refs__why rz-faint">{NO_DATASET_TEXT}</span>}
    </div>
  )
}
