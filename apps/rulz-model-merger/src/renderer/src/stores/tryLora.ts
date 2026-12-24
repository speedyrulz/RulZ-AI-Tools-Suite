// "Try this LoRA": fills the Merge page and the Sweep form for a saved LoRA, and takes that back with Undo. Nothing renders
// until the user presses Start sweep.
import { toast } from 'sonner'
import type { MergeRecipe, MergeSourceKind } from '@shared/merge'
import { snapshotChanged, snapshotOf } from '../lib/history'
import { LORA_SWEEP_FORM, NOT_CONNECTED_TEXT, findListed, loraSweepRecipe, notListedText, pickSweepForm } from '../lib/tryLora'
import { useApp } from './app'
import { useExtract } from './extract'
import { useGrid } from './grid'
import { useMerge } from './merge'

export const UNDO_GONE_TEXT = 'Nothing was undone: the merge or the sweep settings were changed after the setup.'
/** Long enough to look at the Sweep page first. */
const UNDO_MS = 20_000
let undoToast: string | number | undefined

export function isComfyConnected(status: ReturnType<typeof useApp.getState>['status']): boolean {
  return !!status?.reachable && (status.own || status.sharedQueueAccepted)
}

/** What the setup writes, as it is now. Undo compares it to know whether the user changed something since. */
function written(): { recipe: MergeRecipe; nameTouched: boolean; form: typeof LORA_SWEEP_FORM } {
  const m = useMerge.getState()
  return { recipe: m.recipe, nameTouched: m.nameTouched, form: pickSweepForm(useGrid.getState()) }
}

function putMerge(recipe: MergeRecipe, nameTouched: boolean): void {
  useMerge.getState().replaceRecipe(recipe)
  // replaceRecipe counts the name as typed; here it is not always.
  useMerge.setState({ nameTouched })
}

function apply(kind: MergeSourceKind, base: string, lora: string): void {
  const before = written()
  const half = useExtract.getState().mode
  putMerge(loraSweepRecipe(kind, base, lora), false)
  useGrid.setState({ ...LORA_SWEEP_FORM, pendingStart: null })
  const after = snapshotOf(written())
  const undo = (): void => {
    if (snapshotChanged(after, written())) {
      toast.info(UNDO_GONE_TEXT)
      return
    }
    // A half the user opened since stays open.
    const now = useExtract.getState().mode
    putMerge(before.recipe, before.nameTouched)
    useExtract.getState().setMode(now === 'merge' ? half : now)
    useGrid.setState({ ...before.form, pendingStart: null })
  }
  if (undoToast !== undefined) toast.dismiss(undoToast)
  undoToast = toast.success('Sweep set up', { description: 'Press Start sweep to render it.', duration: UNDO_MS, action: { label: 'Undo', onClick: undo } })
  useApp.getState().setPage('sweep')
}

/**
 * Sets up the sweep, with the server's own spelling of both names. Resolves with why it did not (nothing is changed then),
 * or null. `wanted` turns false when the dialog is closed while the lists are read: then nothing happens.
 */
export async function setUpLoraSweep(req: { lora: string; kind: MergeSourceKind; base: string }, wanted: () => boolean = () => true): Promise<string | null> {
  const find = (): { lora: string | null; base: string | null } => {
    const caps = useApp.getState().capabilities
    return {
      lora: findListed(req.lora, caps?.loras ?? []),
      base: findListed(req.base, (req.kind === 'checkpoint' ? caps?.checkpoints : caps?.diffusionModels) ?? [])
    }
  }
  if (!isComfyConnected(useApp.getState().status)) return NOT_CONNECTED_TEXT
  let found = find()
  if (!found.lora || !found.base) {
    // The lists were read before the file was saved, perhaps: read them once more.
    await useApp.getState().refreshCapabilities()
    if (!wanted()) return null
    if (!isComfyConnected(useApp.getState().status)) return NOT_CONNECTED_TEXT
    found = find()
  }
  if (!found.lora || !found.base) {
    const failed = useApp.getState().capabilitiesError
    if (failed) return `The server's model lists could not be read: ${failed}`
    return found.lora ? notListedText('base model', req.base) : notListedText('file', req.lora)
  }
  apply(req.kind, found.base, found.lora)
  return null
}
