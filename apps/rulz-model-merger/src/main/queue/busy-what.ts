// What heavy thing the user started directly is still going. The queue waits for it before it starts a job. Every service
// counts, the ones that clear their busy flag after their last job event included, and a running rank table counts too (a
// LoRA merge that started now would stop it).
export interface HeavyServices {
  merge: { isBusy(): boolean }
  lora: { isBusy(): boolean; isTableRunning(): boolean; isBlockTableRunning?(): boolean }
  extract: { readonly isBusy: boolean }
  combine: { readonly isBusy: boolean }
  diff: { readonly isBusy: boolean }
  quant: { isBusy(): boolean }
  grids: { isBusy(): boolean }
  scores: { isBusy(): boolean }
  likeness?: { isBusy(): boolean }
}

/** Words for "Waiting for <what> to finish.", or null when nothing runs. */
export function heavyBusyWhat(s: HeavyServices): string | null {
  if (s.merge.isBusy()) return 'a merge'
  if (s.lora.isBusy()) return 'a LoRA merge'
  if (s.lora.isTableRunning()) return s.lora.isBlockTableRunning?.() ? 'the block table' : 'the rank table'
  if (s.extract.isBusy) return 'an extract'
  if (s.combine.isBusy) return 'a merge of fine-tunes'
  if (s.diff.isBusy) return 'a comparison'
  if (s.quant.isBusy()) return 'a quantize run'
  if (s.grids.isBusy()) return 'a sweep'
  if (s.scores.isBusy()) return 'the scores or a reference image'
  if (s.likeness?.isBusy()) return 'the likeness scores'
  return null
}
