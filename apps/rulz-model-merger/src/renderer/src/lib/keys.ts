import { QUANT_KEY_NAMES, type QuantKeyName, type QuantKeySource } from '@shared/quant'

export const KEY_LABEL: Record<QuantKeyName, string> = {
  VAST_API_KEY: 'Vast.ai API key',
  HF_TOKEN: 'Hugging Face token',
  CIVITAI_TOKEN: 'Civitai token'
}

/** Where the key in use comes from, in words (never a value). */
export function keySourceLabel(from: QuantKeySource | null | undefined, envVar: string | null | undefined): string {
  if (from === 'app') return 'Set in this app'
  if (from === 'env') return `From the environment (${envVar ?? 'variable'})`
  if (from === 'pc') return 'Saved on this PC (shared with the suite launcher)'
  return 'Not set'
}

/** The keys that were not stored before and are now (by name only; a stored value is never shown). */
export function newlySetKeys(before: Partial<Record<QuantKeyName, boolean>> | undefined, after: Partial<Record<QuantKeyName, boolean>>): QuantKeyName[] {
  return QUANT_KEY_NAMES.filter((n) => !before?.[n] && after[n])
}

/** What to tell the user after "Import from a .env file". */
export function importEnvMessage(names: QuantKeyName[]): string {
  return names.length > 0 ? `Imported: ${names.map((n) => KEY_LABEL[n]).join(', ')}.` : 'No new key was stored. A key that was already set may have been replaced.'
}
