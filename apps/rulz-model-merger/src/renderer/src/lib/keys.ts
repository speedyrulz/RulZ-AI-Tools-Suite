import { QUANT_KEY_NAMES, type QuantKeyName } from '@shared/quant'

export const KEY_LABEL: Record<QuantKeyName, string> = {
  VAST_API_KEY: 'Vast.ai API key',
  HF_TOKEN: 'Hugging Face token',
  CIVITAI_TOKEN: 'Civitai token'
}

/** The keys that were not stored before and are now (by name only; a stored value is never shown). */
export function newlySetKeys(before: Partial<Record<QuantKeyName, boolean>> | undefined, after: Partial<Record<QuantKeyName, boolean>>): QuantKeyName[] {
  return QUANT_KEY_NAMES.filter((n) => !before?.[n] && after[n])
}

/** What to tell the user after "Import from a .env file". */
export function importEnvMessage(names: QuantKeyName[]): string {
  return names.length > 0 ? `Imported: ${names.map((n) => KEY_LABEL[n]).join(', ')}.` : 'No new key was stored. A key that was already set may have been replaced.'
}
