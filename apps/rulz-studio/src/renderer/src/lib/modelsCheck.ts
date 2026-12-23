// Words for the Models check: what a recipe row and a missing file say. Pure, so it is tested without a window.
import type { MissingModelFile, RecipeReadiness, ServerModelsReport } from '@shared/modelsCheck'

const plural = (n: number, one: string, many: string): string => `${n} ${n === 1 ? one : many}`

/** A size as GiB (1024 x 1024 x 1024 bytes, what the file manager shows), one decimal. */
export function formatBytes(bytes: number): string {
  const gib = bytes / 1024 ** 3
  return gib >= 0.1 ? `${gib.toFixed(1)} GiB` : `${Math.max(1, Math.round(bytes / 1024 ** 2))} MiB`
}

/** One recipe's state in a few words: "Ready", or what is missing. */
export function readinessText(r: RecipeReadiness): string {
  if (r.problem) return `Could not be checked: ${r.problem}`
  if (r.ok) return 'Ready'
  const parts: string[] = []
  if (r.missingFiles.length > 0) parts.push(`missing ${plural(r.missingFiles.length, 'model file', 'model files')}`)
  if (r.missingNodes.length > 0) parts.push(`missing ${plural(r.missingNodes.length, 'node', 'nodes')} (${r.missingNodes.join(', ')})`)
  if (r.otherProblems > 0) parts.push(plural(r.otherProblems, 'setting the server does not accept', 'settings the server does not accept'))
  const text = parts.join(', ')
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : 'Not ready'
}

/** "12 of 14 ready" for a server. */
export function summaryText(s: ServerModelsReport): string {
  if (!s.online) return s.error ?? 'Not checked'
  const ready = s.recipes.filter((r) => r.ok).length
  return `${ready} of ${s.recipes.length} ready`
}

/** The recipes that are not ready first (the ones to act on), each group in the order the recipes come. */
export function sortedRecipes(rows: RecipeReadiness[]): RecipeReadiness[] {
  return [...rows.filter((r) => !r.ok), ...rows.filter((r) => r.ok)]
}

/** What to say about where to get a missing file: its size and licence, or that RulZ Render does not know it. */
export function downloadText(f: MissingModelFile): string {
  if (!f.download) return 'RulZ Render has no download for this file. Get it from where you found the model.'
  const size = formatBytes(f.download.sizeBytes)
  return f.download.gated ? `${size}. Hugging Face asks for a licence click before the download.` : size
}

/** The line under the list of missing files of a server: total size, and the files that are not counted. */
export function totalText(s: ServerModelsReport): string {
  if (s.missingFiles.length === 0) return ''
  const known = s.missingFiles.length - s.unknownFiles
  const parts: string[] = []
  if (known > 0) parts.push(`${formatBytes(s.missingBytes)} to download (${plural(known, 'file', 'files')})`)
  if (s.unknownFiles > 0) parts.push(`${plural(s.unknownFiles, 'file', 'files')} with no known download, not counted`)
  return parts.join('; ')
}
