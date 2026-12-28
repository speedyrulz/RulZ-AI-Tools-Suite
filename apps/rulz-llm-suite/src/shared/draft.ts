import type { DraftKind, LoadConfig, ModelEntry, SidecarFile } from './types'

/**
 * How each kind is written in a file name. DFlash2 heads run as `dflash` too: llama.cpp has one --spec-type for the family
 * and picks the driver from the head in the loaded file.
 */
const KIND_WORDS: Record<DraftKind, string> = { mtp: 'mtp', eagle3: 'eagle3', dflash: 'dflash(?:v?\\d+)?', dspark: 'dspark' }
const KIND_IN_NAME = (Object.keys(KIND_WORDS) as DraftKind[]).map((kind) => ({ kind, word: new RegExp(`(^|[-_. ])${KIND_WORDS[kind]}([-_. ]|$)`) }))

/** A file name that starts with a draft kind, the way most draft heads are named ("mtp-<model>.gguf"). */
export const DRAFT_PREFIX = new RegExp(`^(?:${Object.values(KIND_WORDS).join('|')})[-_. ]`, 'i')

/** GGUF architectures that only a draft head has. An MTP head has its model's architecture, so it is known by its name. */
const KIND_OF_ARCHITECTURE = new Map<string, DraftKind>([
  ['eagle3', 'eagle3'],
  ['dflash', 'dflash'],
  ['dflash2', 'dflash'],
  ['dspark', 'dspark']
])

/** The kind of a file whose architecture is a draft head's own; undefined for every other architecture. */
export function draftKindOfArchitecture(architecture: string | undefined): DraftKind | undefined {
  return architecture ? KIND_OF_ARCHITECTURE.get(architecture.toLowerCase()) : undefined
}

/**
 * The kind of a draft head: from its GGUF architecture where that was read and says it, else from its name. Draft heads are
 * named after their format, e.g. "mtp-<model>.gguf" or "<model>-DFlash2-Q8_0.gguf".
 */
export function draftKind(fileName: string, architecture?: string): DraftKind | undefined {
  const own = draftKindOfArchitecture(architecture)
  if (own) return own
  const base = fileName.replace(/\.gguf$/i, '').toLowerCase()
  return KIND_IN_NAME.find((k) => k.word.test(base))?.kind
}

/**
 * Draft tokens per step for draftTokens 'auto'. MTP: 2 beat llama.cpp's default of 3 in every matched run on a 26B-A4B MoE
 * with its MTP head. DFlash heads guess a block of tokens at once and are commonly run with up to 7; that is a convention,
 * not a measurement made with this app. EAGLE-3 and DSpark keep the 2 they always had, also unmeasured.
 */
export const AUTO_DRAFT_TOKENS: Record<DraftKind, number> = { mtp: 2, eagle3: 2, dflash: 7, dspark: 2 }

/** The draft length a load passes for a draft of this kind; null = leave it to llama.cpp. A number the user set is kept. */
export function draftTokensFor(cfg: Pick<LoadConfig, 'draftTokens'>, kind: DraftKind): number | null {
  return cfg.draftTokens === 'auto' ? AUTO_DRAFT_TOKENS[kind] : cfg.draftTokens
}

/** Every separate draft file in the library, once each, by file name. */
export function draftFiles(models: ModelEntry[]): SidecarFile[] {
  const byPath = new Map<string, SidecarFile>()
  for (const m of models) {
    for (const d of m.libraryDrafts ?? []) byPath.set(d.path, d)
    if (m.draftSidecar?.kind) byPath.set(m.draftSidecar.path, m.draftSidecar)
    if (m.draft?.kind && !m.draft.builtIn) byPath.set(m.draft.path, m.draft)
  }
  return [...byPath.values()].sort((a, b) => fileName(a.path).localeCompare(fileName(b.path)))
}

/** The draft a load will use: the chosen one, or the one found with the model; undefined = none. */
export function resolveDraft(model: ModelEntry, cfg: LoadConfig, models: ModelEntry[]): SidecarFile | undefined {
  const choice = cfg.draftFile
  if (choice === null) return model.draft?.kind ? model.draft : undefined
  if (choice === 'builtin') return model.info?.mtpLayers ? { path: model.path, sizeBytes: 0, kind: 'mtp', builtIn: true } : undefined
  const known = draftFiles(models).find((d) => d.path === choice)
  if (known) return known
  // A file that isn't in the library (moved, or outside the models folder): nobody read it, so trust its name.
  return { path: choice, sizeBytes: 0, kind: draftKind(fileName(choice)) ?? 'mtp' }
}

export function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path
}
