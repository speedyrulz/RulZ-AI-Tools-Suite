// Groups a repository's GGUF files into the choices the Discover page offers. Pure; unit-tested.
import type { DiscoverChoice, DiscoverExtra, DiscoverFile } from '@shared/discover'
import { draftKind } from '@shared/draft'
import { quantFromName } from '../models/gguf'
import { classifyFile, displayName } from '../models/library'
import { expandShards } from '../remote/models'
import type { RepoFile } from './hub'

const GGUF = /\.gguf$/i
const SHARD_FIRST = /-00001-of-\d{5}\.gguf$/i

const baseName = (p: string): string => p.slice(p.lastIndexOf('/') + 1)
const folderOf = (p: string): string => (p.includes('/') ? p.slice(0, p.lastIndexOf('/')) : '')

const toFile = (f: RepoFile): DiscoverFile => ({ path: f.path, name: baseName(f.path), sizeBytes: f.size, sha256: f.sha256 })

export interface RepoChoices {
  choices: Omit<DiscoverChoice, 'onDisk'>[]
  extras: DiscoverExtra[]
}

/**
 * One choice per quantization: an unsplit file is one choice, the shards of a split file (`-00001-of-00003.gguf`) are
 * one choice with their total size. Projectors (`mmproj*.gguf`) and draft heads (MTP and the like) are extras, not
 * choices. Files in folders work the same. Smallest choice first.
 */
export function groupRepoFiles(files: RepoFile[]): RepoChoices {
  const gguf = files.filter((f) => GGUF.test(f.path))
  const byPath = new Map(gguf.map((f) => [f.path, f]))
  const extras: DiscoverExtra[] = []
  const raw: Omit<DiscoverChoice, 'onDisk' | 'label' | 'suggestedExtras'>[] = []

  for (const f of gguf) {
    const name = baseName(f.path)
    const kind = classifyFile(name, null)
    // The other shards are part of their first shard's choice.
    if (kind === 'shard') continue
    if (kind === 'mmproj' || kind === 'draft') {
      const dk = draftKind(name)
      extras.push({ ...toFile(f), kind, ...(kind === 'draft' && dk ? { draftKind: dk } : {}), folder: folderOf(f.path) })
      continue
    }
    if (kind !== 'model') continue
    const paths = SHARD_FIRST.test(name) ? expandShards(f.path) : [f.path]
    const found = paths.map((p) => byPath.get(p))
    const have = found.filter((x): x is RepoFile => !!x)
    const missing = paths.filter((_, i) => !found[i])
    raw.push({
      id: f.path,
      quantization: quantFromName(name) ?? null,
      folder: folderOf(f.path),
      files: have.map(toFile),
      sizeBytes: have.reduce((sum, x) => sum + x.size, 0),
      complete: missing.length === 0,
      missing
    })
  }

  // The quantization is the label; two choices with the same one (different file names) are told apart by name.
  const counts = new Map<string, number>()
  for (const c of raw) {
    const key = c.quantization ?? displayName(baseName(c.id))
    counts.set(key, (counts.get(key) ?? 0) + 1)
  }
  extras.sort((a, b) => a.path.localeCompare(b.path))
  const choices = raw.map((c) => {
    const key = c.quantization ?? displayName(baseName(c.id))
    const label = (counts.get(key) ?? 0) > 1 ? displayName(baseName(c.id)) : key
    const suggestedExtras = extras.filter((e) => e.folder === c.folder || e.folder === '').map((e) => e.path)
    return { ...c, label, suggestedExtras }
  })
  choices.sort((a, b) => a.sizeBytes - b.sizeBytes || a.label.localeCompare(b.label))
  return { choices, extras }
}
