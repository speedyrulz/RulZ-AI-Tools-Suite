// The fit verdict: the start of a remote GGUF is read with HTTP Range requests, parsed with the same GGUF code My Models
// uses, and rated with estimateMemory against the free GPU memory. No download, no Electron.
import type { DiscoverChoice, DiscoverVerdict, DiscoverFit } from '@shared/discover'
import type { GgufInfo, LoadConfig, MemoryEstimate, ModelEntry } from '@shared/types'
import { infoFromHeaders, NeedMoreBytes, parseGgufBuffer, type GgufHeader } from '../models/gguf'
import { displayName } from '../models/library'
import { hubFailure, hubGet, resolveUrl, type HubDeps } from './hub'

const MiB = 1024 * 1024
/** First read of the first file; most headers (tokenizer included) fit. Each retry reads four times as much. */
export const FIRST_READ = 8 * MiB
/** Largest header read; a bigger one gives the file-size verdict. */
export const MAX_HEADER = 64 * MiB
/** Other shards only hold a short header and their tensor list. */
export const SHARD_READ = 1 * MiB
const MAX_SHARD_READS = 200
const SHARD_PARALLEL = 4

/** Reads up to `n` bytes of a response body, then drops the rest of the transfer. */
async function readPrefix(res: Response, n: number): Promise<Buffer> {
  if (!res.body) return Buffer.alloc(0)
  const reader = res.body.getReader()
  const parts: Buffer[] = []
  let have = 0
  try {
    while (have < n) {
      const { done, value } = await reader.read()
      if (done || !value) break
      parts.push(Buffer.from(value.buffer, value.byteOffset, Math.min(value.length, n - have)))
      have += Math.min(value.length, n - have)
    }
  } finally {
    await reader.cancel().catch(() => undefined)
  }
  return Buffer.concat(parts)
}

/** The first `n` bytes of a file (a Range request; a server that ignores it still sends the start). */
async function fetchPrefix(deps: HubDeps, repo: string, revision: string, path: string, n: number): Promise<Buffer> {
  const { res, withToken } = await hubGet(deps, resolveUrl(repo, revision, path), { headers: { Range: `bytes=0-${n - 1}` } })
  if (res.status !== 200 && res.status !== 206) {
    await res.body?.cancel().catch(() => undefined)
    throw hubFailure(res, withToken)
  }
  return readPrefix(res, n)
}

/**
 * The header of one remote file: the first `first` bytes are read and parsed, and when the header runs longer the read
 * is repeated with four times as much, up to `cap`. `size` is the size of the whole file.
 */
export async function readRemoteHeader(deps: HubDeps, repo: string, revision: string, path: string, size: number, first = FIRST_READ, cap = MAX_HEADER): Promise<GgufHeader> {
  for (let want = Math.min(first, size); ; want = Math.min(want * 4, cap, size)) {
    const bytes = await fetchPrefix(deps, repo, revision, path, want)
    try {
      return parseGgufBuffer(bytes, size)
    } catch (err) {
      if (!(err instanceof NeedMoreBytes)) throw err
      if (bytes.length < want) throw new Error('The server sent less of the file than asked for.')
      if (want >= size || want >= cap) throw new Error('The GGUF header is longer than can be read here.')
    }
  }
}

/** The GGUF info of a choice from the headers of its files (every shard's, so tensor sizes cover the whole model). */
export async function readChoiceInfo(deps: HubDeps, repo: string, revision: string, choice: Pick<DiscoverChoice, 'files'>): Promise<GgufInfo> {
  const [firstFile, ...rest] = choice.files
  const first = await readRemoteHeader(deps, repo, revision, firstFile.path, firstFile.sizeBytes)
  const others: (GgufHeader | null)[] = rest.map(() => null)
  if (rest.length && rest.length <= MAX_SHARD_READS) {
    let next = 0
    const worker = async (): Promise<void> => {
      while (next < rest.length) {
        const i = next++
        // A shard that cannot be read only costs the exact tensor sizes, not the verdict.
        others[i] = await readRemoteHeader(deps, repo, revision, rest[i].path, rest[i].sizeBytes, SHARD_READ).catch(() => null)
      }
    }
    await Promise.all(Array.from({ length: Math.min(SHARD_PARALLEL, rest.length) }, worker))
  }
  return infoFromHeaders(first, others, firstFile.name)
}

// ---------- Rating ----------

const gib = (n: number): string => `${(n / 1024 ** 3).toFixed(n >= 100 * 1024 ** 3 ? 0 : 1)} GB`

/** What the estimate and its inputs said, as the verdict the page shows. Pure; unit-tested. */
export function rate(estimate: MemoryEstimate, basis: 'header' | 'fileSize'): { state: DiscoverFit; reason: string } {
  const free = estimate.freeVramBytes
  const suffix = basis === 'fileSize' ? ' This uses the file size only, because the file header could not be read.' : ''
  if (free === null) return { state: 'unknown', reason: `Free GPU memory is not known, so the fit cannot be rated.${suffix}` }
  const need = `${gib(estimate.gpuBytes)} of GPU memory`
  const have = `${gib(free)} free`
  switch (estimate.verdict) {
    case 'fits':
      return { state: 'fits', reason: `Fits on your GPU${estimate.perGpu.length > 1 ? 's' : ''}: needs about ${need}, ${have}.${suffix}` }
    case 'partial':
      return { state: 'partial', reason: `Too big for the GPU memory alone (about ${need}, ${have}). Some layers would run on the CPU, which is slower.${suffix}` }
    case 'tight':
      return { state: 'wontFit', reason: `Needs more memory than this PC has free (about ${need}, ${have}).${suffix}` }
    default:
      return { state: 'unknown', reason: `The fit could not be rated.${suffix}` }
  }
}

export interface VerdictDeps {
  hub: HubDeps
  /** The user's default load settings. */
  defaultLoad: () => LoadConfig
  /** The memory estimate for a model with these settings against the memory free now. */
  fit: (model: ModelEntry, cfg: LoadConfig) => MemoryEstimate
  now?: () => number
}

/** Parsed headers by repository, commit and choice: a commit never changes, so these stay valid. The verdict itself is made again each time, because free memory changes. */
const CACHE_MAX = 128

export class VerdictService {
  private infos = new Map<string, GgufInfo>()

  constructor(private readonly deps: VerdictDeps) {}

  async verdict(repo: string, revision: string, choice: DiscoverChoice): Promise<DiscoverVerdict> {
    const key = `${repo}@${revision}:${choice.id}`
    let info: GgufInfo | null = this.infos.get(key) ?? null
    let headerError = ''
    if (!info) {
      try {
        info = await readChoiceInfo(this.deps.hub, repo, revision, choice)
        if (this.infos.size >= CACHE_MAX) this.infos.delete(this.infos.keys().next().value as string)
        this.infos.set(key, info)
      } catch (err) {
        headerError = err instanceof Error ? err.message : String(err)
      }
    }
    const base = { repo, revision, choiceId: choice.id, modelBytes: choice.sizeBytes, checkedAt: (this.deps.now ?? Date.now)() }
    if (info?.type === 'adapter' || info?.adapterType) {
      return { ...base, state: 'unknown', reason: 'This file is a LoRA adapter, not a model. It needs its base model.', basis: 'header', estimate: null, freeVramBytes: null, totalVramBytes: null, contextLength: info.contextLength ?? null, architecture: info.architecture, layers: info.blockCount ?? null }
    }
    if (info?.architecture === 'clip' || info?.type === 'mmproj') {
      return { ...base, state: 'unknown', reason: 'This file is a vision projector, not a model.', basis: 'header', estimate: null, freeVramBytes: null, totalVramBytes: null, contextLength: null, architecture: info.architecture, layers: null }
    }
    const model: ModelEntry = {
      id: `discover:${repo}/${choice.id}`,
      name: displayName(choice.files[0].name),
      folder: '',
      path: choice.files[0].path,
      files: choice.files.map((f) => f.path),
      sizeBytes: choice.sizeBytes,
      info,
      modifiedAt: 0
    }
    let estimate: MemoryEstimate
    try {
      estimate = this.deps.fit(model, this.deps.defaultLoad())
    } catch (err) {
      return { ...base, state: 'unknown', reason: `The fit could not be rated: ${err instanceof Error ? err.message : String(err)}`, basis: info ? 'header' : 'fileSize', estimate: null, freeVramBytes: null, totalVramBytes: null, contextLength: null, architecture: info?.architecture ?? null, layers: info?.blockCount ?? null }
    }
    const basis = info ? 'header' : 'fileSize'
    const { state, reason } = rate(estimate, basis)
    const refused = headerError && /gated|refused|token/i.test(headerError) ? ` ${headerError}` : ''
    return {
      ...base,
      state,
      reason: `${reason}${refused}`,
      basis,
      estimate,
      freeVramBytes: estimate.freeVramBytes,
      totalVramBytes: estimate.perGpu.length ? estimate.perGpu.reduce((sum, g) => sum + g.totalBytes, 0) : null,
      contextLength: estimate.contextLength,
      architecture: info?.architecture ?? null,
      layers: info?.blockCount ?? null
    }
  }
}
