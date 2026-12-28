import { AlertTriangle, Check, Download, HardDrive, Layers, Lock, RefreshCw } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { isBasalt } from '@shared/basalt'
import { choicesOf, type DiscoverChoice, type DiscoverExtra, type DiscoverFormat, type DiscoverRepoFiles } from '@shared/discover'
import { cn, formatBytes } from '../../lib/format'
import { useDiscover, verdictKey } from '../../stores/discover'
import { Badge, Button } from '../ui'
import { VerdictBadge } from './VerdictBadge'

const MAX_CONCURRENT_VERDICTS = 2

export function RepoDetail() {
  const selected = useDiscover((s) => s.selected)
  const format = useDiscover((s) => s.format)
  const files = useDiscover((s) => s.files)
  const filesLoading = useDiscover((s) => s.filesLoading)
  const filesError = useDiscover((s) => s.filesError)
  const verdicts = useDiscover((s) => s.verdicts)
  const selectRepo = useDiscover((s) => s.selectRepo)
  const loadVerdict = useDiscover((s) => s.loadVerdict)
  const download = useDiscover((s) => s.download)

  const choices = useMemo(() => (files ? choicesOf(files, format) : []), [files, format])

  const [selectedChoiceId, setSelectedChoiceId] = useState<string | null>(null)
  const [extrasByChoice, setExtrasByChoice] = useState<Record<string, string[]>>({})
  const [visibleChoices, setVisibleChoices] = useState<Record<string, boolean>>({})
  const [downloadingId, setDownloadingId] = useState<string | null>(null)

  const listRef = useRef<HTMLDivElement>(null)
  const rowNodes = useRef<Map<string, HTMLDivElement>>(new Map())
  const observerRef = useRef<IntersectionObserver | null>(null)

  // Reset choice selection and visibility when the loaded repository or the format changes.
  useEffect(() => {
    if (!files) {
      setSelectedChoiceId(null)
      setExtrasByChoice({})
      setVisibleChoices({})
      return
    }
    const first = choices.find((c) => c.complete) ?? choices[0] ?? null
    setSelectedChoiceId(first ? first.id : null)
    const initialExtras: Record<string, string[]> = {}
    for (const c of choices) initialExtras[c.id] = [...c.suggestedExtras]
    setExtrasByChoice(initialExtras)
    setVisibleChoices({})
  }, [files?.repo, files?.revision, format])

  // Observe which choice rows are scrolled into view so verdicts load lazily.
  useEffect(() => {
    if (!files || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver(
      (entries) => {
        setVisibleChoices((prev) => {
          let changed = false
          const next = { ...prev }
          for (const entry of entries) {
            const id = (entry.target as HTMLElement).dataset.choiceId
            if (!id) continue
            if (entry.isIntersecting && !next[id]) {
              next[id] = true
              changed = true
            }
          }
          return changed ? next : prev
        })
      },
      { root: listRef.current, rootMargin: '80px 0px', threshold: 0.05 }
    )
    observerRef.current = observer
    for (const node of rowNodes.current.values()) observer.observe(node)
    return () => {
      observer.disconnect()
      observerRef.current = null
    }
  }, [files?.repo, files?.revision, format])

  const registerRow = useCallback((choiceId: string, node: HTMLDivElement | null) => {
    const prev = rowNodes.current.get(choiceId)
    if (prev && observerRef.current) observerRef.current.unobserve(prev)
    if (node) {
      rowNodes.current.set(choiceId, node)
      observerRef.current?.observe(node)
    } else {
      rowNodes.current.delete(choiceId)
    }
  }, [])

  // Queue verdicts for visible choices a few at a time.
  useEffect(() => {
    if (!files) return
    let inFlight = 0
    for (const c of choices) {
      if (verdicts[verdictKey(files.repo, files.revision, c.id)]?.status === 'loading') inFlight++
    }
    if (inFlight >= MAX_CONCURRENT_VERDICTS) return

    for (const c of choices) {
      if (inFlight >= MAX_CONCURRENT_VERDICTS) break
      if (!visibleChoices[c.id]) continue
      if (verdicts[verdictKey(files.repo, files.revision, c.id)]) continue
      inFlight++
      void loadVerdict(c.id)
    }
  }, [files, choices, visibleChoices, verdicts, loadVerdict])

  const toggleExtra = (choiceId: string, extraPath: string): void => {
    setExtrasByChoice((prev) => {
      const current = prev[choiceId] ?? []
      const next = current.includes(extraPath) ? current.filter((p) => p !== extraPath) : [...current, extraPath]
      return { ...prev, [choiceId]: next }
    })
  }

  const handleDownload = async (choice: DiscoverChoice): Promise<void> => {
    if (!choice.complete || downloadingId) return
    setDownloadingId(choice.id)
    try {
      await download(choice.id, extrasByChoice[choice.id] ?? choice.suggestedExtras)
    } finally {
      setDownloadingId(null)
    }
  }

  if (!selected) {
    return (
      <div className="flex min-w-0 flex-1 items-center justify-center p-8 text-center">
        <div className="max-w-sm space-y-1.5">
          <div className="text-sm font-medium text-text">Select a repository</div>
          <p className="text-xs text-muted">
            {format === 'basalt'
              ? 'Pick a repository from the results to see its Basalt packs, check them against this PC, and download into your models folder.'
              : 'Pick a model from the results to inspect its quantizations, check whether they fit your GPUs, and download into your models folder.'}
          </p>
        </div>
      </div>
    )
  }

  if (filesLoading) {
    return (
      <div className="flex min-w-0 flex-1 items-center justify-center p-8 text-sm text-muted">
        Loading files for <span className="ml-1 font-mono text-text">{selected}</span>…
      </div>
    )
  }

  if (filesError) {
    return (
      <div className="flex min-w-0 flex-1 items-center justify-center p-8">
        <div className="max-w-md space-y-3 rounded-xl border border-danger/30 bg-danger/10 p-4 text-sm">
          <div className="font-medium text-danger">Could not open {selected}</div>
          <p className="text-xs text-danger/90">{filesError}</p>
          <Button size="sm" variant="secondary" onClick={() => void selectRepo(selected)}>
            <RefreshCw size={14} /> Try again
          </Button>
        </div>
      </div>
    )
  }

  if (!files) return null

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      <RepoHeader files={files} format={format} count={choices.length} />
      <div ref={listRef} className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {choices.length === 0 ? (
          <div className="mx-auto max-w-md py-12 text-center text-sm text-muted">{format === 'basalt' ? noPacks(files) : 'No GGUF model files found in this repository.'}</div>
        ) : (
          <div className="space-y-2.5">
            {choices.map((choice) => {
              const isSelected = choice.id === selectedChoiceId
              const entry = verdicts[verdictKey(files.repo, files.revision, choice.id)]
              const checkedExtras = extrasByChoice[choice.id] ?? choice.suggestedExtras
              return (
                <ChoiceRow
                  key={choice.id}
                  choice={choice}
                  extras={isBasalt(choice) ? NO_EXTRAS : files.extras}
                  checkedExtras={checkedExtras}
                  isSelected={isSelected}
                  entry={entry}
                  downloading={downloadingId === choice.id}
                  registerRow={registerRow}
                  onSelect={() => setSelectedChoiceId(choice.id)}
                  onCheckVerdict={() => void loadVerdict(choice.id)}
                  onRetryVerdict={() => void loadVerdict(choice.id, true)}
                  onToggleExtra={(path) => toggleExtra(choice.id, path)}
                  onDownload={() => void handleDownload(choice)}
                />
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}

/** Projectors and draft files are for llama.cpp; a pack holds its own. */
const NO_EXTRAS: DiscoverExtra[] = []

/** For a repository in the Basalt list that has no pack: the list goes by a tag its author chose. */
const noPacks = (files: DiscoverRepoFiles): string =>
  `No .basalt files found in this repository, so there is nothing here that Basalt can run. Its author only tagged it "basalt".${
    choicesOf(files, 'gguf').length ? ' It has GGUF files: choose GGUF above to see them.' : ''
  }`

const countOf = (n: number, format: DiscoverFormat): string => {
  const what = format === 'basalt' ? 'pack' : 'quantization'
  return `${n} ${n === 1 ? what : `${what}s`}`
}

function RepoHeader({ files, format, count }: { files: DiscoverRepoFiles; format: DiscoverFormat; count: number }) {
  const [author, ...rest] = files.repo.split('/')
  const name = rest.join('/') || files.repo
  return (
    <div className="flex items-start justify-between gap-3 border-b border-border px-5 py-3.5">
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="truncate font-[family-name:var(--font-display)] text-[15px] font-semibold" title={files.repo}>
            {name}
          </h2>
          {files.gated && (
            <Badge tone="warn">
              <Lock size={12} /> Gated
            </Badge>
          )}
          {files.private && <Badge tone="neutral">Private</Badge>}
        </div>
        <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-muted">
          <span>{author}</span>
          <span className="text-faint">·</span>
          <span className="tabular-nums">
            {countOf(count, format)}
          </span>
          {format === 'gguf' && files.extras.length > 0 && (
            <>
              <span className="text-faint">·</span>
              <span className="tabular-nums">
                {files.extras.length} {files.extras.length === 1 ? 'extra' : 'extras'}
              </span>
            </>
          )}
          <span className="text-faint">·</span>
          <span className="font-mono text-[11px] text-faint" title={`Commit ${files.revision}`}>
            {files.revision.slice(0, 8)}
          </span>
        </div>
      </div>
    </div>
  )
}

function ChoiceRow({
  choice,
  extras,
  checkedExtras,
  isSelected,
  entry,
  downloading,
  registerRow,
  onSelect,
  onCheckVerdict,
  onRetryVerdict,
  onToggleExtra,
  onDownload
}: {
  choice: DiscoverChoice
  extras: DiscoverExtra[]
  checkedExtras: string[]
  isSelected: boolean
  entry: ReturnType<typeof useDiscover.getState>['verdicts'][string] | undefined
  downloading: boolean
  registerRow: (choiceId: string, node: HTMLDivElement | null) => void
  onSelect: () => void
  onCheckVerdict: () => void
  onRetryVerdict: () => void
  onToggleExtra: (path: string) => void
  onDownload: () => void
}) {
  const totalSelectedBytes = useMemo(() => {
    const extraBytes = extras.filter((e) => checkedExtras.includes(e.path)).reduce((sum, e) => sum + e.sizeBytes, 0)
    return choice.sizeBytes + extraBytes
  }, [choice.sizeBytes, extras, checkedExtras])

  return (
    <div
      ref={(node) => registerRow(choice.id, node)}
      data-choice-id={choice.id}
      onClick={onSelect}
      className={cn(
        'rounded-lg border px-4 py-3 transition-colors',
        isSelected ? 'border-accent/50 bg-panel' : 'border-border bg-panel/50 hover:border-border-strong hover:bg-hover/40'
      )}
    >
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0 flex-1 space-y-1">
          {/* The click goes on to the row, which selects this file. */}
          <button type="button" aria-expanded={isSelected} className="flex max-w-full flex-wrap items-center gap-2 rounded text-left">
            <span className="font-medium text-text">{choice.label}</span>
            <span className="text-xs text-muted tabular-nums">{formatBytes(choice.sizeBytes)}</span>
            {choice.files.length > 1 && (
              <Badge tone="neutral">
                <Layers size={12} /> <span className="tabular-nums">{choice.files.length} {isBasalt(choice) ? 'files' : 'shards'}</span>
              </Badge>
            )}
            {choice.onDisk && (
              <Badge tone="ok">
                <HardDrive size={12} /> On disk
              </Badge>
            )}
            {!choice.complete && (
              <Badge tone="danger">
                <AlertTriangle size={12} /> Incomplete
              </Badge>
            )}
          </button>

          {choice.folder && <div className="truncate font-mono text-[11px] text-faint">{choice.folder}</div>}

          {!choice.complete && choice.missing.length > 0 && (
            <div className="text-xs text-danger">
              Missing {choice.missing.length === 1 ? 'file' : 'files'}: <span className="font-mono">{choice.missing.join(', ')}</span>
            </div>
          )}
        </div>

        <div className="shrink-0">
          <VerdictBadge entry={entry} onCheck={onCheckVerdict} onRetry={onRetryVerdict} />
        </div>
      </div>

      {isSelected && (
        <div className="mt-3 space-y-3 border-t border-border pt-3" onClick={(e) => e.stopPropagation()}>
          {extras.length > 0 && (
            <div className="space-y-1.5">
              <div className="text-[11px] font-medium text-muted">Additional files</div>
              <div className="space-y-1">
                {extras.map((extra) => {
                  const checked = checkedExtras.includes(extra.path)
                  const suggested = choice.suggestedExtras.includes(extra.path)
                  const kindLabel = extra.kind === 'mmproj' ? 'Vision projector' : extra.draftKind ? `Draft (${extra.draftKind})` : 'Draft'
                  return (
                    <label
                      key={extra.path}
                      className="flex cursor-pointer items-center justify-between gap-3 rounded-md px-2 py-1 text-xs hover:bg-hover/60"
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => onToggleExtra(extra.path)}
                          className="size-3.5 accent-accent"
                        />
                        <span className="truncate text-text" title={extra.path}>
                          {extra.name}
                        </span>
                        <Badge tone="neutral" className="h-5 px-2 text-[10.5px]">
                          {kindLabel}
                        </Badge>
                        {suggested && <span className="text-[11px] text-faint">Suggested</span>}
                      </span>
                      <span className="shrink-0 text-muted tabular-nums">{formatBytes(extra.sizeBytes)}</span>
                    </label>
                  )
                })}
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs text-muted">
              {choice.onDisk ? (
                <span className="inline-flex items-center gap-1 text-ok">
                  <Check size={12} /> Already in your models folder. Existing files will not be overwritten.
                </span>
              ) : (
                <span>
                  Saves to your models folder. Total <span className="font-medium text-text tabular-nums">{formatBytes(totalSelectedBytes)}</span>. Existing files are never overwritten.
                </span>
              )}
            </div>
            <Button
              variant="primary"
              size="sm"
              disabled={!choice.complete || downloading}
              onClick={onDownload}
            >
              <Download size={14} /> {downloading ? 'Queuing…' : 'Download'}
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}
