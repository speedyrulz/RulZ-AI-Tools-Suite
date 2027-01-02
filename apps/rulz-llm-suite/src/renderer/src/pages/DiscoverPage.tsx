import { Clock, Download, Heart, Loader2, Lock, RefreshCw, Search } from 'lucide-react'
import { useEffect } from 'react'
import type { DiscoverFormat, DiscoverRepo, DiscoverSort } from '@shared/discover'
import { Segmented } from '../components/adventure/parts'
import { DownloadsPanel } from '../components/discover/DownloadsPanel'
import { RepoDetail } from '../components/discover/RepoDetail'
import { Badge, Button, Input, Select } from '../components/ui'
import { cn, formatCompact, relativeTime } from '../lib/format'
import { useDiscover } from '../stores/discover'

const SORT_OPTIONS: { value: DiscoverSort; label: string }[] = [
  { value: 'downloads', label: 'Most downloaded' },
  { value: 'lastModified', label: 'Recently updated' },
  { value: 'likes', label: 'Most liked' }
]

const FORMAT_OPTIONS: { value: DiscoverFormat; label: string }[] = [
  { value: 'gguf', label: 'GGUF' },
  { value: 'basalt', label: 'Basalt' }
]

const TEXTS: Record<DiscoverFormat, { note?: string; search: string; intro: string; none: string }> = {
  gguf: {
    search: 'Search Hugging Face GGUF models',
    intro: 'Search Hugging Face for GGUF models, or browse the most popular repositories.',
    none: 'No GGUF models found.'
  },
  basalt: {
    note: 'Packs run on the Basalt engine, which is set up in Settings and needs an RTX 50-series card.',
    search: 'Search Hugging Face Basalt packs',
    intro: 'Search Hugging Face for Basalt packs, or browse the most popular repositories.',
    none: 'No Basalt packs found.'
  }
}

export function DiscoverPage() {
  const query = useDiscover((s) => s.query)
  const format = useDiscover((s) => s.format)
  const sort = useDiscover((s) => s.sort)
  const repos = useDiscover((s) => s.repos)
  const nextCursor = useDiscover((s) => s.nextCursor)
  const searching = useDiscover((s) => s.searching)
  const searchError = useDiscover((s) => s.searchError)
  const searched = useDiscover((s) => s.searched)
  const selected = useDiscover((s) => s.selected)

  const init = useDiscover((s) => s.init)
  const setQuery = useDiscover((s) => s.setQuery)
  const setSort = useDiscover((s) => s.setSort)
  const setFormat = useDiscover((s) => s.setFormat)
  const search = useDiscover((s) => s.search)
  const selectRepo = useDiscover((s) => s.selectRepo)

  useEffect(() => {
    void init()
  }, [init])

  const handleSortChange = (next: DiscoverSort): void => {
    setSort(next)
    if (searched) void search(false)
  }

  const texts = TEXTS[format]

  return (
    <div className="flex h-full flex-col">
      <header className="shrink-0 border-b border-border px-6 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <h1 className="font-[family-name:var(--font-display)] text-base font-semibold">Discover</h1>
            <p className="mt-0.5 text-xs text-muted">Gated repositories use the Hugging Face token set on the vast.ai page.</p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Segmented label="Model format" value={format} options={FORMAT_OPTIONS} onChange={setFormat} />

            <div className="relative w-72">
              <Search size={14} className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-faint" />
              <Input
                className="h-8 pl-8"
                placeholder={texts.search}
                aria-label={texts.search}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void search(false)
                }}
              />
            </div>

            <Select
              aria-label="Sort results"
              className="h-8 w-44"
              value={sort}
              onChange={(e) => handleSortChange(e.target.value as DiscoverSort)}
            >
              {SORT_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </Select>

            <Button size="sm" variant="secondary" disabled={searching} onClick={() => void search(false)}>
              {searching ? <Loader2 size={14} className="animate-spin" /> : <Search size={14} />}
              Search
            </Button>
          </div>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <aside className="flex w-[360px] shrink-0 flex-col border-r border-border lg:w-[410px]">
          {texts.note && <p className="shrink-0 border-b border-border px-4 py-2 text-xs text-muted">{texts.note}</p>}
          <div className="min-h-0 flex-1 overflow-y-auto">
            {searchError && (
              <div className="m-4 space-y-2.5 rounded-lg border border-danger/30 bg-danger/10 p-3 text-xs text-danger-text">
                <div>{searchError}</div>
                <Button size="sm" variant="secondary" onClick={() => void search(false)}>
                  <RefreshCw size={14} /> Try again
                </Button>
              </div>
            )}

            {!searched && !searching && !searchError && (
              <div className="flex h-full flex-col items-center justify-center gap-3 px-6 py-12 text-center">
                <p className="text-sm text-muted">{texts.intro}</p>
                <Button size="sm" variant="secondary" onClick={() => void search(false)}>
                  Browse popular models
                </Button>
              </div>
            )}

            {searching && repos.length === 0 && (
              <div className="flex items-center justify-center gap-2 py-16 text-sm text-muted">
                <Loader2 size={16} className="animate-spin" /> Searching Hugging Face…
              </div>
            )}

            {searched && !searching && !searchError && repos.length === 0 && (
              <div className="px-6 py-16 text-center text-sm text-muted">{texts.none}</div>
            )}

            {repos.length > 0 && (
              <div className="divide-y divide-border">
                {repos.map((repo) => (
                  <RepoRow
                    key={repo.id}
                    repo={repo}
                    active={selected === repo.id}
                    onSelect={() => void selectRepo(repo.id)}
                  />
                ))}
              </div>
            )}

            {nextCursor && (
              <div className="border-t border-border p-3 text-center">
                <Button size="sm" variant="secondary" disabled={searching} onClick={() => void search(true)}>
                  {searching ? <Loader2 size={14} className="animate-spin" /> : null}
                  Load more
                </Button>
              </div>
            )}
          </div>
        </aside>

        <RepoDetail />
      </div>

      <DownloadsPanel />
    </div>
  )
}

function RepoRow({ repo, active, onSelect }: { repo: DiscoverRepo; active: boolean; onSelect: () => void }) {
  const updatedMs = repo.lastModified ? Date.parse(repo.lastModified) : Number.NaN

  return (
    <button
      type="button"
      onClick={onSelect}
      className={cn(
        'block w-full px-4 py-3 text-left transition-colors',
        active ? 'bg-accent-soft/50' : 'hover:bg-hover/50'
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate text-[13px] font-medium text-text" title={repo.id}>
            {repo.name}
          </div>
          <div className="truncate text-xs text-muted">{repo.author}</div>
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {repo.gated && (
            <Badge tone="warn">
              <Lock size={12} /> Gated
            </Badge>
          )}
          {repo.private && <Badge tone="neutral">Private</Badge>}
        </div>
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-faint tabular-nums">
        {repo.downloads !== null && (
          <span className="inline-flex items-center gap-1" title="Downloads">
            <Download size={12} /> {formatCompact(repo.downloads)}
          </span>
        )}
        {repo.likes !== null && (
          <span className="inline-flex items-center gap-1" title="Likes">
            <Heart size={12} /> {formatCompact(repo.likes)}
          </span>
        )}
        {Number.isFinite(updatedMs) && (
          <span className="inline-flex items-center gap-1" title={repo.lastModified ?? undefined}>
            <Clock size={12} /> {relativeTime(updatedMs)}
          </span>
        )}
      </div>
    </button>
  )
}
