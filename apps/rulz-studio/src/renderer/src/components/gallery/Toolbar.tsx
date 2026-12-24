import { FlaskConical, Layers, Search, X } from 'lucide-react'
import { useMemo } from 'react'
import { pictures, scopeOptions, type Sort } from '../../lib/gallery'
import { hasActiveFilters } from '../../lib/gallery'
import { useCatalog } from '../../stores/catalog'
import { useGallery } from '../../stores/gallery'
import { useTests } from '../../stores/tests'
import { Badge, Button, Checkbox, Input, Select } from '../ui'

const SORTS: { value: Sort; label: string }[] = [
  { value: 'newest', label: 'Newest first' },
  { value: 'oldest', label: 'Oldest first' },
  { value: 'rating', label: 'Best rated' }
]

/** The filter changes for one kind box: only one kind filter applies, so ticking one unticks the other. */
export function kindPatch(which: 'gridsOnly' | 'videosOnly', on: boolean): { gridsOnly?: boolean; videosOnly?: boolean } {
  return which === 'gridsOnly' ? { gridsOnly: on, ...(on ? { videosOnly: false } : {}) } : { videosOnly: on, ...(on ? { gridsOnly: false } : {}) }
}

/** The result count with the right noun for what is filtered. */
export function countLabel(total: number, f: { gridsOnly: boolean; videosOnly: boolean }): string {
  if (f.gridsOnly) return `${total} ${total === 1 ? 'grid' : 'grids'}`
  if (f.videosOnly) return `${total} ${total === 1 ? 'video' : 'videos'}`
  return pictures(total)
}

export function Toolbar() {
  const filters = useGallery((s) => s.filters)
  const tags = useGallery((s) => s.tags)
  const total = useGallery((s) => s.total)
  const setFilters = useGallery((s) => s.setFilters)
  const clearFilters = useGallery((s) => s.clearFilters)
  const recipes = useCatalog((s) => s.recipes)
  const scopes = useMemo(() => scopeOptions(recipes), [recipes])
  const testName = useTests((s) => s.tests.find((t) => t.run.id === filters.testId)?.run.spec.name)
  return (
    <div className="space-y-3 border-b border-border bg-panel px-6 py-4">
      <div className="flex flex-wrap items-center gap-3">
        <div className="relative min-w-56 flex-1">
          <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-faint" />
          <Input
            aria-label="Search in the prompt"
            placeholder="Search in the prompt"
            className="pl-9"
            value={filters.text}
            onChange={(e) => setFilters({ text: e.target.value })}
          />
        </div>
        <Select aria-label="Family or recipe" className="w-52" value={filters.scope} onChange={(e) => setFilters({ scope: e.target.value })}>
          {scopes.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </Select>
        <Select aria-label="Sort" className="w-40" value={filters.sort} onChange={(e) => setFilters({ sort: e.target.value as Sort })}>
          {SORTS.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </Select>
        <Checkbox checked={filters.gridsOnly} onChange={(on) => setFilters(kindPatch('gridsOnly', on))}>
          Grids only
        </Checkbox>
        <Checkbox checked={filters.videosOnly} onChange={(on) => setFilters(kindPatch('videosOnly', on))}>
          Videos only
        </Checkbox>
        <span className="text-xs text-faint tabular-nums">{countLabel(total, filters)}</span>
      </div>
      {filters.testId && (
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="accent">
            <FlaskConical size={12} />
            {testName ? `Test: ${testName}` : 'One test'}
            <button type="button" aria-label="Show every picture again" onClick={() => setFilters({ testId: '' })}>
              <X size={12} />
            </button>
          </Badge>
        </div>
      )}
      {filters.batchId && (
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="accent">
            <Layers size={12} />
            Made together
            <button type="button" aria-label="Show every picture again" onClick={() => setFilters({ batchId: '' })}>
              <X size={12} />
            </button>
          </Badge>
        </div>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <Input aria-label="LoRA file name contains" placeholder="LoRA" className="w-44" value={filters.lora} onChange={(e) => setFilters({ lora: e.target.value })} />
        <Input aria-label="Model file name contains" placeholder="Model file" className="w-44" value={filters.model} onChange={(e) => setFilters({ model: e.target.value })} />
        <Select aria-label="Tag" className="w-36" value={filters.tag} onChange={(e) => setFilters({ tag: e.target.value })}>
          <option value="">Any tag</option>
          {tags.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </Select>
        <Select aria-label="Minimum rating" className="w-36" value={String(filters.minRating)} onChange={(e) => setFilters({ minRating: Number(e.target.value) })}>
          <option value="0">Any rating</option>
          {[1, 2, 3, 4, 5].map((n) => (
            <option key={n} value={n}>
              {n} star{n === 1 ? '' : 's'} or more
            </option>
          ))}
        </Select>
        <label className="flex items-center gap-2 text-xs text-muted">
          From
          <Input type="date" aria-label="From date" className="w-40" value={filters.from} onChange={(e) => setFilters({ from: e.target.value })} />
        </label>
        <label className="flex items-center gap-2 text-xs text-muted">
          To
          <Input type="date" aria-label="To date" className="w-40" value={filters.to} onChange={(e) => setFilters({ to: e.target.value })} />
        </label>
        {hasActiveFilters(filters) && (
          <Button size="sm" variant="ghost" onClick={clearFilters}>
            <X size={14} />
            Clear filters
          </Button>
        )}
      </div>
    </div>
  )
}
