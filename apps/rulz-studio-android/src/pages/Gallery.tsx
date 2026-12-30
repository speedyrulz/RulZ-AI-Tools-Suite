import { Images, RefreshCw, SlidersHorizontal } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Chip, EmptyState, Segmented } from '../components/controls'
import { GalleryGrid } from '../components/Pictures'
import { TabPage } from '../components/TabPage'
import { Field, IconButton, Input, Select } from '../components/ui'
import { hasActiveFilters, SEARCH_MAX_LENGTH, type KindFilter, type Sort } from '../lib/gallery'
import { useGallery } from '../stores/gallery'
import { useUi } from '../stores/ui'

const KINDS: { value: KindFilter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'image', label: 'Pictures' },
  { value: 'video', label: 'Videos' }
]
const SORTS: { value: Sort; label: string }[] = [
  { value: 'newest', label: 'Newest first' },
  { value: 'oldest', label: 'Oldest first' },
  { value: 'rating', label: 'Best rated first' }
]

function Filters() {
  const filters = useGallery((s) => s.filters)
  const setFilters = useGallery((s) => s.setFilters)
  const [text, setText] = useState(filters.text)
  return (
    <div className="space-y-4 border-b border-border bg-panel p-4">
      <Field label="Search the prompts">
        <Input
          aria-label="Search the prompts"
          placeholder="Words in the prompt"
          maxLength={SEARCH_MAX_LENGTH}
          value={text}
          onChange={(e) => {
            setText(e.target.value)
            setFilters({ text: e.target.value })
          }}
        />
      </Field>
      <Segmented label="Show" value={filters.kind} options={KINDS} onChange={(kind) => setFilters({ kind })} />
      <Field label="Rating">
        <div role="radiogroup" aria-label="Minimum rating" className="flex flex-wrap gap-1.5">
          <Chip active={filters.minRating === 0} onClick={() => setFilters({ minRating: 0 })}>
            Any
          </Chip>
          {[1, 2, 3, 4, 5].map((n) => (
            <Chip key={n} active={filters.minRating === n} onClick={() => setFilters({ minRating: n })}>
              {n}+ stars
            </Chip>
          ))}
        </div>
      </Field>
      <Field label="Order">
        <Select aria-label="Order" value={filters.sort} onChange={(e) => setFilters({ sort: e.target.value as Sort })}>
          {SORTS.map((s) => (
            <option key={s.value} value={s.value}>
              {s.label}
            </option>
          ))}
        </Select>
      </Field>
    </div>
  )
}

export function Gallery() {
  const [showFilters, setShowFilters] = useState(false)
  const filters = useGallery((s) => s.filters)
  const total = useGallery((s) => s.total)
  const empty = useGallery((s) => s.items.length === 0)
  const loading = useGallery((s) => s.loading)
  const error = useGallery((s) => s.error)
  const reload = useGallery((s) => s.reload)
  const openDetail = useUi((s) => s.openDetail)

  // The first page when the tab opens (the list is kept after that, and new pictures are added as they are made).
  useEffect(() => {
    if (useGallery.getState().items.length === 0 && !useGallery.getState().loading) void reload()
  }, [reload])

  const active = hasActiveFilters(filters)
  return (
    <TabPage
      title="Gallery"
      actions={
        <>
          <IconButton label="Refresh" onClick={() => void reload()}>
            <RefreshCw size={19} className={loading ? 'animate-spin' : undefined} />
          </IconButton>
          <IconButton label="Filters" aria-expanded={showFilters} active={showFilters || active} onClick={() => setShowFilters((v) => !v)}>
            <SlidersHorizontal size={19} className={active ? 'text-accent-text' : undefined} />
          </IconButton>
        </>
      }
    >
      {showFilters && <Filters />}
      {empty && !loading && !error ? (
        <EmptyState icon={<Images size={28} />} title={active ? 'Nothing matches' : 'No pictures yet'}>
          {active ? 'Change or clear the filters.' : 'Pictures and clips made in RulZ Render show here.'}
        </EmptyState>
      ) : (
        <>
          {total > 0 && <p className="px-3 pt-2 text-[12px] text-faint">{total} {total === 1 ? 'item' : 'items'}</p>}
          <GalleryGrid store={useGallery} onOpen={(item) => openDetail(item.id)} />
        </>
      )}
    </TabPage>
  )
}
