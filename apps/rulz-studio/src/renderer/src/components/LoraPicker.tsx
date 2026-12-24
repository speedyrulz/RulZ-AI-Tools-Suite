// The search panel behind "Add LoRA", shared by the pages that stack LoRAs.
import type { LoraEntry } from '@shared/loraFiles'
import { Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import { familyLabel, filterLoras } from '../lib/create'
import { splitFile } from '../lib/format'
import { LORA_LIST_CAP, NO_DATES_NOTE, hasDates, moreText, orderLoras } from '../lib/loras'
import { useCatalog } from '../stores/catalog'
import { Input, Segmented } from './ui'

export function LoraPicker({
  loras,
  taken,
  onPick,
  onClose,
  showFamily = true,
  emptyText = 'No LoRA matches.'
}: {
  /** What the page offers, already narrowed to the families it can use. */
  loras: LoraEntry[]
  /** Files that are in the stack already, so not offered again. */
  taken: string[]
  onPick: (lora: LoraEntry) => void
  /** Called after a pick and on Escape. */
  onClose: () => void
  /** False where the whole list is of one family: the row then shows only the file. */
  showFamily?: boolean
  emptyText?: string
}) {
  const [search, setSearch] = useState('')
  const order = useCatalog((s) => s.loraOrder)
  const setOrder = useCatalog((s) => s.setLoraOrder)
  const list = useMemo(() => orderLoras(filterLoras(loras, search, taken), order), [loras, search, taken, order])
  const more = moreText(list.length)
  return (
    <div
      className="space-y-2 rounded-lg border border-border bg-sunken p-2"
      onKeyDown={(e) => {
        if (e.key === 'Escape') onClose()
      }}
    >
      <div className="relative">
        <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-faint" />
        <Input aria-label="Search LoRAs" placeholder="Search LoRAs" className="pl-9" value={search} autoFocus onChange={(e) => setSearch(e.target.value)} />
      </div>
      <Segmented
        label="Order"
        value={order}
        options={[
          { value: 'newest', label: 'Newest' },
          { value: 'name', label: 'Name' }
        ]}
        onChange={setOrder}
      />
      {loras.length > 0 && !hasDates(loras) && <p className="px-2 text-xs text-faint">{NO_DATES_NOTE}</p>}
      <ul className="max-h-56 space-y-0.5 overflow-y-auto">
        {list.slice(0, LORA_LIST_CAP).map((l) => {
          const { dir, name } = splitFile(l.file)
          return (
            <li key={l.file}>
              <button
                type="button"
                className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[13px] hover:bg-hover"
                onClick={() => {
                  onPick(l)
                  onClose()
                }}
              >
                {showFamily ? (
                  <>
                    <span className="min-w-0 truncate">
                      <span className="text-faint">{dir}</span>
                      {name}
                    </span>
                    <span className="shrink-0 text-xs text-faint">{l.family ? familyLabel(l.family) : 'family unknown'}</span>
                  </>
                ) : (
                  <span className="min-w-0 truncate">{l.file}</span>
                )}
              </button>
            </li>
          )
        })}
        {list.length === 0 && <li className="px-2 py-2 text-xs text-faint">{emptyText}</li>}
        {more && <li className="px-2 py-2 text-xs text-faint">{more}</li>}
      </ul>
    </div>
  )
}
