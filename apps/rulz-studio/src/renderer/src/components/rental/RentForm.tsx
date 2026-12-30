import {
  RENTAL_GPUS,
  RENTAL_MAX_DOLLARS,
  RENTAL_MAX_HOURS,
  type RentalChoice,
  type RentalChoiceInfo,
  type RentalEstimate,
  type RentalLimits,
  type RentalOffer,
  type RentalOfferFilter,
  type RentalOfferSearch
} from '@shared/rental'
import { AlertTriangle, ChevronDown, EyeOff, Search, Star } from 'lucide-react'
import { useState } from 'react'
import { cn } from '../../lib/format'
import {
  ALWAYS_REQUIRED,
  LIMITS_HINT,
  choiceBlock,
  choiceKey,
  dollars,
  feeText,
  gbText,
  minutesText,
  orderOffers,
  percentText,
  perHour,
  pickProblem,
  pickTotals
} from '../../lib/rental'
import { useRental, type SearchState } from '../../stores/rental'
import { Button, Card, Checkbox, Chip, EmptyState, Field, IconButton, NumberInput, Select, Spinner } from '../ui'

const SORT_LABELS: Record<RentalOfferFilter['sort'], string> = {
  price: 'Lowest cost of the first hour',
  value: 'Best speed for the price',
  reliability: 'Most reliable',
  down: 'Fastest download'
}

// ---------------------------------------------------------------------------------------------
// 1. Models
// ---------------------------------------------------------------------------------------------
export function ModelsView({ infos, picked, hfTokenSet, loaded, error, onToggle }: {
  infos: RentalChoiceInfo[]
  picked: RentalChoice[]
  hfTokenSet: boolean
  loaded: boolean
  error: string | null
  onToggle: (c: RentalChoice) => void
}) {
  const totals = pickTotals(infos, picked)
  const on = new Set(picked.map(choiceKey))
  return (
    <Card title="1. Models" description="The rental downloads only what you tick. A file that two models share counts once.">
      {!loaded ? (
        <p className="flex items-center gap-2 text-[13px] text-muted">
          <Spinner size={14} /> Reading the list of models
        </p>
      ) : error ? (
        <p className="text-[13px] text-danger-text">{error}</p>
      ) : infos.length === 0 ? (
        <p className="text-[13px] text-muted">No model can be rented yet.</p>
      ) : (
        <ul className="space-y-2">
          {infos.map((info) => {
            const block = choiceBlock(info, hfTokenSet)
            const key = choiceKey(info)
            // A ticked model can become blocked (the token was removed): it stays ticked, and can be unticked.
            return (
              <li key={key} className="flex flex-wrap items-start justify-between gap-2 rounded-lg border border-border bg-panel-2 px-3 py-2">
                <div className="min-w-0">
                  <Checkbox checked={on.has(key)} disabled={block !== null && !on.has(key)} onChange={() => onToggle({ recipeId: info.recipeId, variantId: info.variantId })}>
                    <span className="font-medium">{info.label}</span>
                  </Checkbox>
                  {block && (
                    <p className="mt-1 flex items-start gap-1.5 pl-[26px] text-xs text-warn-text">
                      <AlertTriangle size={12} className="mt-0.5 shrink-0" aria-hidden />
                      {block}
                    </p>
                  )}
                </div>
                <span className="text-[13px] text-muted tabular-nums">{gbText(info.bytes)}</span>
              </li>
            )
          })}
        </ul>
      )}
      <p className="mt-3 text-[13px] font-medium tabular-nums" aria-live="polite">
        {picked.length === 0 ? 'Nothing chosen yet.' : `${gbText(totals.bytes)} to download`}
        {picked.length > 0 && totals.files > 0 && <span className="font-normal text-faint"> in {totals.files} {totals.files === 1 ? 'file' : 'files'}</span>}
      </p>
    </Card>
  )
}

// ---------------------------------------------------------------------------------------------
// 2. Filters and 3. limits
// ---------------------------------------------------------------------------------------------
export function FiltersView({ filter, onChange }: { filter: RentalOfferFilter; onChange: (patch: Partial<RentalOfferFilter>) => void }) {
  const all = filter.gpus.length === 0
  const toggle = (g: (typeof RENTAL_GPUS)[number]): void =>
    onChange({ gpus: filter.gpus.includes(g) ? filter.gpus.filter((x) => x !== g) : [...filter.gpus, g] })
  return (
    <Card title="2. Which cards" description={ALWAYS_REQUIRED}>
      <div className="space-y-4">
        <Field label="Cards" hint={all ? 'None ticked means every card below.' : undefined}>
          <div className="flex flex-wrap gap-2">
            {RENTAL_GPUS.map((g) => (
              <Chip key={g} active={filter.gpus.includes(g)} onClick={() => toggle(g)}>
                {g}
              </Chip>
            ))}
          </div>
        </Field>
        <div className="grid gap-4 sm:grid-cols-3">
          <Field label="Highest price per hour ($)" hint="With the disk it needs.">
            <NumberInput
              ariaLabel="Highest price per hour"
              value={filter.maxDollarsPerHour ?? 1}
              min={0.05}
              max={50}
              step={0.05}
              onCommit={(v) => onChange({ maxDollarsPerHour: v })}
            />
          </Field>
          <Field label="Lowest reliability (%)">
            <NumberInput
              ariaLabel="Lowest reliability in percent"
              value={Math.round(filter.minReliability * 100)}
              min={0}
              max={100}
              step={1}
              onCommit={(v) => onChange({ minReliability: v / 100 })}
            />
          </Field>
          <Field label="Slowest download (Mbps)">
            <NumberInput ariaLabel="Slowest download in megabits per second" value={filter.minInetDownMbps} min={0} max={10_000} step={50} onCommit={(v) => onChange({ minInetDownMbps: v })} />
          </Field>
        </div>
        <Field label="Sort by" hint="vast.ai sends at most 64 offers, so the sort also decides which ones you see.">
          <Select aria-label="Sort offers" className="max-w-xs" value={filter.sort} onChange={(e) => onChange({ sort: e.target.value as RentalOfferFilter['sort'] })}>
            {(Object.keys(SORT_LABELS) as RentalOfferFilter['sort'][]).map((k) => (
              <option key={k} value={k}>
                {SORT_LABELS[k]}
              </option>
            ))}
          </Select>
        </Field>
      </div>
    </Card>
  )
}

export function LimitsFields({ limits, onChange, autoFocus }: { limits: RentalLimits; onChange: (patch: Partial<RentalLimits>) => void; autoFocus?: boolean }) {
  return (
    <div className="space-y-3">
      <div className="grid gap-4 sm:grid-cols-2">
        <Field label="Hours">
          <NumberInput autoFocus={autoFocus} ariaLabel="Limit in hours" value={limits.hours} min={0.25} max={RENTAL_MAX_HOURS} step={0.25} onCommit={(v) => onChange({ hours: v })} />
        </Field>
        <Field label="Dollars">
          <NumberInput ariaLabel="Limit in dollars" value={limits.dollars} min={0.1} max={RENTAL_MAX_DOLLARS} step={0.5} onCommit={(v) => onChange({ dollars: v })} />
        </Field>
      </div>
      <p className="text-xs text-faint">{LIMITS_HINT}</p>
    </div>
  )
}

// ---------------------------------------------------------------------------------------------
// 4. Offers
// ---------------------------------------------------------------------------------------------
function OfferRow({ offer, estimate, selected, hidden, busy, onSelect, onStar, onIgnore, onUnignore }: {
  offer: RentalOffer
  estimate: RentalEstimate | undefined
  selected: boolean
  hidden: boolean
  busy: boolean
  onSelect: () => void
  onStar: () => void
  onIgnore: () => void
  onUnignore: () => void
}) {
  const known = offer.machineId > 0
  const name = `${offer.gpuName}, machine ${offer.machineId}`
  return (
    <tr className={cn('border-t border-border align-middle', selected && 'bg-accent-soft')}>
      <td className="py-2 pr-2 pl-3">
        {!hidden && (
          <input
            type="radio"
            name="rental-offer"
            aria-label={`Choose ${name}`}
            checked={selected}
            onChange={onSelect}
            className="size-4 accent-accent"
          />
        )}
      </td>
      <td className="py-2 pr-3">
        <div className="flex items-center gap-1.5 font-medium">
          {offer.favorite && <Star size={13} className="fill-current text-warn-text" aria-label="Favorite" />}
          {offer.gpuName}
        </div>
        <div className="text-xs text-faint tabular-nums">{[known ? `machine ${offer.machineId}` : 'machine not reported', offer.geolocation].filter(Boolean).join(', ')}</div>
      </td>
      <td className="py-2 pr-3 tabular-nums">{perHour(offer.dollarsPerHour)}</td>
      <td className="py-2 pr-3 tabular-nums">{percentText(offer.reliability)}</td>
      <td className="py-2 pr-3 tabular-nums">{Math.round(offer.inetDownMbps)} Mbps</td>
      <td className="py-2 pr-3 tabular-nums">{Math.round(offer.ramMB / 1000)} GB</td>
      <td className="py-2 pr-3 tabular-nums">{feeText(offer.downloadPerGb)}</td>
      <td className="py-2 pr-3 tabular-nums">{estimate ? minutesText(estimate.setupMinutes) : '-'}</td>
      <td className="py-2 pr-3 tabular-nums">{estimate ? dollars(estimate.firstHourDollars) : '-'}</td>
      <td className="py-2 pr-3">
        <div className="flex justify-end gap-1">
          {hidden ? (
            <Button size="sm" disabled={busy} onClick={onUnignore} aria-label={`Remove ${name} from the ignored list`}>
              Remove from the ignored list
            </Button>
          ) : (
            <>
              <IconButton label={offer.favorite ? `Remove the star from ${name}` : `Star ${name}`} disabled={busy || !known} onClick={onStar}>
                <Star size={15} className={offer.favorite ? 'fill-current' : undefined} />
              </IconButton>
              <IconButton label={`Ignore ${name}: it is not offered again`} disabled={busy || !known} onClick={onIgnore}>
                <EyeOff size={15} />
              </IconButton>
            </>
          )}
        </div>
      </td>
    </tr>
  )
}

const HEADS = ['', 'Card', 'Per hour', 'Reliability', 'Download', 'Memory', 'Fee per GB', 'Set-up', 'First hour', '']

export function OffersView({ search, estimates, selectedId, busy, onSelect, onStar, onIgnore, onUnignore }: {
  search: SearchState
  estimates: Record<number, RentalEstimate>
  selectedId: number | null
  busy: boolean
  onSelect: (id: number) => void
  onStar: (o: RentalOffer) => void
  onIgnore: (o: RentalOffer) => void
  onUnignore: (o: RentalOffer) => void
}) {
  const [showHidden, setShowHidden] = useState(false)
  if (search.status === 'idle') return null
  if (search.status === 'searching') {
    return (
      <p className="flex items-center gap-2 text-[13px] text-muted" role="status">
        <Spinner size={14} /> Looking for offers on vast.ai
      </p>
    )
  }
  if (search.status === 'error' || !search.result) return <p className="text-[13px] text-danger-text">{search.error ?? 'The search failed.'}</p>
  const result: RentalOfferSearch = search.result
  const offers = orderOffers(result.offers)
  return (
    <div className="space-y-3">
      {result.ignoreError && (
        <p className="flex items-start gap-1.5 text-[13px] text-warn-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" aria-hidden />
          {result.ignoreError}
        </p>
      )}
      {offers.length === 0 ? (
        <EmptyState icon={<Search size={26} />} title="No offers match">
          Raise the highest price, or lower the reliability or the download speed, then search again.
        </EmptyState>
      ) : (
        <div className="overflow-x-auto rounded-lg border border-border">
          <table className="w-full min-w-[860px] text-left text-[13px]">
            <thead className="text-xs text-faint">
              <tr>
                {HEADS.map((h, i) => (
                  <th key={i} scope="col" className="py-2 pr-3 pl-0 font-medium first:pl-3">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {offers.map((o) => (
                <OfferRow
                  key={o.id}
                  offer={o}
                  estimate={estimates[o.id]}
                  selected={o.id === selectedId}
                  hidden={false}
                  busy={busy}
                  onSelect={() => onSelect(o.id)}
                  onStar={() => onStar(o)}
                  onIgnore={() => onIgnore(o)}
                  onUnignore={() => onUnignore(o)}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}
      {result.hidden.length > 0 && (
        <div className="space-y-2">
          <button
            type="button"
            aria-expanded={showHidden}
            onClick={() => setShowHidden((v) => !v)}
            className="inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-text"
          >
            <ChevronDown size={14} className={cn('transition-transform', showHidden && 'rotate-180')} aria-hidden />
            {result.hidden.length} hidden because you ignored the machine
          </button>
          {showHidden && (
            <div className="overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[860px] text-left text-[13px]">
                <tbody>
                  {result.hidden.map((o) => (
                    <OfferRow
                      key={o.id}
                      offer={o}
                      estimate={undefined}
                      selected={false}
                      hidden
                      busy={busy}
                      onSelect={() => undefined}
                      onStar={() => undefined}
                      onIgnore={() => undefined}
                      onUnignore={() => onUnignore(o)}
                    />
                  ))}
                </tbody>
              </table>
              <p className="border-t border-border px-3 py-2 text-xs text-faint">An ignored machine is never rented, in any RulZ app, until you remove it from the list.</p>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export function RentForm({ hfTokenSet, vastKeySet }: { hfTokenSet: boolean; vastKeySet: boolean }) {
  const infos = useRental((s) => s.choices)
  const loaded = useRental((s) => s.choicesLoaded)
  const choicesError = useRental((s) => s.choicesError)
  const picked = useRental((s) => s.picked)
  const filter = useRental((s) => s.filter)
  const limits = useRental((s) => s.limits)
  const search = useRental((s) => s.search)
  const estimates = useRental((s) => s.estimates)
  const selectedId = useRental((s) => s.selectedOfferId)
  const busy = useRental((s) => s.busy)
  const actionError = useRental((s) => s.actionError)
  const toggleChoice = useRental((s) => s.toggleChoice)
  const setFilter = useRental((s) => s.setFilter)
  const setLimits = useRental((s) => s.setLimits)
  const runSearch = useRental((s) => s.runSearch)
  const selectOffer = useRental((s) => s.selectOffer)
  const toggleFavorite = useRental((s) => s.toggleFavorite)
  const ignoreOffer = useRental((s) => s.ignoreOffer)
  const unignoreOffer = useRental((s) => s.unignoreOffer)
  const openRent = useRental((s) => s.openRent)
  const problem = !vastKeySet ? 'Save your vast.ai API key above first.' : pickProblem(infos, picked, hfTokenSet)
  const searching = search.status === 'searching'
  const haveOffers = search.status === 'done' && (search.result?.offers.length ?? 0) > 0
  const selected = search.result?.offers.find((o) => o.id === selectedId)
  return (
    <div className="space-y-4">
      <ModelsView infos={infos} picked={picked} hfTokenSet={hfTokenSet} loaded={loaded} error={choicesError} onToggle={toggleChoice} />
      <FiltersView filter={filter} onChange={setFilter} />
      <Card title="3. Limits" description="Set before you rent. You can change them later; they then count from that moment.">
        <LimitsFields limits={limits} onChange={setLimits} />
      </Card>
      <Card title="4. Offers">
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <Button variant={haveOffers ? 'secondary' : 'primary'} disabled={searching || problem !== null} onClick={() => void runSearch()}>
              {searching ? <Spinner size={14} /> : <Search size={14} />}
              Search offers
            </Button>
            {problem && <span className="text-xs text-faint">{problem}</span>}
          </div>
          <OffersView
            search={search}
            estimates={estimates}
            selectedId={selectedId}
            busy={busy !== null}
            onSelect={selectOffer}
            onStar={(o) => void toggleFavorite(o)}
            onIgnore={(o) => void ignoreOffer(o)}
            onUnignore={(o) => void unignoreOffer(o)}
          />
          {haveOffers && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-panel-2 p-3">
              <div className="text-[13px] tabular-nums">
                {selected ? (
                  <>
                    <span className="font-medium">{selected.gpuName}</span>, machine {selected.machineId}, {perHour(selected.dollarsPerHour)} per hour
                  </>
                ) : (
                  <span className="text-muted">Choose an offer to rent it.</span>
                )}
              </div>
              <div className="flex items-center gap-3">
                {actionError?.action === 'rent' && (
                  <span role="alert" className="max-w-md text-xs text-danger-text">
                    {actionError.text}
                  </span>
                )}
                <Button variant="primary" disabled={!selected || busy !== null} onClick={() => selected && openRent(selected.id)}>
                  {busy === 'rent' && <Spinner size={14} />}
                  Rent...
                </Button>
              </div>
            </div>
          )}
          {!haveOffers && actionError?.action === 'rent' && (
            <p role="alert" className="text-xs text-danger-text">
              {actionError.text}
            </p>
          )}
        </div>
      </Card>
    </div>
  )
}
