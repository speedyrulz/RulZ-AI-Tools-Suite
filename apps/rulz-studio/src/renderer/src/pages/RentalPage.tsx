import { AlertTriangle, Cloud, X } from 'lucide-react'
import { useEffect } from 'react'
import { AskBanner } from '../components/rental/AskBanner'
import { RentForm } from '../components/rental/RentForm'
import { SetupCard } from '../components/rental/SetupCard'
import { StatusCard } from '../components/rental/StatusCard'
import { IconButton, PageTitle, Spinner } from '../components/ui'
import { useRental } from '../stores/rental'

/** A sentence that belongs to no rental, with a way to close it. */
export function NoticeBar({ text, onClose }: { text: string; onClose: () => void }) {
  return (
    <div role="status" className="flex items-start gap-2 rounded-xl border border-border bg-panel p-3 text-[13px] text-body">
      <AlertTriangle size={14} className="mt-0.5 shrink-0 text-warn-text" aria-hidden />
      <span className="min-w-0 flex-1">{text}</span>
      <IconButton label="Close this message" className="size-6" onClick={onClose}>
        <X size={14} />
      </IconButton>
    </div>
  )
}

export function RentalPage() {
  const state = useRental((s) => s.state)
  const loaded = useRental((s) => s.loaded)
  const noticeClosed = useRental((s) => s.noticeClosed)
  const clearNotice = useRental((s) => s.clearNotice)
  const loadChoices = useRental((s) => s.loadChoices)

  useEffect(() => {
    void loadChoices()
  }, [loadChoices])

  const rental = state?.rental ?? null
  const live = rental && !rental.gone ? rental : null
  const notice = state?.notice ?? null

  return (
    <div className="mx-auto max-w-5xl space-y-5 p-8">
      <PageTitle title="Rental">
        Rent one RTX 50 card on vast.ai for a few hours and use it as one more card in RulZ Render. It costs money by the hour until you stop or destroy it.
      </PageTitle>
      {!loaded || !state ? (
        <p className="flex items-center gap-2 text-[13px] text-muted" role="status">
          <Spinner size={14} /> Reading the state of the rental
        </p>
      ) : (
        <>
          {notice && notice !== noticeClosed && <NoticeBar text={notice} onClose={clearNotice} />}
          {live?.ask && <AskBanner rental={live} />}
          {live ? (
            <>
              {/* first what costs money and how to end it */}
              <StatusCard rental={live} />
              <SetupCard />
            </>
          ) : (
            <>
              <SetupCard />
              {rental?.gone && (
                <div role="status" className="flex items-start gap-2 rounded-xl border border-border bg-panel p-3 text-[13px] text-body">
                  <Cloud size={14} className="mt-0.5 shrink-0 text-muted" aria-hidden />
                  <span>
                    vast.ai no longer has your last rental (machine {rental.machineId > 0 ? rental.machineId : 'not reported'}). It no longer costs anything, and its models and LoRAs are gone.
                  </span>
                </div>
              )}
              <RentForm hfTokenSet={state.keys.hfTokenSet} vastKeySet={state.keys.vastKeySet} />
            </>
          )}
          {state.credit !== null && <p className="text-xs text-faint tabular-nums">Credit on your vast.ai account: ${state.credit.toFixed(2)}</p>}
        </>
      )}
    </div>
  )
}
