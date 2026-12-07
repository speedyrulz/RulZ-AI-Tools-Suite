import { AlertTriangle, CheckCircle2, CircleDashed, Wrench } from 'lucide-react'
import type { WorksWithRow } from '@shared/worksWith'
import { Badge } from './ui'

/**
 * The apps this one is used together with. A row is one button, so a click anywhere on it opens that app's page,
 * whether it is installed or not. The padding is taken back by the negative margin, so the content lines up with the
 * card's other content and nothing moves on hover.
 */
export function WorksWithList({ rows, onOpen }: { rows: WorksWithRow[]; onOpen: (id: string) => void }) {
  return (
    <ul className="-my-[9px] space-y-1">
      {rows.map(({ view, why, needed }) => {
        const installed = view.installed !== null
        // Ready to use: installed, its files there and its setup finished. Anything else is still a problem for the app.
        const ready = installed && !view.missing && !view.installed!.needsSetup
        return (
          <li key={view.app.id} className="-mx-[9px]">
            <button
              type="button"
              onClick={() => onOpen(view.app.id)}
              className="flex w-full cursor-pointer items-start gap-3 rounded-lg border border-transparent p-2 text-left transition-colors hover:border-accent/60 hover:bg-panel-2"
            >
              <img src={view.icon} alt="" draggable={false} className="size-10 shrink-0 rounded-lg border border-border bg-panel-2" />
              <div className="min-w-0 flex-1">
                <div className="text-[13px] font-semibold text-text">{view.app.name}</div>
                <p className="text-[13px] leading-[1.5] text-muted">{why}</p>
                <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                  {needed &&
                    (ready ? (
                      <Badge>Needed</Badge>
                    ) : (
                      <Badge tone="warn">
                        <AlertTriangle className="size-3" /> Needed
                      </Badge>
                    ))}
                  {!installed ? (
                    <Badge>
                      <CircleDashed className="size-3" /> Not installed
                    </Badge>
                  ) : view.missing ? (
                    <Badge tone="warn">
                      <AlertTriangle className="size-3" /> Files missing
                    </Badge>
                  ) : view.installed!.needsSetup ? (
                    <Badge tone="warn">
                      <Wrench className="size-3" /> Setup incomplete
                    </Badge>
                  ) : (
                    <Badge tone="ok">
                      <CheckCircle2 className="size-3" /> Installed
                    </Badge>
                  )}
                </div>
              </div>
            </button>
          </li>
        )
      })}
    </ul>
  )
}
