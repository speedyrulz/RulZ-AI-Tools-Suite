import { ArrowRight } from 'lucide-react'
import { Fragment } from 'react'
import type { StartPathRow } from '@shared/startPaths'

/**
 * The home page's panel for a launcher with nothing installed: a few ways into the suite, each a row of apps in the
 * order they are used. A step opens that app's page. A step carries no data-app-id: the home page finds an app's card
 * by it, to give it the keyboard focus back and to scroll search results into view, and would find the step first.
 */
export function StartHere({ rows, onOpen }: { rows: StartPathRow[]; onOpen: (id: string) => void }) {
  return (
    <section aria-label="Start here" className="mb-5 rounded-xl border border-border bg-panel px-5 py-4">
      <div className="mb-1 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="flex items-center gap-2 font-[family-name:var(--font-display)] text-[13px] font-semibold tracking-[0.16em] text-text uppercase">
          <span className="h-3 w-1 -skew-x-[20deg] bg-accent" /> Start here
        </h2>
        <span className="text-[13px] text-faint">Three ways into the suite. Click an app to read about it.</span>
      </div>
      {rows.map(({ path, steps }, i) => (
        <div
          key={path.id}
          className={`flex flex-wrap items-center gap-x-6 gap-y-3 py-3 ${i > 0 ? 'border-t border-border' : ''} ${i === rows.length - 1 ? 'pb-0' : ''}`}
        >
          <div className="w-[280px] flex-none">
            <h3 className="font-[family-name:var(--font-display)] text-[15px] leading-snug font-semibold text-text">{path.title}</h3>
            <p className="mt-1 text-[13px] leading-[1.5] text-muted">{path.line}</p>
          </div>
          <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2">
            {steps.map(({ view, role }, n) => (
              <Fragment key={view.app.id}>
                {n > 0 && <ArrowRight className="size-4 text-faint" aria-hidden />}
                <button
                  type="button"
                  // Not data-app-id (see above): the page gives the keyboard focus back to this step by this.
                  data-start-step={view.app.id}
                  onClick={() => onOpen(view.app.id)}
                  className="-m-1.5 flex cursor-pointer items-center gap-2.5 rounded-lg p-1.5 text-left transition-colors hover:bg-panel-2"
                >
                  <img src={view.icon} alt="" draggable={false} className="size-10 shrink-0 rounded-lg border border-border bg-panel-2" />
                  <span className="flex flex-col whitespace-nowrap">
                    <span className="text-[13px] font-semibold text-text">{view.app.name}</span>
                    <span className="text-xs leading-4 text-faint">{role}</span>
                  </span>
                </button>
              </Fragment>
            ))}
          </div>
        </div>
      ))}
    </section>
  )
}
