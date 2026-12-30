import { ExternalLink } from 'lucide-react'
import type { AppView } from '@shared/types'
import { openLink } from '../stores/apps'
import { cn, formatBytes, formatDate } from '../lib/format'
import { AppActions } from './AppActions'
import { versionText, type ItemProps } from './AppCard'

const COMMIT = /^[0-9a-f]{40}$/i

/**
 * Where "what changed" is read: a release app's newest release page; a git install's commits from the installed one to
 * the newest (the branch's commit list when the installed commit isn't known). Nothing is asked of GitHub for it.
 */
export function changesLink(view: AppView): { label: string; url: string } | null {
  const latest = view.latest
  if (!latest) return null
  if (view.app.install.kind !== 'source') return latest.url ? { label: 'Full notes', url: latest.url } : null
  const from = view.installed?.version
  if (view.app.repo && from && COMMIT.test(from) && COMMIT.test(latest.version)) {
    return { label: 'New commits', url: `https://github.com/${view.app.repo}/compare/${from}...${latest.version}` }
  }
  return latest.url ? { label: 'New commits', url: latest.url } : null
}

/** "and 1 more release" / "and 3 more releases". */
export function moreReleasesText(n: number): string {
  return `and ${n} more ${n === 1 ? 'release' : 'releases'}`
}

/**
 * The Updates filter's row, in every view: the app, the version it has and the one it can have, when that came out and
 * how big it is, what the releases in between say (one line each), and a link to the full notes. Update and the other
 * buttons are the ones every row has.
 */
export function UpdateRow({ view, onOpen, onInstall, enterHint }: ItemProps) {
  const { app, latest } = view
  const notes = latest?.notes ?? []
  const more = latest?.moreNotes ?? 0
  const link = changesLink(view)
  const facts = [latest && latest.date ? formatDate(latest.date) : null, latest && latest.downloadSize !== null ? formatBytes(latest.downloadSize) : null].filter(Boolean)
  return (
    <div
      data-card=""
      data-enter-hint={enterHint}
      onClick={onOpen}
      className={cn(
        'group relative flex cursor-pointer items-start gap-4 rounded-xl border border-border bg-panel px-3.5 py-2.5 transition-colors hover:border-accent/60 hover:bg-panel-2',
        enterHint && 'search-ring'
      )}
    >
      {/* The keyboard's way in, as large as the card. The mouse clicks the card itself: what is in it keeps its tooltips. */}
      <button type="button" data-app-id={app.id} aria-label={`Open ${app.name}`} aria-describedby={`about-${app.id}`} className="pointer-events-none absolute inset-0 scroll-my-2 outline-none" />
      <img src={view.icon} alt="" draggable={false} className="size-10 shrink-0 rounded-lg border border-border bg-panel-2" />
      <div className="min-w-0 flex-1">
        <h2 className="truncate font-[family-name:var(--font-display)] text-[15px] leading-snug font-semibold text-text">{app.name}</h2>
        <p id={`about-${app.id}`} className="mt-0.5 truncate text-[13px] text-muted">
          {versionText(view)} → {latest?.label}
          {facts.length > 0 && <span className="text-faint"> · {facts.join(' · ')}</span>}
        </p>
        {notes.length > 0 && (
          <ul className="mt-1.5 space-y-0.5">
            {notes.map((n) => (
              <li key={n.version} className="flex gap-2 text-[13px] text-muted">
                <span className="shrink-0 tabular-nums">{n.version}</span>
                {n.line && <span className="min-w-0 flex-1 truncate">{n.line}</span>}
              </li>
            ))}
            {more > 0 && <li className="text-[13px] text-muted">{moreReleasesText(more)}</li>}
          </ul>
        )}
        {link && (
          <button
            className="mt-1.5 inline-flex cursor-pointer items-center gap-1 text-[13px] text-link hover:underline"
            onClick={(e) => {
              e.stopPropagation()
              openLink(link.url)
            }}
          >
            {link.label} <ExternalLink className="size-3" />
          </button>
        )}
      </div>
      <div className="flex shrink-0 justify-end self-center">
        <AppActions view={view} onInstall={onInstall} compact />
      </div>
    </div>
  )
}
