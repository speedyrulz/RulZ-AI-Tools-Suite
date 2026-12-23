import { Check, Replace, Search, Square, Undo2 } from 'lucide-react'
import { memo, useCallback, useEffect, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import { cn, formatNumber } from '../lib/format'
import type { Snippet } from '../lib/search'
import { useProject } from '../stores/project'
import { canUndoOutcomes, isInterrupted, undoOffer, useSearch, type Outcome, type OutcomeStatus, type PreviewScene, type SceneHits, type SceneRef } from '../stores/search'
import { NeedsComputer } from './NeedsComputer'
import { Badge, Button, Field, Input, Sheet, Spinner } from './ui'

/** How many hits or changes of a scene show before "Show all". */
const SHOWN = 5

const count = (n: number, one: string, many = `${one}s`): string => `${formatNumber(n)} ${n === 1 ? one : many}`

function Chip({ on, onClick, children }: { on: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={onClick}
      className={cn('inline-flex h-9 items-center gap-1 rounded-full border px-3 text-[13px]', on ? 'border-accent/70 bg-accent-soft text-text' : 'border-border text-muted active:bg-hover')}
    >
      {on && <Check size={14} />}
      {children}
    </button>
  )
}

/** A snippet with the match marked. */
function SnippetText({ s, tone = 'accent' }: { s: Snippet; tone?: 'accent' | 'old' | 'new' }) {
  const mark = tone === 'old' ? 'bg-danger/10 text-danger' : tone === 'new' ? 'bg-ok/15 text-ok' : 'bg-accent-soft text-text'
  return (
    <span className="text-[14px] leading-relaxed break-words text-muted">
      {s.before}
      <mark className={cn('rounded px-0.5', mark)}>{s.match || <span className="text-faint">(nothing)</span>}</mark>
      {s.after}
    </span>
  )
}

const replaceName = (r: { query: string; replacement: string }): string => `“${r.query}” with ${r.replacement ? `“${r.replacement}”` : 'nothing'}`

/** Scenes grouped under their chapter's title, in the order given. */
function byChapter<T extends SceneRef>(scenes: T[]): { title: string; scenes: T[] }[] {
  const out: { title: string; scenes: T[] }[] = []
  for (const s of scenes) {
    const last = out[out.length - 1]
    if (last && last.title === s.chapterTitle) last.scenes.push(s)
    else out.push({ title: s.chapterTitle, scenes: [s] })
  }
  return out
}

function ChapterGroup({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-2">
      <h3 className="text-[13px] font-medium text-faint">{title}</h3>
      {children}
    </section>
  )
}

const Hits = memo(function Hits({ scene, onOpen }: { scene: SceneHits; onOpen: (scene: SceneHits, from: number) => void }) {
  const [all, setAll] = useState(false)
  const shown = all ? scene.hits : scene.hits.slice(0, SHOWN)
  return (
    <div className="space-y-1.5 rounded-2xl border border-border bg-panel-2 p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="min-w-0 truncate text-[15px] font-medium">{scene.sceneTitle}</span>
        <Badge>{count(scene.count, 'match', 'matches')}</Badge>
      </div>
      <ul className="space-y-1">
        {shown.map((hit) => (
          <li key={hit.from}>
            <button type="button" className="w-full rounded-lg px-2 py-1.5 text-left active:bg-hover" onClick={() => onOpen(scene, hit.from)}>
              <SnippetText s={hit.snippet} />
            </button>
          </li>
        ))}
      </ul>
      {scene.hits.length > SHOWN && (
        <button type="button" className="px-2 text-[13px] text-muted underline" onClick={() => setAll(!all)}>
          {all ? 'Show fewer' : `Show all ${formatNumber(scene.hits.length)}`}
        </button>
      )}
    </div>
  )
})

/** The scenes with matches. (Not drawn again for every key typed in the fields above it.) */
const HitList = memo(function HitList({ scenes, onOpen }: { scenes: SceneHits[]; onOpen: (scene: SceneHits, from: number) => void }) {
  return byChapter(scenes).map((g) => (
    <ChapterGroup key={g.title} title={g.title}>
      {g.scenes.map((scene) => (
        <Hits key={scene.path} scene={scene} onOpen={onOpen} />
      ))}
    </ChapterGroup>
  ))
})

const PreviewCard = memo(function PreviewCard({ scene, onTick }: { scene: PreviewScene; onTick: (path: string, ticked: boolean) => void }) {
  const [all, setAll] = useState(false)
  const shown = all ? scene.changes : scene.changes.slice(0, SHOWN)
  return (
    <div className={cn('space-y-2 rounded-2xl border p-3', scene.ticked ? 'border-accent/70 bg-panel-2' : 'border-border bg-panel opacity-70')}>
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate text-[15px] font-medium">{scene.sceneTitle}</div>
          <div className="text-[12.5px] text-faint">
            {count(scene.count, 'change')}
            {scene.source === 'editor' ? ' in the text open on this phone' : ''}
          </div>
        </div>
        <Chip on={scene.ticked} onClick={() => onTick(scene.path, !scene.ticked)}>
          Replace here
        </Chip>
      </div>
      <ul className="space-y-1.5">
        {shown.map((c, i) => (
          <li key={i} className="space-y-0.5 border-l-2 border-border pl-2.5">
            <div>
              <SnippetText s={c.before} tone="old" />
            </div>
            <div>
              <SnippetText s={c.after} tone="new" />
            </div>
          </li>
        ))}
      </ul>
      {scene.changes.length > SHOWN && (
        <button type="button" className="text-[13px] text-muted underline" onClick={() => setAll(!all)}>
          {all ? 'Show fewer' : `Show all ${formatNumber(scene.changes.length)} changes`}
        </button>
      )}
    </div>
  )
})

const OUTCOME_LABEL: Record<OutcomeStatus, { label: string; tone: 'ok' | 'warn' | 'neutral' | 'danger' }> = {
  written: { label: 'Replaced', tone: 'ok' },
  undone: { label: 'Put back', tone: 'ok' },
  skipped: { label: 'Not changed', tone: 'neutral' },
  notUndone: { label: 'Not put back', tone: 'warn' },
  unconfirmed: { label: 'Could not be confirmed', tone: 'danger' }
}

function OutcomeList({ list }: { list: Outcome[] }) {
  return (
    <ul className="space-y-2">
      {list.map((o) => {
        const { label, tone } = OUTCOME_LABEL[o.status]
        return (
          <li key={o.ref.path} className="space-y-1 rounded-2xl border border-border bg-panel-2 p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="min-w-0 truncate text-[14.5px] font-medium">{o.ref.sceneTitle}</span>
              <Badge tone={tone}>{label}</Badge>
            </div>
            {o.reason && <p className="text-[13px] text-muted">{o.reason}</p>}
          </li>
        )
      })}
    </ul>
  )
}

/**
 * Search the project, and find and replace. Full screen. While a replace or undo runs it stays open (Back and the
 * close arrow do nothing then; Stop ends it after the scene being changed).
 */
export function SearchSheet({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const s = useSearch()
  const [replacing, setReplacing] = useState(false)
  // The project comes from the phone's copy: every scene is read through the computer, which has not opened it yet.
  const fromCopy = useProject((s) => s.fromCopy)
  useEffect(() => {
    if (open && !fromCopy) void useSearch.getState().loadRecord()
  }, [open, fromCopy])

  const running = s.run !== null
  const interrupted = isInterrupted(s)
  const offer = running ? null : undoOffer(s.record)

  const openHit = useCallback(
    (scene: SceneHits, from: number): void => {
      onOpenChange(false)
      void useSearch.getState().goTo(scene, from).then((why) => why && toast.error(why))
    },
    [onOpenChange]
  )

  let title = 'Search the project'
  let body: ReactNode
  let footer: ReactNode = null

  if (s.run) {
    const { run } = s
    title = run.kind === 'replace' ? 'Replacing' : 'Undoing the replace'
    const percent = run.total ? Math.round((run.done / run.total) * 100) : 0
    body = (
      <div className="mx-auto max-w-lg space-y-4 px-4 pb-6">
        <p className="flex items-center gap-2 text-[15px]">
          <Spinner className="text-muted" />
          {run.current ? `Scene ${formatNumber(run.done + 1)} of ${formatNumber(run.total)}: ${run.current}` : `${count(run.total, 'scene')} to go`}
        </p>
        <div className="h-1.5 overflow-hidden rounded-full bg-track" role="progressbar" aria-valuenow={percent} aria-valuemin={0} aria-valuemax={100}>
          <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${percent}%` }} />
        </div>
        <p className="text-[13.5px] text-muted">Each scene is checked again and saved on its own. Stay here until it is done; Stop ends it after the scene being changed now.</p>
      </div>
    )
    footer = (
      <Button variant="danger" disabled={run.stopping} onClick={() => s.stop()}>
        <Square size={15} /> {run.stopping ? 'Stopping after this scene' : 'Stop'}
      </Button>
    )
  } else if (s.outcomes) {
    const { outcomes } = s
    const done = outcomes.list.filter((o) => o.status === (outcomes.kind === 'replace' ? 'written' : 'undone')).length
    title = outcomes.kind === 'replace' ? 'Replace: what happened' : 'Undo: what happened'
    body = (
      <div className="mx-auto max-w-lg space-y-4 px-4 pb-6">
        <p className="text-[15px]">
          {outcomes.kind === 'replace' ? `Replaced in ${count(done, 'scene')}.` : `Put back in ${count(done, 'scene')}.`}
          {outcomes.list.length > done ? ` ${count(outcomes.list.length - done, 'scene')} left as they were or not confirmed, see below.` : ''}
        </p>
        {outcomes.note && <p className="rounded-xl bg-warn/10 px-3 py-2 text-[13.5px] text-warn">{outcomes.note}</p>}
        <OutcomeList list={outcomes.list} />
      </div>
    )
    footer = (
      <>
        {outcomes.kind === 'replace' && canUndoOutcomes(s) && (
          <Button onClick={() => void s.undo()}>
            <Undo2 size={16} /> Undo the replace
          </Button>
        )}
        {outcomes.kind === 'undo' && canUndoOutcomes(s) && (
          <Button onClick={() => void s.undo()}>
            <Undo2 size={16} /> Undo again
          </Button>
        )}
        <Button variant="primary" onClick={() => s.clearOutcomes()}>
          Done
        </Button>
      </>
    )
  } else if (s.preview) {
    const { preview } = s
    const ticked = preview.scenes.filter((x) => x.ticked)
    const changes = ticked.reduce((n, x) => n + x.count, 0)
    title = `Replace “${preview.query}”`
    body = (
      <div className="mx-auto max-w-lg space-y-4 px-4 pb-6">
        <p className="text-[14.5px] text-muted">
          {preview.scenes.length === 0
            ? 'There is nothing to replace.'
            : `With ${preview.replacement ? `“${preview.replacement}”` : 'nothing (the matches are deleted)'}. Check each change; nothing is written until you confirm. Each scene keeps its earlier version on the computer.`}
        </p>
        {s.error && <p className="rounded-xl bg-danger-bg px-3 py-2 text-[13.5px] text-danger-text">{s.error}</p>}
        {offer && preview.scenes.length > 0 && (
          <p className="rounded-xl bg-warn/10 px-3 py-2 text-[13.5px] text-warn">Once this replace has changed a scene, the last one can no longer be undone here.</p>
        )}
        {byChapter(preview.scenes).map((g) => (
          <ChapterGroup key={g.title} title={g.title}>
            {g.scenes.map((scene) => (
              <PreviewCard key={scene.path} scene={scene} onTick={s.tick} />
            ))}
          </ChapterGroup>
        ))}
        {preview.skipped.length > 0 && (
          <ChapterGroup title="Left out">
            <ul className="space-y-2">
              {preview.skipped.map((k) => (
                <li key={k.ref.path} className="space-y-1 rounded-2xl border border-border bg-panel p-3">
                  <div className="text-[14.5px] font-medium">{k.ref.sceneTitle}</div>
                  <p className="text-[13px] text-muted">{k.reason}</p>
                </li>
              ))}
            </ul>
          </ChapterGroup>
        )}
      </div>
    )
    footer = (
      <>
        <Button onClick={() => s.closePreview()}>Back</Button>
        <Button variant="primary" disabled={ticked.length === 0} onClick={() => void s.replace()}>
          <Replace size={16} /> {ticked.length ? `Replace ${count(changes, 'match', 'matches')} in ${count(ticked.length, 'scene')}` : 'Replace'}
        </Button>
      </>
    )
  } else {
    const { result } = s
    const canSearch = s.query.length > 0 && !s.searching
    body = (
      <div className="mx-auto max-w-lg space-y-4 px-4 pb-6">
        <form
          className="space-y-3"
          onSubmit={(e) => {
            e.preventDefault()
            if (canSearch) void s.search()
          }}
        >
          <Input value={s.query} onChange={(e) => s.setQuery(e.target.value)} placeholder="Find in every scene" aria-label="Find" enterKeyHint="search" autoCapitalize="none" autoCorrect="off" spellCheck={false} />
          <div className="flex flex-wrap items-center gap-2">
            <Chip on={s.matchCase} onClick={() => s.setMatchCase(!s.matchCase)}>
              Match case
            </Chip>
            <Chip on={s.wholeWord} onClick={() => s.setWholeWord(!s.wholeWord)}>
              Whole words
            </Chip>
            <Chip on={replacing} onClick={() => setReplacing(!replacing)}>
              Replace
            </Chip>
          </div>
          {replacing && (
            <Field label="Replace with" hint="Inserted exactly as you type it. You see every change before anything is written.">
              <Input value={s.replacement} onChange={(e) => s.setReplacement(e.target.value)} placeholder="Nothing: the matches are deleted" aria-label="Replace with" autoCapitalize="none" autoCorrect="off" spellCheck={false} />
            </Field>
          )}
          <div className="flex flex-wrap justify-end gap-2">
            {replacing && (
              <Button type="button" disabled={!s.query || s.previewing} onClick={() => void s.buildPreview()}>
                {s.previewing ? <Spinner /> : <Replace size={16} />} Replace all
              </Button>
            )}
            <Button type="submit" variant="primary" disabled={!canSearch}>
              {s.searching ? <Spinner /> : <Search size={16} />} Search
            </Button>
          </div>
        </form>
        {s.error && <p className="rounded-xl bg-danger-bg px-3 py-2 text-[13.5px] text-danger-text">{s.error}</p>}
        {offer && (
          <div className={cn('space-y-2 rounded-2xl border p-3', interrupted ? 'border-warn/40 bg-warn/10' : 'border-border bg-panel-2')}>
            <p className="text-[14px]">
              {interrupted
                ? 'The last replace or undo was interrupted when the app closed. Nothing more is changed by itself.'
                : offer.gone.length
                  ? 'An earlier replace can still be undone.'
                  : 'The last replace can still be undone.'}{' '}
              <span className="text-muted">
                {replaceName(offer.record)}, {count(offer.record.entries.filter((e) => e.state !== 'undone' && e.state !== 'kept').length, 'scene')}.
              </span>
            </p>
            {offer.gone.map((g, i) => (
              <p key={i} className="text-[13px] text-muted">
                The later replace of {replaceName(g)} can’t be undone now: {g.scenes.join(', ')} {g.scenes.length === 1 ? 'is' : 'are'} gone from the computer. Nothing is written to a deleted scene. If it is restored
                there, Undo puts back the later replace first; the computer’s history may have its old text too.
              </p>
            ))}
            <Button size="sm" onClick={() => void s.undo()}>
              <Undo2 size={15} /> Undo the replace
            </Button>
          </div>
        )}
        {result && (
          <div className="space-y-4">
            <p className="text-[14px] text-muted" aria-live="polite">
              {result.total ? `${count(result.total, 'match', 'matches')} in ${count(result.scenes.length, 'scene')} for “${result.query}”.` : `Nothing found for “${result.query}”.`}
            </p>
            <HitList scenes={result.scenes} onOpen={openHit} />
            {result.unread.length > 0 && (
              <ChapterGroup title="Not searched">
                <ul className="space-y-1.5">
                  {result.unread.map((u) => (
                    <li key={u.ref.path} className="text-[13.5px] text-muted">
                      {u.ref.sceneTitle}: {u.reason}
                    </li>
                  ))}
                </ul>
              </ChapterGroup>
            )}
          </div>
        )}
      </div>
    )
  }

  if (fromCopy && !running) {
    title = 'Search the project'
    body = <NeedsComputer feature="search" />
    footer = null
  }

  return (
    <Sheet
      open={open}
      onOpenChange={(o) => {
        // Back (Android's back button sends Escape) must not leave a replace or undo half way.
        if (!o && running) return
        onOpenChange(o)
      }}
      full
      dismissable={!running}
      title={title}
      footer={footer}
    >
      {body}
    </Sheet>
  )
}
