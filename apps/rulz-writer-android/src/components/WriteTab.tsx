import { BookMarked, ChevronLeft, ChevronRight, History, ListTree, Redo2, Smartphone, Sparkles, Undo2, Volume2 } from 'lucide-react'
import { useDeferredValue, useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import { findScene } from '@shared/novelOutline'
import { wordCount } from '@shared/novelText'
import { copyText } from '../lib/clipboard'
import { cn, formatNumber, counted as countOf } from '../lib/format'
import { neighbourScene, scenePath } from '../lib/outlineOps'
import { NO_VOICE_MESSAGE, startReading, textToRead } from '../lib/speech'
import { actionProblem, findAction, PROSE_ACTIONS, type EditorSnapshot } from '../lib/runs'
import { needsComputerLine } from '../lib/waiting'
import { startProse } from '../stores/actions'
import { useWaitingDrafts } from '../stores/draftSync'
import { historyLocked, useScene } from '../stores/editor'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'
import { BibleLookupSheet } from './BibleLookupSheet'
import { BufferTextarea, EditorBanners } from './EditorParts'
import { HistorySheet } from './HistorySheet'
import { JobsPill } from './JobCards'
import { NoteChips } from './NoteChips'
import { WhyOff } from './NeedsComputer'
import { Button, Field, IconButton, Sheet, Textarea } from './ui'

let lastAlternatives = 1

/** The scene as it was when Write with AI was opened: the selection only fits this very text. */
type SceneSnapshot = EditorSnapshot & { folder: string; path: string }

/**
 * What to send when Start is tapped, or null when the text on screen is not the one the selection was made in (it was
 * changed on the computer meanwhile). The base hash is read again: a save may have finished while the sheet was open.
 */
export function snapshotNow(snap: SceneSnapshot, b: { folder: string; path: string; text: string; baseHash: string } | null): EditorSnapshot | null {
  if (!b || b.folder !== snap.folder || b.path !== snap.path || b.text !== snap.text) return null
  return { ...snap, baseHash: b.baseHash }
}

/** The words of a text. Counted a moment after the key is on screen, and only when the text is another one. */
function WordCount({ text }: { text: string }) {
  const deferred = useDeferredValue(text)
  return useMemo(() => countOf(wordCount(deferred), 'word'), [deferred])
}

/** The scene editor with the AI actions under it. */
export function WriteTab() {
  const state = useProject((s) => s.state)
  const sceneId = useUi((s) => s.sceneId)
  const setScene = useUi((s) => s.setScene)
  const focused = useUi((s) => s.focus)
  const setOutlineOpen = useUi((s) => s.setOutlineOpen)
  const buffer = useScene((s) => s.buffer)
  const canUndo = useScene((s) => s.canUndo)
  const canRedo = useScene((s) => s.canRedo)
  const historyOff = useScene(historyLocked)
  const loading = useScene((s) => s.loading)
  // The project comes from the phone's copy: what the computer does (the AI) is off, with one line that says why.
  const fromCopy = useProject((s) => s.fromCopy)
  const waiting = useWaitingDrafts()
  const ta = useRef<HTMLTextAreaElement>(null)
  /** The last selection seen in the text (kept because tapping a button can collapse the live one). */
  const sel = useRef<{ path: string; start: number; end: number } | null>(null)
  const [snap, setSnap] = useState<SceneSnapshot | null>(null)
  const [historyOpen, setHistoryOpen] = useState(false)
  const [bibleOpen, setBibleOpen] = useState(false)

  const found = state && sceneId ? findScene(state.outline, sceneId) : null
  // The scene's file was removed on the computer and the owner kept the text on this phone: the editor is closed, the
  // scene is still in the outline. (When it is gone from the outline too, the workspace moves to another scene.)
  const parked = state && found && !buffer && !loading ? waiting.find((d) => d.folder === state.folder && d.path === scenePath(found.scene) && d.why === 'gone') : undefined
  // Its text was sent (the scene is there again) or thrown away meanwhile: the scene opens, so the page is never left empty.
  const parkedPath = parked?.path
  const wasParked = useRef<string | undefined>(undefined)
  useEffect(() => {
    const before = wasParked.current
    wasParked.current = parkedPath
    const s = useScene.getState()
    if (state && found && before && !parkedPath && before === scenePath(found.scene) && !s.buffer && !s.loading) void s.open(state.folder, before)
  })
  if (!state) return null
  if (!found) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 px-8 text-center">
        <p className="text-[15px] text-muted">{state.outline.chapters.length === 0 ? 'This project has no scenes yet.' : 'Choose a scene to write in.'}</p>
        <Button variant="primary" onClick={() => setOutlineOpen(true)}>
          <ListTree size={17} /> Chapters and scenes
        </Button>
      </div>
    )
  }
  const { scene, chapter } = found
  const prev = neighbourScene(state.outline, scene.id, -1)
  const next = neighbourScene(state.outline, scene.id, 1)

  const openActions = (): void => {
    const el = ta.current
    const b = useScene.getState().buffer
    if (!b) return
    const seen = sel.current && sel.current.path === b.path ? sel.current : null
    const clamp = (n: number): number => Math.max(0, Math.min(n, b.text.length))
    const live = el && el.selectionEnd > el.selectionStart ? { start: el.selectionStart, end: el.selectionEnd } : null
    const pick = live ?? (seen && seen.end > seen.start ? seen : null) ?? { start: el?.selectionStart ?? b.text.length, end: el?.selectionEnd ?? b.text.length }
    setSnap({ folder: b.folder, path: b.path, text: b.text, baseHash: b.baseHash, selectionStart: clamp(pick.start), selectionEnd: clamp(pick.end) })
  }

  /** Reads the selection if there is one, else the whole scene, as the text is now. */
  const readAloud = async (): Promise<void> => {
    const b = useScene.getState().buffer
    if (!b) return
    const el = ta.current
    const seen = sel.current && sel.current.path === b.path ? sel.current : null
    const live = el && el.selectionEnd > el.selectionStart ? { start: el.selectionStart, end: el.selectionEnd } : seen
    const result = await startReading(live ? textToRead(b.text, live.start, live.end) : b.text, { id: scene.id, label: scene.title, kind: 'scene' })
    if (result === 'no-voice') toast.error(NO_VOICE_MESSAGE)
    else if (result === 'nothing') toast.message('There is nothing to read in this scene yet.')
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* In focus mode the "Leave focus mode" button sits over the right end of this row. */}
      <div className={cn('flex items-center gap-1 border-b border-border', focused ? 'pr-14' : 'pr-2')}>
        <button className="flex min-w-0 flex-1 items-center gap-2 py-2 pr-2 pl-4 text-left active:bg-hover" onClick={() => setOutlineOpen(true)}>
          <div className="min-w-0 flex-1">
            <div className="truncate text-[16px] font-medium">{scene.title}</div>
            <div className="truncate text-[12.5px] text-faint">
              {chapter.title} · <WordCount text={buffer?.text ?? ''} />
              {scene.targetWords ? ` of about ${formatNumber(scene.targetWords)}` : ''}
            </div>
          </div>
          <ListTree size={18} className="shrink-0 text-muted" />
        </button>
        <IconButton label="Story bible" onClick={() => setBibleOpen(true)}>
          <BookMarked size={18} />
        </IconButton>
      </div>
      {parked ? (
        <div role="status" className="flex flex-1 flex-col items-center justify-center gap-2 px-8 text-center">
          <Smartphone size={28} className="text-warn" aria-hidden />
          <h2 className="font-[family-name:var(--font-display)] text-[16px] font-semibold">This scene was removed on your computer</h2>
          <p className="max-w-xs text-[14px] text-muted">Your text is kept on this phone. Restoring the scene from the trash on your computer sends it.</p>
          <div className="flex flex-wrap justify-center gap-2 pt-1">
            <Button size="sm" onClick={() => copyText(parked.text)}>
              Copy text
            </Button>
            <Button size="sm" onClick={() => setOutlineOpen(true)}>
              <ListTree size={15} /> Choose another scene
            </Button>
          </div>
        </div>
      ) : (
        <>
          <EditorBanners store={useScene} />
          <BufferTextarea
            store={useScene}
            label="Scene text"
            taRef={ta}
            keepPlace
            onSelection={(start, end) => { const p = useScene.getState().buffer?.path; if (p) sel.current = { path: p, start, end } }}
            onRetry={() => void useScene.getState().open(state.folder, scenePath(scene))}
            placeholder={scene.beats ? `Beats: ${scene.beats}` : 'Start writing…'}
          />
        </>
      )}
      <JobsPill />
      {fromCopy && <WhyOff className="border-t border-border bg-panel px-4 pt-2">{needsComputerLine('ai')}</WhyOff>}
      <div className="flex items-center gap-0.5 border-t border-border bg-panel px-2 py-2">
        <IconButton className="size-9" label="Previous scene" disabled={!prev} onClick={() => prev && setScene(prev.id)}>
          <ChevronLeft size={18} />
        </IconButton>
        <IconButton className="size-9" label="Undo" disabled={!canUndo || historyOff} onClick={() => useScene.getState().undo()}>
          <Undo2 size={18} />
        </IconButton>
        <IconButton className="size-9" label="Redo" disabled={!canRedo || historyOff} onClick={() => useScene.getState().redo()}>
          <Redo2 size={18} />
        </IconButton>
        <IconButton className="size-9" label="Earlier versions" disabled={!buffer} onClick={() => setHistoryOpen(true)}>
          <History size={18} />
        </IconButton>
        <IconButton className="size-9" label="Read aloud" disabled={!buffer} onClick={() => void readAloud()}>
          <Volume2 size={18} />
        </IconButton>
        <Button variant="primary" className="flex-1" aria-label="Write with AI" disabled={!buffer || buffer.readOnly || fromCopy} onClick={openActions}>
          <Sparkles size={17} /> <span className="max-[380px]:hidden">Write with AI</span>
        </Button>
        <IconButton className="size-9" label="Next scene" disabled={!next} onClick={() => next && setScene(next.id)}>
          <ChevronRight size={18} />
        </IconButton>
      </div>
      <ActionSheet snap={snap} onClose={() => setSnap(null)} />
      <BibleLookupSheet open={bibleOpen} onOpenChange={setBibleOpen} sceneId={scene.id} />
      {buffer && (
        <HistorySheet
          open={historyOpen}
          onOpenChange={setHistoryOpen}
          folder={buffer.folder}
          path={buffer.path}
          title={scene.title}
          currentText={buffer.text}
          canRestore={!buffer.readOnly && !buffer.conflict}
          whyNot={buffer.readOnly ? 'This scene is read-only.' : buffer.conflict ? 'Choose which text to keep first.' : undefined}
          onRestore={async (text) => {
            const why = await useScene.getState().restoreVersion(buffer.path, text)
            if (why) toast.error(why)
            else toast.success('Restored. The text from before is in the history, and Undo brings it back.')
            return !why
          }}
        />
      )}
    </div>
  )
}

function ActionSheet({ snap, onClose }: { snap: SceneSnapshot | null; onClose: () => void }) {
  const [actionId, setActionId] = useState('continue')
  const [note, setNote] = useState('')
  const [alts, setAlts] = useState(lastAlternatives)
  const [busy, setBusy] = useState(false)
  const def = findAction(actionId)
  const problem = snap ? actionProblem(def, snap, note) : null
  const selected = snap ? Math.max(0, snap.selectionEnd - snap.selectionStart) : 0
  // An action that needs a selection can't stay chosen when there is none (the sheet was opened again).
  useEffect(() => {
    if (snap && selected === 0 && findAction(actionId).needsSelection) setActionId('continue')
  }, [snap, selected, actionId])

  const run = async (): Promise<void> => {
    if (!snap || problem) return
    const fresh = snapshotNow(snap, useScene.getState().buffer)
    if (!fresh) {
      toast.error('The scene changed while this was open. Select the passage again.')
      return onClose()
    }
    setBusy(true)
    lastAlternatives = alts
    try {
      if (await startProse(def, fresh, note, alts)) onClose()
    } finally {
      setBusy(false)
    }
  }

  return (
    <Sheet
      open={!!snap}
      onOpenChange={(o) => !o && onClose()}
      title="Write with AI"
      description={selected > 0 ? `${countOf(selected, 'character')} selected` : 'Nothing selected: actions that need a passage are off. Select text in the scene first.'}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={!!problem || busy} onClick={() => void run()}>
            <Sparkles size={16} /> Start
          </Button>
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        <div role="group" aria-label="Action" className="grid grid-cols-2 gap-2">
          {PROSE_ACTIONS.map((a) => {
            const off = !!snap && a.needsSelection && selected === 0
            return (
              <button
                key={a.id}
                disabled={off}
                aria-pressed={a.id === actionId}
                onClick={() => setActionId(a.id)}
                className={cn(
                  'rounded-xl border px-3 py-2.5 text-left text-[14px] disabled:opacity-40',
                  a.id === actionId ? 'border-accent bg-accent-soft' : 'border-border bg-panel-2 active:border-accent/50'
                )}
              >
                {a.label}
              </button>
            )
          })}
        </div>
        <p className="text-[13px] text-muted">{def.hint}</p>
        <Field label="Note" hint={def.needsNote ? 'Needed for this one.' : 'Optional. Tell the AI what you want.'}>
          <Textarea rows={3} value={note} onChange={(e) => setNote(e.target.value)} />
        </Field>
        <NoteChips note={note} onChange={setNote} />
        <Field label="Alternatives" hint="How many versions to write. More takes longer.">
          <div className="flex gap-1.5">
            {[1, 2, 3, 4].map((n) => (
              <button key={n} aria-pressed={n === alts} className={cn('h-11 w-12 rounded-lg border text-[15px]', n === alts ? 'border-accent bg-accent-soft' : 'border-border text-muted active:bg-hover')} onClick={() => setAlts(n)}>
                {n}
              </button>
            ))}
          </div>
        </Field>
        {problem && <p className="text-[13.5px] text-warn">{problem}</p>}
      </div>
    </Sheet>
  )
}
