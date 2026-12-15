import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import { errorMessage } from '../lib/format'
import { historyRows, sameText, type HistoryRow } from '../lib/history'
import { link } from '../lib/remote'
import { trimContext, wordDiff } from '../lib/wordDiff'
import { useProject } from '../stores/project'
import { NeedsComputer } from './NeedsComputer'
import { Button, Sheet, Spinner } from './ui'

export interface HistorySheetProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  folder: string
  path: string
  /** The scene's title. */
  title: string
  currentText: string
  canRestore: boolean
  /** Shown when canRestore is false. */
  whyNot?: string
  /** Puts the text into the editor; true when it did (the sheet then closes). */
  onRestore: (text: string) => Promise<boolean>
}

/** Earlier versions of a scene kept on the computer: list, preview, compare with the current text, ask to restore. */
export function HistorySheet({ open, onOpenChange, folder, path, title, currentText, canRestore, whyNot, onRestore }: HistorySheetProps) {
  const [rows, setRows] = useState<HistoryRow[] | null>(null)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState<HistoryRow | null>(null)
  const [text, setText] = useState<string | null>(null)
  const [reading, setReading] = useState(false)
  const [compare, setCompare] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [restoring, setRestoring] = useState(false)
  // The project comes from the phone's copy: the computer keeps the versions, and has not opened this project yet.
  const fromCopy = useProject((s) => s.fromCopy)
  // Each load and each read takes a number; an answer with an old number is ignored.
  const listSeq = useRef(0)
  const readSeq = useRef(0)
  // Bumped when the sheet closes, the file changes or another version is chosen: a restore that finishes after that must not close or update anything.
  const restoreGen = useRef(0)

  const load = useCallback(() => {
    const seq = ++listSeq.current
    readSeq.current++
    restoreGen.current++
    setRestoring(false)
    setRows(null)
    setError('')
    setPicked(null)
    setText(null)
    setReading(false)
    setCompare(false)
    link.invoke('novel:history', folder, path).then(
      (items) => {
        if (seq === listSeq.current) setRows(historyRows(items))
      },
      (e) => {
        if (seq === listSeq.current) setError(errorMessage(e))
      }
    )
  }, [folder, path])

  useEffect(() => {
    if (!open) {
      listSeq.current++
      readSeq.current++
      restoreGen.current++
      setRestoring(false)
      setConfirm(false)
      return
    }
    if (fromCopy) return
    load()
    return () => {
      listSeq.current++
      readSeq.current++
    }
  }, [open, load, fromCopy])

  const pick = (row: HistoryRow): void => {
    const seq = ++readSeq.current
    restoreGen.current++
    setRestoring(false)
    setPicked(row)
    setText(null)
    setCompare(false)
    setReading(true)
    link.invoke('novel:readSnapshot', folder, row.snapshot).then(
      (t) => {
        if (seq !== readSeq.current) return
        setText(t)
        setReading(false)
      },
      (e) => {
        if (seq !== readSeq.current) return
        toast.error(errorMessage(e))
        // The computer thins old versions, so this one may be gone: show the list as it is now.
        load()
      }
    )
  }

  const same = text !== null && sameText(text, currentText)
  const parts = useMemo(() => (compare && text !== null ? trimContext(wordDiff(text.replace(/\r\n/g, '\n'), currentText.replace(/\r\n/g, '\n'))) : null), [compare, text, currentText])

  const doRestore = async (): Promise<void> => {
    if (text === null) return
    setConfirm(false)
    setRestoring(true)
    const gen = ++restoreGen.current
    try {
      const done = await onRestore(text)
      // Closed, switched file or another version chosen meanwhile: leave the sheet as it is now.
      if (done && gen === restoreGen.current) onOpenChange(false)
    } finally {
      if (gen === restoreGen.current) setRestoring(false)
    }
  }

  const restoreNote = !canRestore ? whyNot : same ? 'Same as the current text' : undefined

  return (
    <>
      <Sheet open={open} onOpenChange={onOpenChange} full title={picked ? picked.label : 'History'} description={picked ? `${title} · ${picked.size}` : `Earlier versions of ${title}`}>
        <div className="mx-auto max-w-lg space-y-3 px-4 pb-6">
          {fromCopy ? (
            <NeedsComputer feature="history" className="h-auto" />
          ) : picked ? (
            <>
              <div className="flex flex-wrap gap-2">
                <Button size="sm" variant="ghost" onClick={() => { readSeq.current++; restoreGen.current++; setRestoring(false); setPicked(null); setText(null); setReading(false); setCompare(false) }}>
                  Back to the versions
                </Button>
                <Button size="sm" variant={compare ? 'outline' : 'secondary'} disabled={text === null || same} onClick={() => setCompare((c) => !c)}>
                  Compare
                </Button>
              </div>
              {reading || text === null ? (
                <p className="flex items-center gap-2 text-[13px] text-muted">
                  <Spinner /> Loading…
                </p>
              ) : compare && parts ? (
                <>
                  <p className="rounded-2xl border border-border bg-panel p-3 text-[14.5px] leading-relaxed whitespace-pre-wrap">
                    {parts.map((p, i) =>
                      p.kind === 'same' ? (
                        <span key={i}>{p.text}</span>
                      ) : p.kind === 'add' ? (
                        <ins key={i} className="rounded bg-ok/15 text-ok no-underline">
                          {p.text}
                        </ins>
                      ) : (
                        <del key={i} className="rounded bg-danger/10 text-danger">
                          {p.text}
                        </del>
                      )
                    )}
                  </p>
                  <p className="text-[12.5px] text-faint">Red text is only in this version; green text is only in the text you have now.</p>
                </>
              ) : (
                <p className="max-h-[55dvh] overflow-y-auto rounded-2xl border border-border bg-panel p-3 text-[14.5px] leading-relaxed whitespace-pre-wrap">{text || 'This version is empty.'}</p>
              )}
              <div className="space-y-1.5 pt-1">
                <Button className="w-full" variant="primary" disabled={text === null || !canRestore || same || restoring} onClick={() => setConfirm(true)}>
                  {restoring ? <Spinner /> : null} Restore
                </Button>
                {restoreNote && <p className="text-center text-[12.5px] text-faint">{restoreNote}</p>}
              </div>
            </>
          ) : error ? (
            <div className="space-y-3 pt-2">
              <p className="text-[14px] text-danger">{error}</p>
              <Button onClick={load}>Try again</Button>
            </div>
          ) : rows === null ? (
            <p className="flex items-center gap-2 pt-2 text-[13px] text-muted">
              <Spinner /> Loading…
            </p>
          ) : rows.length === 0 ? (
            <p className="pt-2 text-[14px] text-muted">No earlier versions yet. The computer keeps one each time the scene is saved over.</p>
          ) : (
            rows.map((r) => (
              <button key={r.snapshot} type="button" onClick={() => pick(r)} className="flex w-full items-center justify-between gap-3 rounded-2xl border border-border bg-panel-2 p-3 text-left active:bg-hover">
                <span className="text-[14.5px] font-medium">{r.label}</span>
                <span className="text-[12.5px] text-faint">{r.size}</span>
              </button>
            ))
          )}
        </div>
      </Sheet>
      <Sheet
        open={confirm}
        onOpenChange={setConfirm}
        title="Restore this version?"
        description="The text you have now is kept in the history, and Undo brings it back."
        footer={
          <>
            <Button onClick={() => setConfirm(false)}>Cancel</Button>
            <Button variant="primary" onClick={() => void doRestore()}>
              Restore
            </Button>
          </>
        }
      />
    </>
  )
}
