import { ChevronsRight, LoaderCircle, Pause, Play, SkipBack, SkipForward, Square, Volume2 } from 'lucide-react'
import { useEffect } from 'react'
import { toast } from 'sonner'
import { cn } from '../lib/format'
import {
  loadReadingRate,
  nextParagraph,
  nextSection,
  onReadingError,
  pauseReading,
  previousParagraph,
  rateLabel,
  resumeReading,
  setReadingRate,
  SPEECH_RATES,
  stopReading,
  useSpeech
} from '../lib/speech'
import { useAdventure } from '../stores/adventure'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'
import { Button, IconButton, Select } from './ui'

let watching = false
/**
 * What ends a reading besides Stop and its end: another computer, another project or a closed one, leaving the adventure
 * it reads, and another scene while one scene is read (a chapter goes on: it is not tied to the scene on screen).
 */
export function watchReadingContext(): void {
  if (watching) return
  watching = true
  const kind = (): string | undefined => useSpeech.getState().section?.kind
  useLink.subscribe((now, before) => {
    if (now.currentId !== before.currentId) stopReading()
  })
  useProject.subscribe((now, before) => {
    const was = before.state
    if (was && kind() !== 'adventure' && (now.state?.folder !== was.folder || now.state.project.id !== was.project.id)) stopReading()
  })
  useAdventure.subscribe((now, before) => {
    if (before.adventure && kind() === 'adventure' && now.adventure?.id !== before.adventure.id) stopReading()
  })
  useUi.subscribe((now, before) => {
    if (before.sceneId && now.sceneId !== before.sceneId && kind() === 'scene') stopReading()
  })
}

/** How many bars are on screen (the page's and, over it, a sheet's). */
let shown = 0

/**
 * The bar of the reading in progress: what is read, pause, skip, speed and Stop. Put one on every screen that can start
 * a reading (and in a full sheet over it); it renders nothing while nothing is read. When the last one leaves the screen
 * the reading pauses: the voice never runs without a Stop button.
 */
export function ReadingBar({ className }: { className?: string }) {
  const reading = useSpeech((s) => s.reading)
  const status = useSpeech((s) => s.status)
  const rate = useSpeech((s) => s.rate)
  const section = useSpeech((s) => s.section)
  const count = useSpeech((s) => s.sectionCount)

  useEffect(() => {
    shown++
    watchReadingContext()
    void loadReadingRate()
    onReadingError(() => toast.error('The voice stopped reading. You can start it again.'))
    return () => {
      shown--
      // (Looked at a moment later: one screen's bar may take the place of another's.)
      setTimeout(() => {
        if (shown === 0) pauseReading()
      }, 0)
    }
  }, [])

  if (!reading || !section) return null
  const paused = status === 'paused'
  return (
    <div role="region" aria-label="Reading aloud" className={cn('px-safe shrink-0 border-t border-border bg-panel-2', className)}>
      <div role="status" className="flex items-center gap-2 px-3 pt-2">
        {status === 'loading' ? <LoaderCircle size={16} className="shrink-0 animate-spin text-accent" aria-hidden /> : <Volume2 size={16} className="shrink-0 text-accent" aria-hidden />}
        <span className="min-w-0 flex-1 truncate text-[14px]">{section.label}</span>
        <span className="shrink-0 text-[12px] text-faint">{paused ? 'Paused' : status === 'loading' ? 'Getting the text…' : count > 1 ? `${section.index + 1} of ${count}` : ''}</span>
      </div>
      <div className="flex items-center px-1.5 pb-1">
        <IconButton label="Previous paragraph" onClick={() => void previousParagraph()}>
          <SkipBack size={19} />
        </IconButton>
        <IconButton label={paused ? 'Resume reading' : 'Pause reading'} className="text-text" onClick={() => (paused ? void resumeReading() : pauseReading())}>
          {paused ? <Play size={21} /> : <Pause size={21} />}
        </IconButton>
        <IconButton label="Next paragraph" onClick={() => void nextParagraph()}>
          <SkipForward size={19} />
        </IconButton>
        {count > 1 && (
          <IconButton label="Next section" disabled={section.index >= count - 1} onClick={() => void nextSection()}>
            <ChevronsRight size={21} />
          </IconButton>
        )}
        <div className="flex-1" />
        <Select aria-label="Reading speed" className="h-11 w-[4.75rem] shrink-0 text-[14px]" value={rate} onChange={(e) => void setReadingRate(Number(e.target.value))}>
          {SPEECH_RATES.map((r) => (
            <option key={r} value={r}>
              {rateLabel(r)}
            </option>
          ))}
        </Select>
        <Button className="ml-1.5 shrink-0 px-3" aria-label="Stop reading" onClick={stopReading}>
          <Square size={14} /> <span className="max-[359px]:hidden">Stop</span>
        </Button>
      </div>
    </div>
  )
}
