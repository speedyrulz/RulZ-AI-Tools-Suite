import { LoaderCircle, Mic, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { errorMessage, invoke } from '../../lib/api'
import { startRecording, type Recording } from '../../lib/recorder'
import { IconButton } from '../ui'

/** Ctrl+Shift+Space starts and stops dictation in the box that has this button. */
const isHotkey = (e: KeyboardEvent): boolean => e.ctrlKey && e.shiftKey && !e.altKey && e.code === 'Space'

/** Push-to-talk dictation (0.81.0): click (or Ctrl+Shift+Space) to start, again to stop; the words go to `onText`. */
export function MicButton({ onText, disabled, hotkey = false }: { onText: (text: string) => void; disabled?: boolean; hotkey?: boolean }) {
  const [state, setState] = useState<'idle' | 'recording' | 'transcribing'>('idle')
  const [seconds, setSeconds] = useState(0)
  const rec = useRef<Recording | null>(null)
  // The microphone takes a moment to open: further clicks and key presses must not open it again.
  const starting = useRef(false)
  const mounted = useRef(true)
  const latest = useRef({ state, onText })
  latest.current = { state, onText }

  const toggle = async (): Promise<void> => {
    if (starting.current || latest.current.state === 'transcribing') return
    if (latest.current.state === 'recording') {
      const r = rec.current
      rec.current = null
      if (!r) return setState('idle')
      const wav = r.stop()
      if (r.seconds() < 0.3) return setState('idle')
      setState('transcribing')
      try {
        const res = await invoke('voice:transcribe', wav)
        if (!res.ok) toast.error(res.error)
        else if (res.text) latest.current.onText(res.text)
        else toast.message('No words were heard.')
      } catch (e) {
        toast.error(errorMessage(e))
      } finally {
        setState('idle')
      }
      return
    }
    starting.current = true
    try {
      const r = await startRecording()
      if (!mounted.current) return r.cancel()
      rec.current = r
      setSeconds(0)
      setState('recording')
    } catch (e) {
      toast.error(`The microphone could not be used: ${errorMessage(e)}`)
    } finally {
      starting.current = false
    }
  }

  useEffect(() => {
    if (state !== 'recording') return
    const t = setInterval(() => setSeconds(Math.floor(rec.current?.seconds() ?? 0)), 250)
    return () => clearInterval(t)
  }, [state])
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      rec.current?.cancel()
    }
  }, [])
  useEffect(() => {
    if (!hotkey || disabled) return
    const onKey = (e: KeyboardEvent): void => {
      if (!isHotkey(e)) return
      e.preventDefault()
      if (!e.repeat) void toggle()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [hotkey, disabled])

  const label =
    state === 'recording' ? `Stop and write it down (${seconds}s)` : state === 'transcribing' ? 'Writing down…' : `Dictate${hotkey ? ' (Ctrl+Shift+Space)' : ''}`
  return (
    <IconButton label={label} onClick={() => void toggle()} disabled={disabled || state === 'transcribing'} className={state === 'recording' ? 'text-danger' : undefined}>
      {state === 'recording' ? <Square size={14} className="animate-pulse" /> : state === 'transcribing' ? <LoaderCircle size={16} className="animate-spin" /> : <Mic size={16} />}
    </IconButton>
  )
}
