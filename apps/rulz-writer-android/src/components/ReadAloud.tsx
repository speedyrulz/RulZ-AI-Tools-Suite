import { App } from '@capacitor/app'
import { Square, Volume2 } from 'lucide-react'
import { useEffect } from 'react'
import { toast } from 'sonner'
import { isNative } from '../lib/native'
import { loadReadingRate, onReadingError, rateLabel, setReadingRate, SPEECH_RATES, stopReading, useSpeech } from '../lib/speech'
import { Button, Select } from './ui'

/**
 * The bar above the Write toolbar while a scene is read aloud: Stop and the speed. It also ends the reading when the scene
 * changes, the tab is left, or the app goes to the background.
 */
export function ReadAloud({ sceneId }: { sceneId: string }) {
  const reading = useSpeech((s) => s.reading)
  const rate = useSpeech((s) => s.rate)

  useEffect(() => {
    void loadReadingRate()
    onReadingError(() => toast.error('The voice stopped reading. You can start it again.'))
    return () => onReadingError(null)
  }, [])

  // Another scene, or leaving the Write tab (this component goes away with it): reading stops.
  useEffect(() => () => stopReading(), [sceneId])

  useEffect(() => {
    let disposed = false
    let remove: (() => void) | null = null
    const onVisibility = (): void => {
      if (document.visibilityState === 'hidden') stopReading()
    }
    document.addEventListener('visibilitychange', onVisibility)
    if (isNative) {
      void App.addListener('appStateChange', ({ isActive }) => {
        if (!isActive) stopReading()
      }).then((h) => {
        if (disposed) void h.remove()
        else remove = () => void h.remove()
      })
    }
    return () => {
      disposed = true
      document.removeEventListener('visibilitychange', onVisibility)
      remove?.()
    }
  }, [])

  if (!reading) return null
  return (
    <div role="status" className="flex items-center gap-2 border-t border-border bg-panel-2 px-3 py-2">
      <Volume2 size={18} className="shrink-0 text-accent" />
      <span className="min-w-0 flex-1 truncate text-[14px]">Reading aloud</span>
      <Select aria-label="Reading speed" className="h-9 w-[5.5rem] shrink-0 text-[14px]" value={rate} onChange={(e) => void setReadingRate(Number(e.target.value))}>
        {SPEECH_RATES.map((r) => (
          <option key={r} value={r}>
            {rateLabel(r)}
          </option>
        ))}
      </Select>
      <Button size="sm" onClick={stopReading}>
        <Square size={14} /> Stop
      </Button>
    </div>
  )
}
