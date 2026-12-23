import { useEffect, useRef, useState } from 'react'
import { Button, Sheet, Spinner } from './ui'
import { type Computer } from '../lib/computers'
import { cameraProblem, frameSize, interpretScan, NOT_A_PAIRING_LINK, shouldDecode } from '../lib/qrScan'

/**
 * Full-screen camera view that reads a pairing QR code. The camera starts only when this opens (that is when Android
 * asks for permission) and every track is stopped when it closes, unmounts or the app goes to the background.
 * The Sheet is a dialog, so the Android back button closes it like the other dialogs.
 */
export function QrScanner({ open, onClose, onPair }: { open: boolean; onClose: () => void; onPair: (c: Omit<Computer, 'id'>) => void }) {
  return (
    <Sheet open={open} onOpenChange={(o) => !o && onClose()} title="Scan QR code" full footer={<Button onClick={onClose}>Close</Button>}>
      {open && <Camera onPair={onPair} onClose={onClose} />}
    </Sheet>
  )
}

function Camera({ onPair, onClose }: { onPair: (c: Omit<Computer, 'id'>) => void; onClose: () => void }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const onPairRef = useRef(onPair)
  onPairRef.current = onPair
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose
  const [status, setStatus] = useState<'starting' | 'scanning'>('starting')
  const [problem, setProblem] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    let stream: MediaStream | null = null
    let timer: ReturnType<typeof setTimeout> | null = null
    let stopped = false
    let last: number | null = null
    const canvas = document.createElement('canvas')
    // Loaded only here: it is big, and used only to pair.
    let decode: typeof import('jsqr').default | null = null

    const stop = (): void => {
      stopped = true
      if (timer) clearTimeout(timer)
      timer = null
      stream?.getTracks().forEach((t) => t.stop())
      stream = null
      const v = videoRef.current
      if (v) v.srcObject = null
    }

    const tick = (): void => {
      if (stopped) return
      timer = setTimeout(tick, 100)
      const video = videoRef.current
      if (!decode || !video || video.readyState < 2 || !shouldDecode(Date.now(), last)) return
      const { width, height } = frameSize(video.videoWidth, video.videoHeight)
      if (!width) return
      // Setting the size clears the canvas and its memory, also to the same size.
      if (canvas.width !== width) canvas.width = width
      if (canvas.height !== height) canvas.height = height
      const ctx = canvas.getContext('2d', { willReadFrequently: true })
      if (!ctx) return
      ctx.drawImage(video, 0, 0, width, height)
      const code = decode(ctx.getImageData(0, 0, width, height).data, width, height, { inversionAttempts: 'dontInvert' })
      // Counted from here: on a slow phone decoding takes as long as the pause, which must stay free for the rest of the page.
      last = Date.now()
      if (!code?.data) return
      const result = interpretScan(code.data)
      if (result.kind === 'other') return setNotice(NOT_A_PAIRING_LINK)
      stop()
      onPairRef.current(result.computer)
    }

    const onHidden = (): void => {
      // The camera stops; close the view too, so coming back is one tap on Scan QR code and not a dead picture.
      if (document.visibilityState === 'hidden') {
        stop()
        onCloseRef.current()
      }
    }
    document.addEventListener('visibilitychange', onHidden)
    window.addEventListener('pagehide', stop)

    import('jsqr').then(
      (m) => (decode = m.default),
      () => {
        if (stopped) return
        stop()
        setProblem((p) => p || 'The scanner could not load. Paste the link below instead.')
      }
    )

    if (!navigator.mediaDevices?.getUserMedia) {
      setProblem('The camera is not available here. Paste the link below instead.')
    } else {
      navigator.mediaDevices
        .getUserMedia({ video: { facingMode: 'environment' }, audio: false })
        .then(async (s) => {
          if (stopped) return s.getTracks().forEach((t) => t.stop())
          stream = s
          const video = videoRef.current
          if (!video) return stop()
          video.srcObject = s
          await video.play().catch(() => undefined)
          if (stopped) return
          setStatus('scanning')
          tick()
        })
        .catch((err: unknown) => {
          if (!stopped) setProblem(cameraProblem(err))
        })
    }

    return () => {
      document.removeEventListener('visibilitychange', onHidden)
      window.removeEventListener('pagehide', stop)
      stop()
    }
  }, [])

  return (
    <div className="flex h-full flex-col gap-3 px-4 pb-3">
      <div className="relative min-h-0 flex-1 overflow-hidden rounded-xl bg-bg">
        <video ref={videoRef} className="absolute inset-0 h-full w-full object-cover" playsInline muted />
        {!problem && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            {status === 'starting' ? <Spinner className="text-accent" /> : <div className="aspect-square w-3/4 max-w-72 rounded-2xl border-2 border-text/80 shadow-[0_0_0_9999px_rgba(0,0,0,0.45)]" />}
          </div>
        )}
        {problem && <p className="absolute inset-0 flex items-center justify-center px-6 text-center text-[15px] text-muted">{problem}</p>}
      </div>
      <p className="text-center text-[14px] text-muted" aria-live="polite">
        {notice || 'Point the camera at the QR code in RulZ Coding Agent’s Settings'}
      </p>
    </div>
  )
}
