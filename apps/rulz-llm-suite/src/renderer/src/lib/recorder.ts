// Voice (0.81.0): records the microphone as 16 kHz mono samples and returns a WAV for whisper.cpp.
import { encodeWav } from '@shared/voice'

const RATE = 16_000
const MAX_SECONDS = 20 * 60

export interface Recording {
  stop: () => Uint8Array
  cancel: () => void
  /** Seconds recorded so far. */
  seconds: () => number
  /** Recent loudness, 0..1 (for a level meter). */
  level: () => number
}

export async function startRecording(): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } })
  const ctx = new AudioContext({ sampleRate: RATE })
  const source = ctx.createMediaStreamSource(stream)
  // ScriptProcessor is old but needs no separate worklet file, and runs fine for dictation-sized audio.
  const node = ctx.createScriptProcessor(4096, 1, 1)
  const chunks: Float32Array[] = []
  let total = 0
  let level = 0
  node.onaudioprocess = (e) => {
    if (total >= MAX_SECONDS * RATE) return
    const data = new Float32Array(e.inputBuffer.getChannelData(0))
    chunks.push(data)
    total += data.length
    let peak = 0
    for (const x of data) peak = Math.max(peak, Math.abs(x))
    level = level * 0.6 + peak * 0.4
  }
  source.connect(node)
  node.connect(ctx.destination)
  const close = (): void => {
    node.disconnect()
    source.disconnect()
    for (const t of stream.getTracks()) t.stop()
    void ctx.close()
  }
  return {
    stop: () => {
      close()
      const all = new Float32Array(total)
      let o = 0
      for (const c of chunks) {
        all.set(c.subarray(0, Math.min(c.length, total - o)), o)
        o += c.length
      }
      return encodeWav(all, RATE)
    },
    cancel: close,
    seconds: () => total / RATE,
    level: () => Math.min(1, level * 2)
  }
}
