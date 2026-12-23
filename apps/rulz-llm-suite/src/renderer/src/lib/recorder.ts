// Voice (0.81.0): records the microphone as 16 kHz mono samples and returns a WAV for whisper.cpp.
import { pcm16, writeWavHeader } from '@shared/voice'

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
  // Kept as 16-bit, as the WAV holds them: half the size of the floats.
  const chunks: Int16Array[] = []
  let wav: Uint8Array | null = null
  let total = 0
  let level = 0
  node.onaudioprocess = (e) => {
    if (total >= MAX_SECONDS * RATE) return
    const data = e.inputBuffer.getChannelData(0)
    const block = new Int16Array(data.length)
    let peak = 0
    for (let i = 0; i < data.length; i++) {
      block[i] = pcm16(data[i])
      peak = Math.max(peak, Math.abs(data[i]))
    }
    chunks.push(block)
    total += data.length
    level = level * 0.6 + peak * 0.4
  }
  source.connect(node)
  node.connect(ctx.destination)
  const close = (): void => {
    // A late block would no longer match the WAV.
    node.onaudioprocess = null
    node.disconnect()
    source.disconnect()
    for (const t of stream.getTracks()) t.stop()
    void ctx.close()
  }
  return {
    stop: () => {
      // The blocks are gone after the first call; a second one gets the same WAV.
      if (wav) return wav
      close()
      const buf = new ArrayBuffer(44 + total * 2)
      writeWavHeader(buf, total, RATE)
      // Int16Array uses the machine's byte order: little-endian, as WAV needs, on every machine this app runs on.
      const all = new Int16Array(buf, 44)
      let o = 0
      for (const c of chunks) {
        all.set(c.subarray(0, Math.min(c.length, total - o)), o)
        o += c.length
      }
      chunks.length = 0
      wav = new Uint8Array(buf)
      return wav
    },
    cancel: () => {
      close()
      chunks.length = 0
    },
    seconds: () => total / RATE,
    level: () => Math.min(1, level * 2)
  }
}
