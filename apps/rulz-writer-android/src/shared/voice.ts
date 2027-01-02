// Voice in and out (0.81.0): dictation with whisper.cpp's whisper-server (on the CPU by default), and read-aloud with
// llama.cpp's llama-tts and an OuteTTS model (on the GPU by default). Audio never leaves this PC. Shared by main and the
// renderer.
import { cutAt } from './tools'

export interface VoiceSettings {
  /** whisper-server(.exe); '' = the one the app downloaded. */
  whisperServer: string
  /** A whisper.cpp ggml model (.bin); '' = the one the app downloaded. */
  whisperModel: string
  /** 'auto' or a language code such as 'en', 'de'. */
  language: string
  /** Let whisper.cpp use the GPU (off: CPU only, the GPUs stay free for the chat model). */
  whisperGpu: boolean
  /** OuteTTS model (.gguf) for read-aloud; '' = the downloaded one. */
  ttsModel: string
  /** WavTokenizer (.gguf) that turns OuteTTS's output into sound; '' = the downloaded one. */
  ttsVocoder: string
  /** GPU layers for read-aloud (0 = CPU). */
  ttsGpuLayers: number
  /** Read each new chat reply aloud when it is done. */
  autoRead: boolean
}

export const DEFAULT_VOICE_SETTINGS: VoiceSettings = {
  whisperServer: '',
  whisperModel: '',
  language: 'auto',
  whisperGpu: false,
  ttsModel: '',
  ttsVocoder: '',
  ttsGpuLayers: 99,
  autoRead: false
}

/** Speech models offered for download (Hugging Face ggerganov/whisper.cpp). */
export const WHISPER_MODELS = [
  { file: 'ggml-base.en-q8_0.bin', size: 81_781_811, label: 'Base, English only (fast, 82 MB)' },
  { file: 'ggml-base-q8_0.bin', size: 81_768_585, label: 'Base, any language (fast, 82 MB)' },
  { file: 'ggml-small.en-q8_0.bin', size: 264_477_561, label: 'Small, English only (better, 264 MB)' },
  { file: 'ggml-small-q8_0.bin', size: 264_464_607, label: 'Small, any language (better, 264 MB)' },
  { file: 'ggml-large-v3-turbo-q5_0.bin', size: 574_041_195, label: 'Large v3 turbo (best, 574 MB; slow on the CPU)' }
] as const
export const WHISPER_REPO = 'ggerganov/whisper.cpp'

/** Read-aloud models offered for download. */
export const TTS_FILES = {
  model: { repo: 'OuteAI/OuteTTS-0.2-500M-GGUF', file: 'OuteTTS-0.2-500M-Q8_0.gguf', size: 536_666_752 },
  vocoder: { repo: 'ggml-org/WavTokenizer', file: 'WavTokenizer-Large-75-F16.gguf', size: 130_186_688 }
} as const

export interface VoiceStatus {
  whisperServer: string | null
  whisperModel: string | null
  /** llama-tts next to llama-server, if there. */
  ttsTool: string | null
  ttsModel: string | null
  ttsVocoder: string | null
  /** A download running now. */
  download: VoiceDownload | null
}

export interface VoiceDownload {
  what: string
  done: number
  total: number | null
  error?: string
}

export type VoiceGet = { kind: 'whisper-build'; gpu: boolean } | { kind: 'whisper-model'; file: string } | { kind: 'tts' }

export interface VoiceIpcInvoke {
  'voice:status': () => VoiceStatus
  /** Transcribes a 16 kHz mono 16-bit WAV. */
  'voice:transcribe': (wav: Uint8Array) => { ok: true; text: string } | { ok: false; error: string }
  /** Speaks text: the WAV of each part comes as a voice:audio event; resolves when all are made (or stopped). */
  'voice:speak': (id: string, text: string) => { ok: true } | { ok: false; error: string }
  'voice:stopSpeaking': () => void
  'voice:get': (what: VoiceGet) => { ok: true } | { ok: false; error: string }
  'voice:cancelGet': () => void
}

export interface VoiceIpcEvents {
  'voice:audio': { id: string; part: number; wav: Uint8Array; last: boolean }
  'voice:download': VoiceDownload | null
}

/** whisper.cpp writes these for silence and noise; they are not words. */
export function cleanTranscript(text: string): string {
  return text
    .replace(/\[(BLANK_AUDIO|MUSIC|NOISE|SILENCE|INAUDIBLE|Music|Silence|Applause|Laughter)[^\]]*\]/gi, ' ')
    .replace(/\((music|silence|noise|inaudible)[^)]*\)/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

const EMPHASIS = /[*~]{1,3}(?=\S)([^*~\n]*[^*~\s])[*~]{1,3}|(?<![\p{L}\p{N}_])_{1,3}(?=[^\s_])([^_\n]*[^_\s])_{1,3}(?![\p{L}\p{N}_])/gu

/** The words to read aloud: no thinking, code, links, tables or Markdown marks. */
export function speakableText(markdown: string): string {
  return markdown
    .replace(/<think>[\s\S]*?(<\/think>|$)/gi, ' ')
    .replace(/```[\s\S]*?(```|$)/g, ' (code) ')
    .replace(/`([^`]*)`/g, '$1')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/https?:\/\/\S+/g, ' ')
    .replace(/^\s*\|.*\|\s*$/gm, ' ')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/^\s*[-*+]\s+/gm, '')
    .replace(/^\s*>\s?/gm, '')
    // Marks that touch the text inside them, twice for nested ones: not "2 * 3 * 4", not my_var_name.
    .replace(EMPHASIS, '$1$2')
    .replace(EMPHASIS, '$1$2')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Splits text into parts of at most `max` characters at sentence ends (OuteTTS handles short parts best). */
export function speechParts(text: string, max = 280): string[] {
  // A sentence ends where white space follows its mark, so 3.14 and example.com stay whole.
  const sentences = (text.match(/[\s\S]+?(?:[.!?…]+["')\]]*(?=\s|$)|$)/g) ?? []).filter((s) => /[^\s.!?…"')\]]/.test(s))
  const parts: string[] = []
  let cur = ''
  for (const s0 of sentences) {
    let s = s0.trim()
    while (s.length > max) {
      let at = s.lastIndexOf(' ', max)
      if (at < max / 2) at = cutAt(s, max)
      if (cur) parts.push(cur)
      cur = ''
      parts.push(s.slice(0, at).trim())
      s = s.slice(at).trim()
    }
    if (!s) continue
    if (cur && cur.length + 1 + s.length > max) {
      parts.push(cur)
      cur = s
    } else cur = cur ? `${cur} ${s}` : s
  }
  if (cur) parts.push(cur)
  return parts
}

/** A float sample in [-1, 1] as a 16-bit one (clamped; storing it cuts the fraction and makes NaN 0). */
export function pcm16(sample: number): number {
  const s = Math.max(-1, Math.min(1, sample))
  return s < 0 ? s * 0x8000 : s * 0x7fff
}

/** Writes the 44-byte header of a 16-bit mono WAV file with `samples` samples at the start of `buf`. */
export function writeWavHeader(buf: ArrayBuffer, samples: number, sampleRate: number): void {
  const v = new DataView(buf)
  const str = (o: number, s: string): void => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i))
  }
  str(0, 'RIFF')
  v.setUint32(4, 36 + samples * 2, true)
  str(8, 'WAVE')
  str(12, 'fmt ')
  v.setUint32(16, 16, true)
  v.setUint16(20, 1, true)
  v.setUint16(22, 1, true)
  v.setUint32(24, sampleRate, true)
  v.setUint32(28, sampleRate * 2, true)
  v.setUint16(32, 2, true)
  v.setUint16(34, 16, true)
  str(36, 'data')
  v.setUint32(40, samples * 2, true)
}

/** A 16-bit mono WAV file from float samples in [-1, 1]. */
export function encodeWav(samples: Float32Array, sampleRate: number): Uint8Array {
  const buf = new ArrayBuffer(44 + samples.length * 2)
  writeWavHeader(buf, samples.length, sampleRate)
  const v = new DataView(buf)
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, pcm16(samples[i]), true)
  return new Uint8Array(buf)
}

/** Whether bytes are a WAV file (RIFF....WAVE). */
export function isWav(b: Uint8Array): boolean {
  return b.length > 44 && String.fromCharCode(...b.subarray(0, 4)) === 'RIFF' && String.fromCharCode(...b.subarray(8, 12)) === 'WAVE'
}
