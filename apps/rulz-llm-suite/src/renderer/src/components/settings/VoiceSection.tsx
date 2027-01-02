import { Download, FolderSearch, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { WHISPER_MODELS, type VoiceDownload, type VoiceSettings, type VoiceStatus } from '@shared/voice'
import { errorMessage, invoke, on } from '../../lib/api'
import { formatBytes } from '../../lib/format'
import { useApp } from '../../stores/app'
import { Button, Field, IconButton, NumberInput, ProgressBar, Select, Switch } from '../ui'
import { PathInput } from './PathInput'

const LANGUAGES: [string, string][] = [
  ['auto', 'Detect'],
  ['en', 'English'],
  ['de', 'German'],
  ['fr', 'French'],
  ['es', 'Spanish'],
  ['it', 'Italian'],
  ['pt', 'Portuguese'],
  ['nl', 'Dutch'],
  ['pl', 'Polish'],
  ['ru', 'Russian'],
  ['uk', 'Ukrainian'],
  ['ja', 'Japanese'],
  ['zh', 'Chinese'],
  ['ko', 'Korean']
]

const shortPath = (p: string | null): string => (p ? (p.split(/[\\/]/).pop() ?? p) : 'not found')

/** Settings for dictation and read-aloud (0.81.0). */
export function VoiceSection() {
  const settings = useApp((s) => s.settings)
  const update = useApp((s) => s.updateSettings)
  const [status, setStatus] = useState<VoiceStatus | null>(null)
  const [download, setDownload] = useState<VoiceDownload | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [pickModel, setPickModel] = useState<string>(WHISPER_MODELS[0].file)
  const refresh = (): void => void invoke('voice:status').then((s) => {
    setStatus(s)
    setDownload(s.download)
  }, () => undefined)
  useEffect(() => {
    refresh()
    return on('voice:download', (d) => {
      setDownload(d)
      if (!d || d.error) refresh()
    })
  }, [])
  if (!settings) return null
  const voice = settings.voice
  const set = (patch: Partial<VoiceSettings>): void => {
    void update({ voice: { ...voice, ...patch } }).then(refresh)
  }
  const get = async (what: Parameters<typeof invoke<'voice:get'>>[1]): Promise<void> => {
    setError(null)
    try {
      const r = await invoke('voice:get', what)
      if (!r.ok) setError(r.error)
    } catch (e) {
      setError(errorMessage(e))
    }
    refresh()
  }
  const pickFile = async (title: string, ext: string[], key: 'whisperServer' | 'whisperModel' | 'ttsModel' | 'ttsVocoder'): Promise<void> => {
    const f = await invoke('dialog:pickFile', { title, filters: [{ name: title, extensions: ext }] })
    if (f) set({ [key]: f })
  }
  const busy = !!download && !download.error
  const pathField = (label: string, hint: string, key: 'whisperServer' | 'whisperModel' | 'ttsModel' | 'ttsVocoder', ext: string[], found: string | null) => (
    <Field label={label} hint={`${hint} In use: ${shortPath(found)}`}>
      <div className="flex gap-1.5">
        <PathInput value={voice[key]} placeholder="Downloaded one" onCommit={(v) => set({ [key]: v })} />
        <IconButton label="Browse" onClick={() => void pickFile(label, ext, key)}>
          <FolderSearch size={15} />
        </IconButton>
      </div>
    </Field>
  )
  return (
    <>
      <div className="text-[13px] font-medium">Dictation (whisper.cpp)</div>
      <p className="-mt-2 text-xs text-muted">
        The microphone button in the chat box (or Ctrl+Shift+Space) records until you click it again; whisper.cpp then writes the words into the box. Audio stays on this PC.
      </p>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" disabled={busy} onClick={() => void get({ kind: 'whisper-build', gpu: false })}>
          <Download size={14} /> Get whisper.cpp (CPU)
        </Button>
        <Button size="sm" disabled={busy} onClick={() => void get({ kind: 'whisper-build', gpu: true })}>
          <Download size={14} /> Get whisper.cpp (CUDA)
        </Button>
        <Select aria-label="Speech model to download" className="w-72" value={pickModel} onChange={(e) => setPickModel(e.target.value)}>
          {WHISPER_MODELS.map((m) => (
            <option key={m.file} value={m.file}>
              {m.label}
            </option>
          ))}
        </Select>
        <Button size="sm" disabled={busy} onClick={() => void get({ kind: 'whisper-model', file: pickModel })}>
          <Download size={14} /> Get speech model
        </Button>
      </div>
      {pathField('whisper-server', 'Optional: your own build.', 'whisperServer', ['exe'], status?.whisperServer ?? null)}
      {pathField('Speech model', 'Optional: a whisper.cpp ggml .bin file.', 'whisperModel', ['bin'], status?.whisperModel ?? null)}
      <div className="grid grid-cols-2 gap-3">
        <Field label="Language">
          <Select value={voice.language} onChange={(e) => set({ language: e.target.value })}>
            {LANGUAGES.map(([id, name]) => (
              <option key={id} value={id}>
                {name}
              </option>
            ))}
          </Select>
        </Field>
        <Field inline label="Use the GPU" hint="Off: the CPU only, so the chat model keeps the GPUs (base and small are fast enough on the CPU).">
          <Switch checked={voice.whisperGpu} onCheckedChange={(v) => set({ whisperGpu: v })} />
        </Field>
      </div>

      <div className="pt-2 text-[13px] font-medium">Read-aloud (llama.cpp llama-tts, OuteTTS)</div>
      <p className="-mt-2 text-xs text-muted">
        The speaker button under a reply reads it aloud. It uses llama-tts from your llama.cpp build ({status?.ttsTool ? 'found' : 'not found: build the llama-tts target'}) with the OuteTTS and
        WavTokenizer models, on the GPU by default.
      </p>
      <div>
        <Button size="sm" disabled={busy} onClick={() => void get({ kind: 'tts' })}>
          <Download size={14} /> Get read-aloud models (670 MB)
        </Button>
      </div>
      {pathField('OuteTTS model', 'Optional: an OuteTTS 0.2 or 0.3 GGUF.', 'ttsModel', ['gguf'], status?.ttsModel ?? null)}
      {pathField('WavTokenizer', 'Optional: the WavTokenizer GGUF.', 'ttsVocoder', ['gguf'], status?.ttsVocoder ?? null)}
      <div className="grid grid-cols-2 gap-3">
        <Field label="GPU layers" hint="0 = CPU only (slow)">
          <NumberInput value={voice.ttsGpuLayers} min={0} max={999} onChange={(v) => set({ ttsGpuLayers: v ?? 0 })} />
        </Field>
        <Field inline label="Read new replies aloud">
          <Switch checked={voice.autoRead} onCheckedChange={(v) => set({ autoRead: v })} />
        </Field>
      </div>

      {download && (
        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs">
            <span className={download.error ? 'text-danger' : 'text-muted'}>
              {download.error ? `${download.what}: ${download.error}` : `Downloading ${download.what}: ${formatBytes(download.done)}${download.total ? ` of ${formatBytes(download.total)}` : ''}`}
            </span>
            {!download.error && (
              <IconButton size="sm" label="Stop the download" onClick={() => void invoke('voice:cancelGet')}>
                <X size={13} />
              </IconButton>
            )}
          </div>
          {!download.error && download.total ? <ProgressBar value={download.done / download.total} /> : null}
        </div>
      )}
      {error && !download?.error && <div className="text-xs text-danger">{error}</div>}
    </>
  )
}
