import { AlertTriangle, CheckCircle2, FolderSearch, Minimize2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { isLocalModel } from '@shared/cloud'
import {
  checkQuantizeJob,
  cleanBaseName,
  estimateQuantBytes,
  isLowBitSource,
  quantBaseName,
  QUANT_TYPES,
  sourceBpw,
  TENSOR_TYPES,
  type ConvertType,
  type ImatrixChoice,
  type QuantizeJob,
  type QuantizeProgress,
  type QuantizeToolsStatus,
  type TensorType
} from '@shared/quantize'
import { appendCapped } from '../../lib/auditHelpers'
import { errorMessage, invoke, on } from '../../lib/api'
import { formatBytes } from '../../lib/format'
import { useModels } from '../../stores/models'
import { Button, Dialog, Field, IconButton, Input, NumberInput, ProgressBar, Select } from '../ui'

const STEP_LABEL = { convert: 'Converting the Hugging Face folder', imatrix: 'Making the importance matrix', quantize: 'Quantizing' } as const

/** Makes smaller GGUF files from a model of the library or a Hugging Face folder (0.79.0). */
export function QuantizeDialog({ open, modelId, onClose }: { open: boolean; modelId: string | null; onClose: () => void }) {
  const models = useModels((s) => s.models)
  const local = useMemo(() => models.filter((m) => isLocalModel(m) && !m.error), [models])
  const [status, setStatus] = useState<QuantizeToolsStatus | null>(null)
  const [kind, setKind] = useState<'gguf' | 'hf'>('gguf')
  const [sourceId, setSourceId] = useState('')
  const [hfFolder, setHfFolder] = useState('')
  const [convertType, setConvertType] = useState<ConvertType>('bf16')
  const [keepConverted, setKeepConverted] = useState(true)
  const [types, setTypes] = useState<string[]>(['Q4_K_M'])
  const [imKind, setImKind] = useState<ImatrixChoice['kind']>('none')
  const [imFile, setImFile] = useState('')
  const [calibration, setCalibration] = useState('')
  const [gpuLayers, setGpuLayers] = useState<number | null>(null)
  const [chunks, setChunks] = useState<number | null>(null)
  const [outputType, setOutputType] = useState<TensorType>('')
  const [embeddingType, setEmbeddingType] = useState<TensorType>('')
  const [outFolder, setOutFolder] = useState('')
  const [baseName, setBaseName] = useState('')
  const [threads, setThreads] = useState<number | null>(null)
  const [progress, setProgress] = useState<QuantizeProgress | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [lines, setLines] = useState<string[]>([])
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    setError(null)
    let alive = true
    invoke('quantize:status').then(
      (s) => alive && setStatus(s),
      (e) => alive && setStatus({ quantize: null, imatrix: null, converter: null, python: null, error: errorMessage(e) })
    )
    invoke('quantize:active').then((p) => alive && p && setProgress(p), () => undefined)
    if (modelId) {
      setKind('gguf')
      setSourceId(modelId)
    }
    return () => {
      alive = false
    }
  }, [open, modelId])

  useEffect(() => on('quantize:progress', setProgress), [])
  useEffect(() => on('quantize:log', (line) => setLines((l) => appendCapped(l, line, 2000))), [])
  useEffect(() => {
    const el = logRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [lines])

  const source = local.find((m) => m.id === sourceId) ?? null
  const bits = kind === 'gguf' ? sourceBpw(source?.info?.quantization) : 16
  const suggestedName = kind === 'gguf' ? (source ? quantBaseName(source.path) : '') : cleanBaseName(hfFolder.split(/[\\/]/).pop() ?? '')
  const running = progress?.state === 'running'
  const imatrix: ImatrixChoice =
    imKind === 'file' ? { kind: 'file', path: imFile.trim() } : imKind === 'make' ? { kind: 'make', calibration: calibration.trim(), gpuLayers, chunks } : { kind: 'none' }
  const job: QuantizeJob = {
    source: kind === 'gguf' ? { kind: 'gguf', modelId: sourceId } : { kind: 'hf', folder: hfFolder.trim(), convertType, keepConverted },
    types,
    imatrix,
    outputTensorType: outputType,
    embeddingType,
    outFolder: outFolder.trim(),
    baseName: baseName.trim(),
    threads
  }
  const problem = checkQuantizeJob(job)
  const toolsMissing = !status?.quantize || (kind === 'hf' && (!status.converter || !status.python)) || (imKind === 'make' && !status.imatrix)

  const start = async (): Promise<void> => {
    setError(null)
    setLines([])
    try {
      const r = await invoke('quantize:start', job)
      if (!r.ok) setError(r.error)
    } catch (e) {
      setError(errorMessage(e))
    }
  }
  const toggle = (id: string): void => setTypes((t) => (t.includes(id) ? t.filter((x) => x !== id) : [...t, id]))
  const pickFolder = async (title: string, set: (v: string) => void, current: string): Promise<void> => {
    const dir = await invoke('dialog:pickFolder', { title, defaultPath: current || undefined })
    if (dir) set(dir)
  }
  const pickFile = async (title: string, set: (v: string) => void, filters: { name: string; extensions: string[] }[]): Promise<void> => {
    const f = await invoke('dialog:pickFile', { title, filters })
    if (f) set(f)
  }
  const sourceBytes = kind === 'gguf' ? (source?.sizeBytes ?? 0) : 0

  return (
    <Dialog
      open={open}
      onOpenChange={(o) => !o && onClose()}
      title="Quantize a model"
      description="Makes smaller GGUF files with llama.cpp's llama-quantize, from a full-precision model of your library or a Hugging Face folder. It runs on the CPU and keeps going if you close this window."
      className="w-[min(760px,calc(100vw-32px))]"
      footer={
        <>
          {running ? (
            <Button variant="ghost" onClick={() => void invoke('quantize:stop')}>
              Stop
            </Button>
          ) : (
            <Button variant="ghost" onClick={onClose}>
              Close
            </Button>
          )}
          <Button variant="primary" disabled={running || !!problem || toolsMissing} title={problem ?? undefined} onClick={() => void start()}>
            <Minimize2 size={16} /> {running ? 'Quantizing…' : `Make ${types.length} file${types.length === 1 ? '' : 's'}`}
          </Button>
        </>
      }
    >
      <div className="max-h-[70vh] space-y-4 overflow-y-auto px-5 py-4">
        {status?.error && (
          <div className="flex items-start gap-2 rounded-md border border-danger/40 bg-danger/10 p-2 text-xs text-danger">
            <AlertTriangle size={14} className="mt-px shrink-0" />
            <span>{status.error}</span>
          </div>
        )}
        <Field label="Start from">
          <Select value={kind} disabled={running} onChange={(e) => setKind(e.target.value as 'gguf' | 'hf')}>
            <option value="gguf">A model in my library (F16, BF16, F32 or Q8_0 is best)</option>
            <option value="hf">A Hugging Face model folder (safetensors)</option>
          </Select>
        </Field>
        {kind === 'gguf' ? (
          <Field
            label="Model"
            hint={source && isLowBitSource(source.info?.quantization) ? `This model is already ${source.info?.quantization}: quantizing it again loses more than starting from F16 or BF16.` : undefined}
          >
            <Select value={sourceId} disabled={running} onChange={(e) => setSourceId(e.target.value)}>
              <option value="">Choose a model</option>
              {local.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.info?.quantization ?? '?'}, {formatBytes(m.sizeBytes)})
                </option>
              ))}
            </Select>
          </Field>
        ) : (
          <>
            {status && (!status.converter || !status.python) && (
              <p className="text-xs text-warn">
                {!status.converter ? 'convert_hf_to_gguf.py was not found in the llama.cpp folder of your engine. ' : ''}
                {!status.python ? 'Python 3.8 or newer was not found. ' : ''}
                Both are needed to convert a Hugging Face folder (with llama.cpp&apos;s requirements installed: pip install -r requirements.txt).
              </p>
            )}
            <Field label="Hugging Face model folder" hint="Has config.json and the .safetensors files">
              <div className="flex gap-1.5">
                <Input value={hfFolder} disabled={running} placeholder="Folder" onChange={(e) => setHfFolder(e.target.value)} />
                <IconButton label="Browse" disabled={running} onClick={() => void pickFolder('Choose the Hugging Face model folder', setHfFolder, hfFolder)}>
                  <FolderSearch size={15} />
                </IconButton>
              </div>
            </Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Convert to" hint="Before quantizing">
                <Select value={convertType} disabled={running} onChange={(e) => setConvertType(e.target.value as ConvertType)}>
                  <option value="bf16">BF16</option>
                  <option value="f16">F16</option>
                  <option value="f32">F32</option>
                </Select>
              </Field>
              <Field label="Keep the converted model">
                <Select value={keepConverted ? 'yes' : 'no'} disabled={running} onChange={(e) => setKeepConverted(e.target.value === 'yes')}>
                  <option value="yes">Yes, add it to the library</option>
                  <option value="no">No, delete it at the end</option>
                </Select>
              </Field>
            </div>
          </>
        )}

        <Field label="Types to make" hint="One file each. Sizes are rough.">
          <div className="grid grid-cols-2 gap-x-4 gap-y-1">
            {QUANT_TYPES.map((t) => {
              const size = estimateQuantBytes(sourceBytes, bits, t.id)
              return (
                <label key={t.id} className="flex items-baseline gap-2 text-[13px]">
                  <input type="checkbox" checked={types.includes(t.id)} disabled={running} onChange={() => toggle(t.id)} />
                  <span className="w-16 font-mono">{t.id}</span>
                  <span className="truncate text-xs text-muted">
                    {t.note}
                    {size ? ` · ~${formatBytes(size)}` : ''}
                    {t.needsImatrix ? ' · needs a matrix' : ''}
                  </span>
                </label>
              )
            })}
          </div>
        </Field>

        <Field label="Importance matrix" hint="Tells llama-quantize which weights matter most; makes 4-bit and smaller types noticeably better.">
          <Select value={imKind} disabled={running} onChange={(e) => setImKind(e.target.value as ImatrixChoice['kind'])}>
            <option value="none">None</option>
            <option value="file">Use a file I have (.gguf or .dat)</option>
            <option value="make">Make one from a text file (runs the model)</option>
          </Select>
        </Field>
        {imKind === 'file' && (
          <div className="flex gap-1.5">
            <Input value={imFile} disabled={running} placeholder="imatrix file" onChange={(e) => setImFile(e.target.value)} />
            <IconButton label="Browse" disabled={running} onClick={() => void pickFile('Choose the importance matrix', setImFile, [{ name: 'Importance matrix', extensions: ['gguf', 'dat', 'imatrix'] }])}>
              <FolderSearch size={15} />
            </IconButton>
          </div>
        )}
        {imKind === 'make' && (
          <>
            {status && !status.imatrix && <p className="text-xs text-warn">llama-imatrix was not found next to llama-server (build the llama-imatrix target too).</p>}
            <Field label="Calibration text" hint="A plain text file of the kind of writing you will use the model for (a few hundred KB is plenty).">
              <div className="flex gap-1.5">
                <Input value={calibration} disabled={running} placeholder="calibration.txt" onChange={(e) => setCalibration(e.target.value)} />
                <IconButton label="Browse" disabled={running} onClick={() => void pickFile('Choose the calibration text', setCalibration, [{ name: 'Text', extensions: ['txt', 'md'] }])}>
                  <FolderSearch size={15} />
                </IconButton>
              </div>
            </Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="GPU layers" hint="Empty = llama-imatrix's default; 0 = CPU only (slow). Uses your GPUs otherwise.">
                <NumberInput value={gpuLayers} min={0} max={999} placeholder="Default" disabled={running} onChange={setGpuLayers} />
              </Field>
              <Field label="Chunks" hint="Empty = the whole file">
                <NumberInput value={chunks} min={1} max={100000} placeholder="All" disabled={running} onChange={setChunks} />
              </Field>
            </div>
          </>
        )}

        <details className="text-[13px]">
          <summary className="cursor-pointer text-muted">More options</summary>
          <div className="mt-3 grid grid-cols-2 gap-3">
            <Field label="File name" hint={`Files are named <name>-<TYPE>.gguf${suggestedName ? `; default ${suggestedName}` : ''}`}>
              <Input value={baseName} disabled={running} placeholder={suggestedName || 'name'} onChange={(e) => setBaseName(e.target.value)} />
            </Field>
            <Field label="Folder" hint={kind === 'gguf' ? 'Default: next to the source' : 'Default: the models folder'}>
              <div className="flex gap-1.5">
                <Input value={outFolder} disabled={running} placeholder="Default" onChange={(e) => setOutFolder(e.target.value)} />
                <IconButton label="Browse" disabled={running} onClick={() => void pickFolder('Choose where the files go', setOutFolder, outFolder)}>
                  <FolderSearch size={15} />
                </IconButton>
              </div>
            </Field>
            <Field label="Output tensor type" hint="output.weight; Q8_0 keeps more quality for little size">
              <Select value={outputType} disabled={running} onChange={(e) => setOutputType(e.target.value as TensorType)}>
                {TENSOR_TYPES.map((t) => (
                  <option key={t} value={t}>
                    {t ? t.toUpperCase() : 'Default'}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Token embedding type">
              <Select value={embeddingType} disabled={running} onChange={(e) => setEmbeddingType(e.target.value as TensorType)}>
                {TENSOR_TYPES.map((t) => (
                  <option key={t} value={t}>
                    {t ? t.toUpperCase() : 'Default'}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="CPU threads" hint="Empty = all cores">
              <NumberInput value={threads} min={1} max={512} placeholder="All" disabled={running} onChange={setThreads} />
            </Field>
          </div>
        </details>

        {problem && !running && <p className="text-xs text-muted">{problem}</p>}
        {error && (
          <div className="flex items-start gap-2 text-xs text-danger">
            <AlertTriangle size={14} className="mt-px shrink-0" />
            <span>{error}</span>
          </div>
        )}
        {progress && (
          <div className="space-y-1.5">
            <div className="flex items-baseline justify-between text-[13px]">
              <span>
                {progress.state === 'running'
                  ? `${STEP_LABEL[progress.step]}${progress.type ? ` ${progress.type}` : ''} (step ${progress.index + 1} of ${progress.total})`
                  : progress.state === 'done'
                    ? 'Done'
                    : progress.state === 'cancelled'
                      ? 'Stopped'
                      : 'Failed'}
              </span>
              {progress.state === 'running' && progress.fraction !== null && <span className="text-xs text-muted">{Math.round(progress.fraction * 100)}%</span>}
            </div>
            <ProgressBar value={progress.state === 'done' ? 1 : (progress.index + (progress.fraction ?? 0)) / Math.max(1, progress.total)} tone={progress.state === 'failed' ? 'danger' : 'accent'} />
            {progress.error && <p className="text-xs text-danger">{progress.error}</p>}
            {progress.outputs.length > 0 && (
              <div className="space-y-0.5 text-xs text-ok">
                {progress.outputs.map((p) => (
                  <div key={p} className="flex items-center gap-1.5 break-all">
                    <CheckCircle2 size={13} className="shrink-0" /> {p.split(/[\\/]/).pop()}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
        {lines.length > 0 && (
          <div ref={logRef} role="log" aria-label="Quantize output" className="h-40 overflow-auto rounded-md border border-border bg-code px-3 py-2 font-mono text-[11.5px] leading-relaxed whitespace-pre text-muted">
            {lines.map((l, i) => (
              <div key={i} className={/error|failed/i.test(l) ? 'text-danger' : /warn|note:/i.test(l) ? 'text-warn' : undefined}>
                {l}
              </div>
            ))}
          </div>
        )}
      </div>
    </Dialog>
  )
}
