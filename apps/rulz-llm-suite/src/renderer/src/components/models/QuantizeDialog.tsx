import { AlertTriangle, CheckCircle2, FolderSearch, Minimize2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { isLlamaModel } from '@shared/basalt'
import {
  DEFAULT_MEASURE_CHUNKS,
  formatKld,
  formatKldWithUncertainty,
  LARGEST_COMMON_VOCAB,
  MEASURE_CHUNK_CHOICES,
  MEASURE_CTX,
  measureBaseBytes,
  sameFilePath,
  SMALL_COMMON_VOCAB,
  withUncertainty
} from '@shared/quality'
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

const STEP_LABEL = {
  convert: 'Converting the Hugging Face folder',
  imatrix: 'Making the importance matrix',
  quantize: 'Quantizing',
  measureBase: 'Measuring quality: running the source',
  measure: 'Measuring quality of'
} as const

/** Makes smaller GGUF files from a model of the library or a Hugging Face folder (0.79.0). */
export function QuantizeDialog({ open, modelId, onClose }: { open: boolean; modelId: string | null; onClose: () => void }) {
  const models = useModels((s) => s.models)
  const local = useMemo(() => models.filter((m) => isLlamaModel(m) && !m.error), [models])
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
  const [measureOn, setMeasureOn] = useState(false)
  const [measureText, setMeasureText] = useState('')
  const [measureChunks, setMeasureChunks] = useState<number>(DEFAULT_MEASURE_CHUNKS)
  const [measureGpuLayers, setMeasureGpuLayers] = useState<number | null>(null)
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
      (e) => alive && setStatus({ quantize: null, imatrix: null, perplexity: null, converter: null, python: null, error: errorMessage(e) })
    )
    // The last job, also a finished one: its files and quality numbers are shown again when the dialog is reopened.
    invoke('quantize:last').then((p) => alive && p && setProgress(p), () => undefined)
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
  // Only with llama-perplexity there: without it the option is greyed out and the job is the same as before.
  const measuring = measureOn && !!status?.perplexity
  const job: QuantizeJob = {
    source: kind === 'gguf' ? { kind: 'gguf', modelId: sourceId } : { kind: 'hf', folder: hfFolder.trim(), convertType, keepConverted },
    types,
    imatrix,
    outputTensorType: outputType,
    embeddingType,
    outFolder: outFolder.trim(),
    baseName: baseName.trim(),
    threads,
    measure: measuring ? { text: measureText.trim(), chunks: measureChunks, gpuLayers: measureGpuLayers } : null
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
  // The temporary file of the quality measurement: exact when the source states its vocabulary size.
  const vocab = kind === 'gguf' ? source?.info?.vocabSize : undefined
  const measured = progress?.measure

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
            <Minimize2 size={16} /> {running ? (progress?.step === 'measureBase' || progress?.step === 'measure' ? 'Measuring…' : 'Quantizing…') : `Make ${types.length} file${types.length === 1 ? '' : 's'}`}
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

        <Field label="Measure quality" hint="Compares each new file with the source on a text, after the files are written.">
          <Select value={measuring ? 'yes' : 'no'} disabled={running || !status?.perplexity} onChange={(e) => setMeasureOn(e.target.value === 'yes')}>
            <option value="no">No</option>
            <option value="yes">Yes, with llama-perplexity (runs the source and each new file)</option>
          </Select>
        </Field>
        {status && !status.perplexity && <p className="text-xs text-muted">llama-perplexity was not found next to llama-server (build the llama-perplexity target too), so quality cannot be measured.</p>}
        {measuring && (
          <>
            <Field label="Text to measure on" hint="Ordinary prose, not the calibration text; the wikitext-2 test file (wiki.test.raw) is the usual choice.">
              <div className="flex gap-1.5">
                <Input value={measureText} disabled={running} placeholder="wiki.test.raw" onChange={(e) => setMeasureText(e.target.value)} />
                <IconButton label="Browse" disabled={running} onClick={() => void pickFile('Choose the text to measure quality on', setMeasureText, [{ name: 'Text', extensions: ['txt', 'md', 'raw'] }])}>
                  <FolderSearch size={15} />
                </IconButton>
              </div>
            </Field>
            {imKind === 'make' && sameFilePath(measureText, calibration) && (
              <p className="text-xs text-warn">This is the calibration text of the importance matrix: measuring on the text the files were tuned with flatters the result. Choose another text.</p>
            )}
            <div className="grid grid-cols-2 gap-3">
              <Field label="How much text" hint="More is slower and more exact; a shorter text uses what it has.">
                <Select value={String(measureChunks)} disabled={running} onChange={(e) => setMeasureChunks(Number(e.target.value))}>
                  {MEASURE_CHUNK_CHOICES.map((c) => (
                    <option key={c} value={c}>
                      {c} chunks of {MEASURE_CTX} tokens (about {(Math.round((c * MEASURE_CTX * 0.75) / 1000) * 1000).toLocaleString('en-US')} words)
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="GPU layers" hint="Empty = llama-perplexity's default; 0 = CPU only (slow). Uses your GPUs otherwise.">
                <NumberInput value={measureGpuLayers} min={0} max={999} placeholder="Default" disabled={running} onChange={setMeasureGpuLayers} />
              </Field>
            </div>
            <p className="text-xs text-muted">
              {vocab
                ? `Writes a temporary file of about ${formatBytes(measureBaseBytes(vocab, measureChunks))} next to the new files and deletes it at the end; that much free space is needed on top of the files.`
                : `Writes a temporary file next to the new files and deletes it at the end. Its size follows the model's vocabulary, which is not known here: from about ${formatBytes(measureBaseBytes(SMALL_COMMON_VOCAB, measureChunks))} (${SMALL_COMMON_VOCAB.toLocaleString('en-US')} tokens) to ${formatBytes(measureBaseBytes(LARGEST_COMMON_VOCAB, measureChunks))} (${LARGEST_COMMON_VOCAB.toLocaleString('en-US')} tokens). Free space for the largest is needed on top of the files.`}{' '}
              The model runs once for the source and once for each new file, so it needs the memory and time of loading each of them.
            </p>
            {kind === 'gguf' && source && isLowBitSource(source.info?.quantization) && (
              <p className="text-xs text-warn">
                The numbers will compare each new file with {source.name} ({source.info?.quantization}), not with the original full-precision model.
              </p>
            )}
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
                    ? measured?.state === 'failed'
                      ? 'Files done; the quality measurement failed'
                      : measured?.state === 'cancelled'
                        ? 'Files done; the quality measurement was stopped'
                        : 'Done'
                    : progress.state === 'cancelled'
                      ? 'Stopped'
                      : 'Failed'}
              </span>
              {progress.state === 'running' && progress.fraction !== null && <span className="text-xs text-muted">{Math.round(progress.fraction * 100)}%</span>}
            </div>
            <ProgressBar value={progress.state === 'done' ? 1 : (progress.index + (progress.fraction ?? 0)) / Math.max(1, progress.total)} tone={progress.state === 'failed' ? 'danger' : 'accent'} />
            {progress.error && <p className="text-xs text-danger">{progress.error}</p>}
            {measured?.state === 'failed' && <p className="text-xs text-danger">Quality was not measured{measured.results.length ? ' for every file' : ''}: {measured.error} The files themselves are complete.</p>}
            {measured?.state === 'cancelled' && <p className="text-xs text-muted">The quality measurement was stopped{measured.results.length ? ' before every file was measured' : ''}. The files themselves are complete.</p>}
            {progress.outputs.length > 0 && (
              <div className="space-y-0.5 text-xs text-ok">
                {progress.outputs.map((p) => (
                  <div key={p} className="flex items-center gap-1.5 break-all">
                    <CheckCircle2 size={13} className="shrink-0" /> {p.split(/[\\/]/).pop()}
                  </div>
                ))}
              </div>
            )}
            {measured && measured.results.length > 0 && (
              <div className="space-y-1.5 pt-1">
                <table className="w-full border-separate border-spacing-0 text-xs">
                  <thead className="text-left text-faint">
                    <tr>
                      <th className="border-b border-border py-1.5 font-medium">File</th>
                      <th className="border-b border-border py-1.5 pl-2 text-right font-medium">Size</th>
                      <th className="border-b border-border py-1.5 pl-2 text-right font-medium">KLD</th>
                      <th className="border-b border-border py-1.5 pl-2 text-right font-medium">Same top token</th>
                      <th className="border-b border-border py-1.5 pl-2 text-right font-medium">Perplexity ratio</th>
                      <th className="border-b border-border py-1.5 pl-2 text-right font-medium">99.9% KLD</th>
                    </tr>
                  </thead>
                  <tbody>
                    {measured.results.map((r) => (
                      <tr key={r.path}>
                        <td className="border-b border-border py-1.5 break-all">{r.path.split(/[\\/]/).pop()}</td>
                        <td className="border-b border-border py-1.5 pl-2 text-right whitespace-nowrap text-muted tabular-nums">{formatBytes(r.sizeBytes)}</td>
                        <td className="border-b border-border py-1.5 pl-2 text-right whitespace-nowrap tabular-nums">{formatKldWithUncertainty(r.numbers)}</td>
                        <td className="border-b border-border py-1.5 pl-2 text-right whitespace-nowrap tabular-nums">{withUncertainty(r.numbers.sameTopPercent, r.numbers.sameTopUncertainty, 1)}%</td>
                        <td className="border-b border-border py-1.5 pl-2 text-right whitespace-nowrap tabular-nums">{withUncertainty(r.numbers.pplRatio, r.numbers.pplRatioUncertainty, 3)}</td>
                        <td className="border-b border-border py-1.5 pl-2 text-right whitespace-nowrap tabular-nums">{r.numbers.kld999 === undefined ? '—' : formatKld(r.numbers.kld999)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="text-xs text-muted">
                  Lower KLD means the file&apos;s predictions are closer to the source&apos;s (0 = identical); 99.9% KLD is the same for its worst tokens. Same top token is how often the file picks the same
                  most likely next token as the source. Perplexity ratio is the file&apos;s perplexity divided by the source&apos;s (1 = the same). Measured against {measured.results[0].referenceName}
                  {isLowBitSource(measured.results[0].referenceQuantization) ? ` (itself ${measured.results[0].referenceQuantization}, not the original model)` : ''}
                  {measured.results[0].numbers.chunks ? ` on ${measured.results[0].numbers.chunks} chunks of ${measured.results[0].textName}` : ''}.
                </p>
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
