// For the tests of the real worker files: bundles them the way the app ships them, and makes small LoRA files.
import { resolve } from 'node:path'
import { buildSync } from 'esbuild'
import { encodeValues, writeSafetensors } from '../src/main/models/tensors'

/** Bundles a worker's source into one CommonJS file. */
export function bundleWorker(source: string, outfile: string): void {
  buildSync({
    entryPoints: [resolve(__dirname, '..', source)],
    outfile,
    bundle: true,
    platform: 'node',
    format: 'cjs',
    alias: { '@shared': resolve(__dirname, '../src/shared') },
    logLevel: 'error'
  })
}

export function randomValues(n: number, seed: number, size = 1): Float64Array {
  let s = seed
  return Float64Array.from({ length: n }, () => {
    s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff
    return size * ((s / 0x7fffffff) * 2 - 1)
  })
}

export interface SmallLora {
  layers: number
  rank: number
  out: number
  in: number
  seed: number
  dtype?: 'BF16' | 'F16' | 'F32'
  /** Changes the down values of a layer before they are stored. */
  edit?: (layer: number, down: Float64Array) => void
}

export async function writeSmallLora(path: string, o: SmallLora): Promise<void> {
  const dtype = o.dtype ?? 'BF16'
  const tensors = []
  for (let l = 0; l < o.layers; l++) {
    const base = `lora_unet_block_${l}`
    const down = randomValues(o.rank * o.in, o.seed + 2 * l)
    o.edit?.(l, down)
    tensors.push(
      { key: `${base}.alpha`, dtype: 'F32', shape: [], data: encodeValues(Float64Array.of(o.rank), 'F32') },
      { key: `${base}.lora_down.weight`, dtype, shape: [o.rank, o.in], data: encodeValues(down, dtype) },
      { key: `${base}.lora_up.weight`, dtype, shape: [o.out, o.rank], data: encodeValues(randomValues(o.out * o.rank, o.seed + 2 * l + 1, 0.05), dtype) }
    )
  }
  await writeSafetensors(path, tensors, {})
}
