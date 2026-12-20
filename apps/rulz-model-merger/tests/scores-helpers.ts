// Shared set-up of the scoring tests: a grid folder on disk with its cells, grid.json and template.json.
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { gridRowCount, type GridAxis, type GridCell, type GridJob, type GridRecord, type GridRequest } from '@shared/grid'
import { DEFAULT_RECIPE } from '@shared/merge'

export const ratioAxis = (values: number[] = [0.2, 0.5, 0.8]): GridAxis => ({ kind: 'ratio', loraIndex: null, values })
export const multAxis = (values: number[] = [0.5, 1]): GridAxis => ({ kind: 'multiplier', loraIndex: null, values })

export interface MadeGrid {
  job: GridJob
  dir: string
}

export async function makeGrid(
  gridsDir: string,
  id: string,
  over: { axis?: GridAxis; axisY?: GridAxis; prompts?: string[]; seeds?: number[]; skip?: Array<[number, number]>; mode?: 'weighted' | 'addDifference'; kind?: 'diffusion' | 'checkpoint' } = {}
): Promise<MadeGrid> {
  const axis = over.axis ?? ratioAxis()
  const request: GridRequest = {
    recipe: { ...DEFAULT_RECIPE, kind: over.kind ?? 'diffusion', mode: over.mode ?? 'weighted', a: 'a.safetensors', b: 'b.safetensors', weightDtype: 'fp8_e4m3fn' },
    axis,
    ...(over.axisY ? { axisY: over.axisY } : {}),
    ...(over.seeds ? { rowKind: 'seeds' as const, seeds: over.seeds } : {}),
    prompts: over.prompts ?? ['one', 'two'],
    seed: 5,
    templatePath: 'C:/t/tpl.json'
  }
  const dir = join(gridsDir, id)
  await mkdir(dir, { recursive: true })
  const skip = new Set((over.skip ?? []).map(([c, r]) => `${c}/${r}`))
  const cells: GridCell[] = []
  for (let row = 0; row < gridRowCount(request); row++) {
    for (let col = 0; col < axis.values.length; col++) {
      const missing = skip.has(`${col}/${row}`)
      const file = `c${col}-r${row}.png`
      if (!missing) await writeFile(join(dir, file), `PNG-${col}-${row}`)
      cells.push({ col, row, status: missing ? 'error' : 'done', file: missing ? null : file, error: missing ? 'failed' : null, seconds: 1 })
    }
  }
  const job: GridJob = {
    id,
    request,
    templateName: 'tpl.json',
    status: 'done',
    serverUrl: 'http://127.0.0.1:8188',
    own: true,
    createdAt: 1_000_000,
    finishedAt: 1_000_500,
    cells,
    progress: null,
    error: null
  }
  const record: GridRecord = { app: 'RulZ Model Merger', appVersion: '1.0.0', serverVersion: '0.46', job }
  await writeFile(join(dir, 'grid.json'), `${JSON.stringify(record, null, 2)}\n`)
  await writeFile(join(dir, 'template.json'), JSON.stringify({ '1': { class_type: 'UNETLoader', inputs: {} }, '9': { class_type: 'PreviewImage', inputs: {} } }))
  return { job, dir }
}
