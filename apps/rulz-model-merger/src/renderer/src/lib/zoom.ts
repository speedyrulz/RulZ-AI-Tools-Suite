// "Zoom in": why the button or Start is off, and what the dialog says.
import type { GridCellRef, GridJob } from '@shared/grid'
import { axisLabel, gridCellPrompt, gridCellSeed, gridPageCount, gridRowKind, gridRowParts, gridYLabel } from '@shared/grid'
import { zoomFilesProblem, zoomRequest, type Zoom } from '@shared/zoom'
import { axisLabelShort, axisYLabelShort, promptHeader } from './grid'

export const ZOOM_RUNNING = 'A sweep is running. Wait for it to finish or cancel it first.'
export const ZOOM_PICK = 'Pick exactly one cell (A/B button or Ctrl+click)'
export const ZOOM_NO_IMAGE = 'This cell has no image yet.'
export const ZOOM_CHANGED_TEXT = 'Some models, LoRAs or input files were changed or saved again since that sweep, so the new images can differ for that reason too.'
export const ZOOM_ANEW_TEXT = 'All images are made anew. The old sweep stays as it is.'
export const ZOOM_ONE_CARD_TEXT = 'The old sweep ran on two cards. The new one runs on one card.'

const running = (grids: GridJob[]): boolean => grids.some((g) => g.status === 'running')

/** Why Zoom in is off, or null. `picks` follows the rule of Save this mix; `noImage`: the full size view of a cell without one. */
export function zoomOffReason(grids: GridJob[], job: GridJob, picks: GridCellRef[], noImage = false): string | null {
  const files = zoomFilesProblem(job.request.axis.kind)
  if (files) return files
  if (running(grids)) return ZOOM_RUNNING
  if (picks.length !== 1) return ZOOM_PICK
  if (noImage) return ZOOM_NO_IMAGE
  return zoomRequest(job.request, picks[0]).problem
}

/** Why Start of the dialog is off, or null. */
export function zoomStartReason(s: { grids: GridJob[]; zoom: Zoom; starting: boolean; busy: boolean }): string | null {
  if (s.starting || s.busy) return 'Starting.'
  if (running(s.grids)) return ZOOM_RUNNING
  return s.zoom.problem
}

/** "Ratio 0.5", or "Ratio 0.5 and my_lora strength 1". */
export function zoomPickedText(job: GridJob, cell: GridCellRef): string {
  const { axis, axisY, recipe } = job.request
  const x = axisLabel(axis, recipe, axis.values[cell.col])
  if (!axisY) return x
  return `${x} and ${gridYLabel(job.request, gridRowParts(job.request, cell.row).yi)}`
}

/** The values of the new sweep, one line per setting. */
export function zoomValueLines(job: GridJob, zoom: Zoom): Array<{ name: string; text: string; kept: boolean }> {
  if (zoom.problem !== null) return []
  const { request, changes } = zoom
  const lines = [{ name: axisLabelShort(job), text: request.axis.values.join(', '), kept: false }]
  const y = axisYLabelShort(job)
  if (y && request.axisY) lines.push({ name: y, text: request.axisY.values.join(', '), kept: !changes.valuesY })
  return lines
}

/** The tick for all prompts or seeds, or null when the sweep has one. */
export function zoomRowsLabel(job: GridJob): string | null {
  const n = gridPageCount(job.request)
  return n > 1 ? `All ${n} ${gridRowKind(job.request)}, not only the picked one` : null
}

/** "Prompt: a cat" or "Seed: 42" of the picked cell. */
export function zoomRowText(job: GridJob, cell: GridCellRef): string {
  const req = job.request
  return gridRowKind(req) === 'seeds' ? `Seed: ${gridCellSeed(req, cell.row)}` : `Prompt: ${promptHeader(gridCellPrompt(req, cell.row), 80)}`
}
