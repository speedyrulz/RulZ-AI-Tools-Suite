// The Compare charts: several runs in one chart, each in its slot's colour (the guide's --chart-N tokens) and dash
// pattern, its name at the end of its line when the line ends are apart, and a marker at the slider's step. Built on the
// run page's buildOption, so the axes, tooltip and fonts are the same.
import type { EChartsCoreOption } from 'echarts/core'
import type { ChartColors } from './chartColors'
import { buildOption } from './chartOptions'
import type { Spec } from './chartsModel'
import type { KindInfo, RunLine } from './compareLines'
import { slotLook } from './compareModel'

// room at the right for a name at a line's end: NAME_CHARS characters at the caption size (14 px) and the gap before it
const NAME_CHARS = 14
const NAME_ROOM = 136
const SIDE = 12

const truncate = (s: string, n = NAME_CHARS): string => (s.length > n ? `${s.slice(0, n - 1)}...` : s)

export interface LabelBox {
  /** The plot's height and width in pixels (the chart's height less its margins; the width is a conservative guess). */
  plotH: number
  plotW: number
  fontSize: number
  /** The left end of the y axis when it is fixed (0 for the percent charts); else the lowest value drawn. */
  yMin?: number
  /** The right end of the x axis. */
  maxX?: number
}

/** The height of a Compare chart (compare.css: .cp-plot is the same). */
export const CHART_H = 260
const LABEL_BOX: LabelBox = { plotH: CHART_H - 10 - 34, plotW: 260, fontSize: 14 }

/**
 * Which lines may carry their name at their end. The name boxes are compared in pixels (the chart's plot height, the
 * label font size and the text's width): two names whose boxes would overlap are both left off, and the chips are the
 * legend for them.
 */
export function labelFlags(lines: RunLine[], box: LabelBox = LABEL_BOX): boolean[] {
  const ends = lines.map((l) => (l.data.length ? l.data[l.data.length - 1] : null))
  const ys = lines.flatMap((l) => l.data.map((p) => p[1]))
  const xs = lines.flatMap((l) => l.data.map((p) => p[0]))
  if (!ys.length) return ends.map(() => false)
  const lo = box.yMin ?? Math.min(...ys)
  const spanY = (Math.max(...ys) - lo) || 1
  const spanX = (box.maxX ?? Math.max(...xs)) || 1
  const px = (e: number[]) => ({ x: (e[0] / spanX) * box.plotW, y: ((e[1] - lo) / spanY) * box.plotH })
  const height = box.fontSize * 1.4
  const width = (n: number) => Math.min(n, NAME_CHARS) * box.fontSize * 0.62 + 6
  const clash = ends.map(() => false)
  ends.forEach((a, i) => ends.forEach((b, j) => {
    if (j <= i || !a || !b) return
    const pa = px(a)
    const pb = px(b)
    const wa = width(lines[i].name.length)
    const wb = width(lines[j].name.length)
    // the name starts at the end of its line and runs right; the boxes overlap when both axes' spans meet
    const overlapX = pa.x < pb.x + wb && pb.x < pa.x + wa
    const overlapY = Math.abs(pa.y - pb.y) < height
    if (overlapX && overlapY) clash[i] = clash[j] = true
  }))
  return ends.map((e, i) => !!e && !clash[i])
}

export interface CompareChartInput {
  kind: KindInfo
  lines: RunLine[]
  /** The slider's step (the marker). */
  step: number
  /** The right end of every chart's x axis: the largest step of all runs. */
  maxStep: number
}

export function compareSpecs(lines: RunLine[], c: ChartColors): Spec[] {
  return lines.filter((l) => l.data.length).map((l) => {
    const look = slotLook(l.slot)
    return { name: l.name, data: l.data, tone: 'text', color: c.chart[look.index], dash: look.dash, width: 2, dots: l.data.length <= 40, soft: l.soft } as Spec
  })
}

export function compareOption(i: CompareChartInput, c: ChartColors): EChartsCoreOption {
  const drawn = i.lines.filter((l) => l.data.length)
  const specs = compareSpecs(drawn, c)
  const flags = labelFlags(drawn, { ...LABEL_BOX, fontSize: c.textSize, yMin: i.kind.y.min, maxX: Math.max(i.maxStep, 1) })
  const anyLabel = flags.some(Boolean)
  const opt = buildOption({ specs, mode: 'step', y: i.kind.y, xFromZero: true }, c) as Record<string, unknown>
  const series = (opt.series as Record<string, unknown>[]).map((s, n) => ({
    ...s,
    ...(flags[n] ? { endLabel: { show: true, formatter: truncate(drawn[n].name), color: c.muted, fontSize: c.textSize, fontFamily: c.font, distance: 6 } } : {}),
    ...(n === 0 ? { markLine: { silent: true, symbol: 'none', animation: false, label: { show: false }, lineStyle: { color: c.muted, width: 1, type: 'dashed' }, data: [{ xAxis: i.step }] } } : {})
  }))
  return {
    ...opt,
    legend: { show: false },
    grid: { ...(opt.grid as object), top: 10, right: anyLabel ? NAME_ROOM : SIDE },
    xAxis: { ...(opt.xAxis as object), min: 0, max: Math.max(i.maxStep, 1) },
    series
  }
}

export interface TableData {
  names: string[]
  rows: { step: number; cells: string[]; current: boolean }[]
}

const MAX_ROWS = 40

/** The values behind a chart: one row per step (all the runs' steps, thinned to 40), each run's value at or before it. */
export function tableData(lines: RunLine[], step: number, decimals: number): TableData {
  const drawn = lines.filter((l) => l.data.length)
  const all = [...new Set(drawn.flatMap((l) => l.data.map((p) => p[0])))].sort((a, b) => a - b)
  const near = all.filter((s) => s <= step).pop()
  // 39 thinned rows plus the slider's row: never more than MAX_ROWS
  const others = all.filter((s) => s !== near)
  const room = near != null ? MAX_ROWS - 1 : MAX_ROWS
  const stride = Math.max(1, Math.ceil(others.length / room))
  const picked = new Set(others.filter((_, n) => n % stride === 0))
  if (near != null) picked.add(near)
  const steps = [...picked].sort((a, b) => a - b)
  const at = (l: RunLine, s: number): string => {
    let v: number | null = null
    for (const p of l.data) {
      if (p[0] > s) break
      v = p[1]
    }
    return v == null ? '-' : v.toFixed(decimals)
  }
  return {
    names: drawn.map((l) => l.name),
    rows: steps.map((s) => ({ step: s, cells: drawn.map((l) => at(l, s)), current: s === near }))
  }
}
