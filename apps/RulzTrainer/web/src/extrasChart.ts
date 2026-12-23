// The charts of the Compare extras: the experiment's dots and intervals (one axis, arms named on it, each arm in its
// slot colour --chart-N, thin marks, a recessive grid, a tooltip per mark) and the scoring's score by step (built on the
// run page's buildOption, so axes, fonts and legend are the same as Compare's).
import type { EChartsCoreOption } from 'echarts/core'
import type { ChartColors } from './chartColors'
import { buildOption } from './chartOptions'
import type { Spec } from './chartsModel'
import { slotLook } from './compareModel'
import { ExpReport, ScoreByStep, ScoreMetric, one, scoreSeries } from './extrasModel'

const esc = (x: string): string => x.replace(/[&<>"']/g, (ch) => `&#${ch.charCodeAt(0)};`)
const truncate = (s: string, n = 18): string => (s.length > n ? `${s.slice(0, n - 1)}...` : s)

/** The height of the dot chart: a band per arm. */
export const expChartHeight = (arms: number): number => Math.max(150, 60 * arms + 52)

export function experimentOption(r: ExpReport, c: ChartColors): EChartsCoreOption {
  const arms = r.rows
  const series: Record<string, unknown>[] = []
  arms.forEach((a, i) => {
    const color = c.chart[i % c.chart.length]
    if (a.ci_low != null && a.ci_high != null) {
      series.push({ type: 'line', name: `${a.arm} interval`, silent: true, animation: false, showSymbol: false, z: 1, data: [[a.ci_low, i], [a.ci_high, i]], lineStyle: { color, width: 2 }, itemStyle: { color } })
    }
    series.push({
      type: 'scatter', name: `${a.arm} runs`, animation: false, z: 2, symbol: 'circle', symbolSize: 7, itemStyle: { color, opacity: 0.85 },
      data: a.points.filter((p) => p.score != null).map((p) => ({ value: [p.score, i], tip: `${p.label}${p.seed != null ? ` (seed ${p.seed})` : ''}: ${one(p.score)}` }))
    })
    if (a.mean != null) {
      series.push({
        type: 'scatter', name: `${a.arm} mean`, animation: false, z: 3, symbol: 'diamond', symbolSize: 13, itemStyle: { color, borderColor: c.panel, borderWidth: 1.5 },
        data: [{ value: [a.mean, i], tip: `${a.arm}: mean ${one(a.mean)}${a.ci_low != null && a.ci_high != null ? `, 95% interval ${one(a.ci_low)} to ${one(a.ci_high)}` : ''}` }]
      })
    }
  })
  const axis = { axisLine: { lineStyle: { color: c.borderStrong } }, axisTick: { show: false }, axisLabel: { color: c.muted, fontSize: c.textSize, fontFamily: c.font } }
  return {
    animation: false,
    grid: { left: 8, right: 16, top: 10, bottom: 24, containLabel: true },
    legend: { show: false },
    tooltip: {
      trigger: 'item', confine: true, backgroundColor: c.panel2, borderColor: c.borderStrong, textStyle: { color: c.text, fontSize: c.textSize, fontFamily: c.font },
      formatter: (p: unknown) => esc(String((p as { data?: { tip?: string } }).data?.tip ?? ''))
    },
    xAxis: { type: 'value', scale: true, ...axis, splitLine: { lineStyle: { color: c.border } } },
    yAxis: { type: 'category', inverse: true, data: arms.map((a) => a.arm), ...axis, axisLabel: { ...axis.axisLabel, color: c.muted, formatter: (v: string) => truncate(v) }, splitLine: { show: false } },
    series
  }
}

export interface ExpTable { head: string[]; rows: string[][] }

/** The numbers behind the dot chart: one row per run (its arm, label, seed, score), then each arm's mean and interval. */
export function experimentTable(r: ExpReport): ExpTable {
  const rows: string[][] = []
  for (const a of r.rows) for (const p of a.points) rows.push([a.arm, p.label, p.seed != null ? String(p.seed) : '-', one(p.score)])
  for (const a of r.rows) rows.push([a.arm, 'mean', '-', `${one(a.mean)}${a.ci_low != null && a.ci_high != null ? ` (${one(a.ci_low)} to ${one(a.ci_high)})` : ''}`])
  return { head: ['Arm', 'Run', 'Seed', 'Score'], rows }
}

export function scoreOption(rows: ScoreByStep[], metric: ScoreMetric, c: ChartColors): EChartsCoreOption {
  const series = scoreSeries(rows, metric)
  const specs: Spec[] = series.filter((s) => s.data.length).map((s) => {
    const look = slotLook(s.index + 1)
    return { name: s.name, data: s.data as [number, number][], tone: 'text', color: c.chart[look.index], dash: look.dash, width: 2, dots: s.data.length <= 40 } as Spec
  })
  return buildOption({ specs, mode: 'step', y: { decimals: 2 }, xFromZero: true }, c)
}
