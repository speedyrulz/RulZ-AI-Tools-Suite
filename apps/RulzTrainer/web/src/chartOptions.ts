// The chart options of the run page, from the series (chartsModel) and the theme's colours. Colours are the guide's
// tokens (read at run time); red (--accent) is never a data line. A run's own lines: --text for the main one, --chart-1
// and --chart-2 for the two beside it (face and body, the smoothed loss), --muted and --faint for the rest; a race's
// configurations keep --text, --warn, --ok and --muted with dash patterns. Text is the caption token's size.
import type { EChartsCoreOption } from 'echarts/core'
import type { ChartColors } from './chartColors'
import type { Dash, Spec, Tone } from './chartsModel'
import { groupInt } from './format'
import { timeText, XMode } from './xaxis'

const axisBase = (c: ChartColors) => ({
  axisLine: { lineStyle: { color: c.borderStrong } },
  axisTick: { show: false },
  axisLabel: { color: c.muted, fontSize: c.textSize, fontFamily: c.font },
  splitLine: { lineStyle: { color: c.border } }
})

const esc = (x: string): string => x.replace(/[&<>"']/g, (ch) => `&#${ch.charCodeAt(0)};`)

/** Decimals so that the labels of a value axis with about `ticks` steps over `range` do not repeat. */
export function decimalsFor(range: number, ticks = 4): number {
  if (!Number.isFinite(range) || range <= 0) return 3
  const step = range / ticks
  return Math.min(6, Math.max(2, Math.ceil(-Math.log10(step)) + 1))
}

const rangeOf = (specs: Spec[]): number => {
  const v = specs.flatMap((s) => s.data.map((p) => p[1])).filter((x) => Number.isFinite(x))
  return v.length ? Math.max(...v) - Math.min(...v) : 0
}

const toneColor = (c: ChartColors, t: Tone): string => ({ text: c.text, muted: c.muted, faint: c.faint, warn: c.warn, ok: c.ok, c1: c.chart[0] || c.muted, c2: c.chart[1] || c.muted })[t]

/** ECharts' lineStyle.type for a Dash: its own words, or the dash lengths (in pixels) of Compare's patterns. */
export function dashType(d: Dash | undefined): 'solid' | 'dashed' | 'dotted' | number[] {
  switch (d) {
    case 'long': return [12, 5]
    case 'short': return [5, 4]
    case 'dashdot': return [8, 4, 2, 4]
    case 'longdashdot': return [14, 5, 2, 5]
    case 'dashed': case 'dotted': return d
    default: return 'solid'
  }
}

/** A small number on an axis: 0.00015 as "1.5e-4". */
export function sciLabel(v: number): string {
  return v === 0 ? '0' : v.toExponential(2).replace(/\.?0+e/, 'e')
}

interface TipPoint { value: unknown; seriesName: string; marker: string }

/** The hover text of a learning-rate chart by steps: the step, then each rate written as on the axis. */
export function sciTip(list: TipPoint[]): string {
  if (!list.length) return ''
  const at = (p: TipPoint, i: number) => (Array.isArray(p.value) ? (p.value[i] as number | null) : null)
  const step = at(list[0], 0)
  return [`step ${step == null ? '-' : groupInt(step)}`, ...list.map((p) => {
    const v = at(p, 1)
    return `${p.marker}${esc(p.seriesName)} <b>${v == null ? '-' : sciLabel(v)}</b>`
  })].join('<br>')
}

export interface ChartSpec {
  specs: Spec[]
  mode: XMode
  /** The y axis: a fixed 0-100 range, or fitted to the data with `decimals` (default: from the range). */
  y?: { min?: number; max?: number; decimals?: number; suffix?: string; name?: string; /** 1.5e-4 labels, for learning rates */ sci?: boolean }
  /** The second y axis (the id loss). */
  y2?: { decimals?: number }
  /** Reference ranges: the x axis starts at 0 (likeness, sweeps) or at the first point (loss). */
  xFromZero?: boolean
}

export function buildOption(o: ChartSpec, c: ChartColors): EChartsCoreOption {
  const time = o.mode === 'time'
  const names = o.specs.filter((s) => !s.scatter).map((s) => s.name)
  const second = o.specs.some((s) => s.yAxis === 1)
  const first = o.specs.filter((s) => s.yAxis !== 1)
  const dec1 = o.y?.decimals ?? decimalsFor(rangeOf(first))
  // many learning rates: two rows of names on a wide screen, one row to page through on a phone
  const many = !!o.y?.sci && names.length > 4
  const phone = many && typeof window !== 'undefined' && window.innerWidth < 900
  const dec2 = o.y2?.decimals ?? decimalsFor(rangeOf(o.specs.filter((s) => s.yAxis === 1)))
  const fixed = o.y?.min != null || o.y?.max != null
  const series = o.specs.map((s) => {
    const color = s.color ?? toneColor(c, s.tone)
    const base = { name: s.name, data: s.data, animation: false, yAxisIndex: s.yAxis ?? 0 }
    if (s.scatter) return { ...base, type: 'scatter' as const, symbol: s.symbol ?? 'circle', symbolSize: 4, itemStyle: { color } }
    const line = {
      ...base,
      type: 'line' as const,
      showSymbol: !!s.dots,
      symbol: 'circle',
      symbolSize: 4,
      lineStyle: { color, width: s.width ?? 1.5, type: dashType(s.dash) },
      itemStyle: { color }
    }
    const softRings = s.soft?.length
      ? { symbol: 'circle', symbolSize: 15, silent: true, itemStyle: { color: c.panel, borderColor: c.warn, borderWidth: 3 }, label: { show: false }, data: s.soft.map((p) => ({ coord: [p[0], p[1]] })) }
      : undefined
    const markPoint = softRings ?? (s.ring
      ? { symbol: 'circle', symbolSize: 14, silent: true, itemStyle: { color: c.panel, borderColor: c.ok, borderWidth: 3 }, label: { show: false }, data: [{ coord: [s.ring[0], s.ring[1]] }] }
      : s.pin
        ? { symbol: 'pin', symbolSize: 44, silent: true, itemStyle: { color: c.warn }, label: { formatter: 'best', color: c.panel, fontSize: c.textSize - 3 }, data: [{ coord: [s.pin[0], s.pin[1]] }] }
        : undefined)
    return markPoint ? { ...line, markPoint } : line
  })
  const axisX = {
    type: 'value' as const,
    min: o.xFromZero && !time ? 0 : 'dataMin',
    max: 'dataMax',
    ...axisBase(c),
    axisLabel: { ...axisBase(c).axisLabel, formatter: (v: number) => (time ? timeText(v) : groupInt(v)) }
  }
  const tooltip = {
    trigger: 'axis' as const,
    confine: true,
    backgroundColor: c.panel2,
    borderColor: c.borderStrong,
    textStyle: { color: c.text, fontSize: c.textSize, fontFamily: c.font },
    axisPointer: { lineStyle: { color: c.faint, type: 'dashed' as const } },
    ...(time
      ? {
          formatter: (ps: unknown) => {
            const list = ([] as { value: unknown; seriesName: string; marker: string }[]).concat(ps as never)
            if (!list.length) return ''
            const at = (p: { value: unknown }): number | null => (Array.isArray(p.value) && p.value.length > 2 ? (p.value[2] as number) : null)
            const s0 = at(list[0])
            const t0 = Array.isArray(list[0].value) ? (list[0].value[0] as number) : 0
            let out = `${timeText(t0)}${s0 == null ? '' : ` · step ${groupInt(s0)}`}`
            for (const p of list) {
              const v = Array.isArray(p.value) ? (p.value[1] as number | null) : (p.value as number | null)
              const sp = at(p)
              const note = sp != null && s0 != null && sp !== s0 ? ` (step ${groupInt(sp)})` : ''
              out += `<br>${p.marker}${esc(p.seriesName)} <b>${v == null ? '-' : o.y?.sci ? sciLabel(v) : Number(Number(v).toPrecision(5))}</b>${note}`
            }
            return out
          }
        }
      : o.y?.sci
        ? { formatter: (ps: unknown) => sciTip(([] as TipPoint[]).concat(ps as never)) }
        : {})
  }
  const yAxis = [
    {
      type: 'value' as const,
      ...(fixed ? { min: o.y?.min, max: o.y?.max } : { scale: true }),
      // a fixed range is cut in four (0, 25, 50, 75, 100), not at ECharts' "nice" 30s with a short last step
      ...(o.y?.min != null && o.y?.max != null && o.y.max > o.y.min ? { interval: (o.y.max - o.y.min) / 4 } : {}),
      splitNumber: 4,
      ...axisBase(c),
      axisLabel: { ...axisBase(c).axisLabel, formatter: (v: number) => (o.y?.sci ? sciLabel(v) : `${v.toFixed(dec1)}${o.y?.suffix ?? ''}`) }
    },
    ...(second ? [{ type: 'value' as const, scale: true, splitNumber: 4, ...axisBase(c), splitLine: { show: false }, axisLabel: { ...axisBase(c).axisLabel, formatter: (v: number) => v.toFixed(dec2) } }] : [])
  ]
  return {
    animation: false,
    grid: { left: 8, right: second ? 8 : 16, top: names.length > 1 ? (many && !phone ? 58 : 34) : 12, bottom: 4, containLabel: true },
    legend: { ...(phone ? { type: 'scroll' as const, pageTextStyle: { color: c.muted }, pageIconColor: c.text, pageIconInactiveColor: c.faint } : {}), show: names.length > 1, data: names, top: 0, right: 4, itemWidth: 22, itemHeight: 3, itemGap: 14, textStyle: { color: c.muted, fontSize: c.textSize, fontFamily: c.font }, inactiveColor: c.faint },
    tooltip,
    xAxis: axisX,
    yAxis,
    series
  }
}
