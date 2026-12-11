// The chart's real colours come from the guide's tokens, read at run time and again when the theme changes.
import { useEffect, useState } from 'react'

export interface ChartColors {
  text: string
  muted: string
  faint: string
  border: string
  borderStrong: string
  ok: string
  warn: string
  panel: string
  panel2: string
  font: string
  /** The data colours --chart-1 .. --chart-6 (Compare's run slots 1-6; red is never one of them). */
  chart: string[]
}

const NAMES: Record<Exclude<keyof ChartColors, 'chart'>, string> = {
  text: '--text', muted: '--muted', faint: '--faint', border: '--border', borderStrong: '--border-strong', ok: '--ok',
  warn: '--warn', panel: '--panel', panel2: '--panel-2', font: '--font-sans'
}

export const CHART_TOKENS = ['--chart-1', '--chart-2', '--chart-3', '--chart-4', '--chart-5', '--chart-6'] as const

export function readChartColors(el: Element = document.documentElement): ChartColors {
  const cs = getComputedStyle(el)
  const out = { chart: CHART_TOKENS.map((n) => cs.getPropertyValue(n).trim()) } as ChartColors
  for (const k of Object.keys(NAMES) as (keyof typeof NAMES)[]) out[k] = cs.getPropertyValue(NAMES[k]).trim()
  return out
}

/** The colours now, read again whenever <html data-theme> changes. */
export function useChartColors(): ChartColors {
  const [c, setC] = useState<ChartColors>(() => readChartColors())
  useEffect(() => {
    const mo = new MutationObserver(() => setC(readChartColors()))
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    setC(readChartColors())
    return () => mo.disconnect()
  }, [])
  return c
}
