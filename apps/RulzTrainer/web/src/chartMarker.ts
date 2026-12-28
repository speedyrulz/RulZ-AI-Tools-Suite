// The dashed line over a chart at one x value (Compare: the slider's step). It is an element of its own over the
// canvas: as a mark line inside the chart, every move of the slider made and drew all the chart's lines again.
import type { EChartsType } from 'echarts/core'

interface Box { x: number; y: number; width: number; height: number }

/** The plot's box in the chart's own pixels. ECharts has no public call for it (chartMarker.test.ts looks after this one). */
function plotBox(chart: EChartsType): Box | null {
  const inner = chart as unknown as { getModel?(): { getComponent(name: string): { coordinateSystem?: { getRect?(): Box } } | undefined } | undefined }
  return inner.getModel?.()?.getComponent('grid')?.coordinateSystem?.getRect?.() ?? null
}

/** Where the line at x goes; null when x is not in the plot. On whole pixels, where ECharts put its own line of 1 px. */
export function markerPlace(chart: EChartsType, x: number): { left: number; top: number; height: number } | null {
  const box = plotBox(chart)
  if (!box) return null
  const at = chart.convertToPixel({ xAxisIndex: 0 }, x)
  if (!(at >= box.x && at <= box.x + box.width)) return null
  return { left: Math.floor(Math.round(at * 2) / 2), top: box.y, height: box.height }
}

export interface ChartMarker {
  /** Put the line at this x value (none: no line). */
  show(x: number | undefined): void
  /** Put it at the same value again, after the plot changed. */
  place(): void
}

/** The marker of the chart drawn in `host` (compare.css: .cp-mark). The chart takes it away with everything else in there. */
export function chartMarker(host: HTMLElement, chart: EChartsType): ChartMarker {
  let line: HTMLElement | null = null
  let x: number | undefined
  const place = (): void => {
    const p = x === undefined ? null : markerPlace(chart, x)
    if (!line) {
      if (!p) return
      line = document.createElement('div')
      line.className = 'cp-mark'
      host.appendChild(line)
    }
    line.hidden = !p
    if (p) {
      line.style.left = `${p.left}px`
      line.style.top = `${p.top}px`
      line.style.height = `${p.height}px`
    }
  }
  return { place, show: (next) => { x = next; place() } }
}
