import { useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsCoreOption, EChartsType } from 'echarts/core'
import { ChartColors, useChartColors } from './chartColors'
import { ChartMarker, chartMarker } from './chartMarker'
import { fixChartPointer } from './chartPointer'

type Echarts = typeof import('./charts').echarts

let loading: Promise<Echarts> | null = null

/** The chart code loads once, on the first chart, in its own chunk. */
function loadCharts(): Promise<Echarts> {
  // a failed load is not kept: the next chart asks again
  loading ??= import('./charts').then((m) => m.echarts, (e: unknown) => { loading = null; throw e })
  return loading
}

/**
 * The one chart component: pass a function that makes the option from the theme's colours, and what it depends on.
 * `marker`: the x value of a dashed line over the plot. It is no part of the option: moving it draws nothing else again.
 */
export function Chart(props: { label: string; make: (c: ChartColors) => EChartsCoreOption; deps: unknown[]; className?: string; marker?: number }) {
  const host = useRef<HTMLDivElement>(null)
  const inst = useRef<EChartsType | null>(null)
  const mark = useRef<ChartMarker | null>(null)
  const [ready, setReady] = useState<Echarts | null>(null)
  const colors = useChartColors()
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const option = useMemo(() => props.make(colors), [colors, ...props.deps])

  useEffect(() => {
    let dead = false
    loadCharts().then((e) => {
      if (!dead) setReady(e)
    }, () => undefined)
    return () => {
      dead = true
    }
  }, [])

  useEffect(() => {
    const el = host.current
    if (!ready || !el) return
    const chart = ready.init(el, undefined, { renderer: 'canvas' })
    inst.current = chart
    const marker = mark.current = chartMarker(el, chart)
    const ro = new ResizeObserver(() => { chart.resize(); marker.place() })
    ro.observe(el)
    // under a page size the mouse is reported in screen pixels: the chart gets it in its own
    const unfix = fixChartPointer(el)
    return () => {
      unfix()
      ro.disconnect()
      chart.dispose()
      inst.current = mark.current = null
    }
  }, [ready])

  useEffect(() => {
    inst.current?.setOption(option, { notMerge: true })
  }, [option, ready])

  // after the option, which decides where the plot is
  useEffect(() => {
    mark.current?.show(props.marker)
  }, [option, ready, props.marker])

  return <div ref={host} className={props.className ?? 'rp-chart'} role="img" aria-label={props.label} />
}
