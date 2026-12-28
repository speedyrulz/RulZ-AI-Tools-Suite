// @vitest-environment happy-dom
// The dashed line over a Compare chart, on the real ECharts (drawn to SVG text: no canvas here). Its place comes from the
// plot's box, which ECharts gives no public call for: an update that moves it fails here, not on the page.
import * as echarts from 'echarts/core'
import { LineChart } from 'echarts/charts'
import { GridComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import type { EChartsType } from 'echarts/core'
import { afterEach, describe, expect, it } from 'vitest'
import { chartMarker, markerPlace } from './chartMarker'

echarts.use([LineChart, GridComponent, SVGRenderer])

// a plot of 300 x 200 pixels at 50, 10, for the steps 0 to 3000: ten steps a pixel
const option = (max = 3000) => ({
  animation: false, grid: { left: 50, right: 50, top: 10, bottom: 40, containLabel: false }, xAxis: { type: 'value', min: 0, max }, yAxis: { type: 'value' },
  series: [{ type: 'line', data: [[0, 1], [max, 2]] }]
})

const charts: EChartsType[] = []
const drawn = (): EChartsType => {
  const chart = echarts.init(null, undefined, { renderer: 'svg', ssr: true, width: 400, height: 250 })
  charts.push(chart)
  chart.setOption(option())
  return chart
}
afterEach(() => { for (const c of charts.splice(0)) c.dispose() })

describe('where the marker goes', () => {
  it('is the step on the axis, over the height of the plot, on a whole pixel', () => {
    const chart = drawn()
    expect(markerPlace(chart, 0)).toEqual({ left: 50, top: 10, height: 200 })
    expect(markerPlace(chart, 1500)).toEqual({ left: 200, top: 10, height: 200 })
    expect(markerPlace(chart, 3000)).toEqual({ left: 350, top: 10, height: 200 })
    expect(markerPlace(chart, 1004)?.left).toBe(150)
  })

  it('is nowhere outside the plot, and nowhere before the chart has one', () => {
    expect(markerPlace(drawn(), 3001)).toBeNull()
    expect(markerPlace(drawn(), -1)).toBeNull()
    const empty = echarts.init(null, undefined, { renderer: 'svg', ssr: true, width: 400, height: 250 })
    charts.push(empty)
    expect(markerPlace(empty, 0)).toBeNull()
  })
})

describe('the marker', () => {
  it('is one element that moves with the value, goes out of sight without one, and follows the plot', () => {
    const chart = drawn()
    const host = document.createElement('div')
    const marker = chartMarker(host, chart)
    marker.show(undefined)
    expect(host.children).toHaveLength(0) // a chart without a marker gets no element
    marker.show(1500)
    const line = host.firstElementChild as HTMLElement
    expect([line.className, line.hidden, line.style.left, line.style.top, line.style.height]).toEqual(['cp-mark', false, '200px', '10px', '200px'])
    marker.show(3000)
    expect(line.style.left).toBe('350px')
    chart.setOption(option(6000), { notMerge: true })
    marker.place()
    expect(line.style.left).toBe('200px')
    marker.show(undefined)
    expect(line.hidden).toBe(true)
    marker.show(0)
    expect([line.hidden, line.style.left]).toEqual([false, '50px'])
    expect(host.children).toHaveLength(1)
  })
})
