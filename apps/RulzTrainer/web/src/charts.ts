// The one ECharts build of the app, tree-shaken to what the charts use: lines and dots, a grid, a tooltip, a legend,
// marks, one renderer. vite.config.ts puts it (and echarts itself) in its own lazily loaded chunk, assets/charts.js.
import * as echarts from 'echarts/core'
import { LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, MarkLineComponent, MarkPointComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([LineChart, ScatterChart, GridComponent, LegendComponent, MarkLineComponent, MarkPointComponent, TooltipComponent, CanvasRenderer])

export { echarts }
