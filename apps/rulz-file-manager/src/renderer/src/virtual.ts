// Windowing for long lists: which rows or tiles are drawn for a scroll position. Written by hand; no library.

export const ROW_HEIGHT = 40

export interface Span {
  start: number
  /** Exclusive. */
  end: number
}

export function rowWindow(scrollTop: number, viewport: number, rowHeight: number, count: number, overscan = 8): Span {
  if (count <= 0 || rowHeight <= 0) return { start: 0, end: 0 }
  const first = Math.floor(Math.max(0, scrollTop) / rowHeight)
  const last = Math.ceil((Math.max(0, scrollTop) + Math.max(0, viewport)) / rowHeight)
  return { start: Math.max(0, first - overscan), end: Math.min(count, last + overscan) }
}

export interface GridMetrics {
  cols: number
  cellWidth: number
  cellHeight: number
  rows: number
  /** Height of the whole grid. */
  total: number
}

/** `width` is the room for tiles; each cell is a tile plus its gap. */
export function gridMetrics(width: number, tileWidth: number, tileHeight: number, gap: number, count: number): GridMetrics {
  const cellWidth = tileWidth + gap
  const cellHeight = tileHeight + gap
  const cols = Math.max(1, Math.floor((width + gap) / cellWidth))
  const rows = Math.ceil(count / cols)
  return { cols, cellWidth, cellHeight, rows, total: rows * cellHeight }
}

export function gridWindow(scrollTop: number, viewport: number, m: GridMetrics, count: number, overscanRows = 2): Span {
  if (count <= 0) return { start: 0, end: 0 }
  const firstRow = Math.floor(Math.max(0, scrollTop) / m.cellHeight)
  const lastRow = Math.ceil((Math.max(0, scrollTop) + Math.max(0, viewport)) / m.cellHeight)
  return { start: Math.max(0, firstRow - overscanRows) * m.cols, end: Math.min(count, (lastRow + overscanRows) * m.cols) }
}

/** The scroll position that brings an item at [top, top + height) into view with the least movement. */
export function scrollIntoView(scrollTop: number, viewport: number, top: number, height: number, pad = 0): number {
  if (top - pad < scrollTop) return Math.max(0, top - pad)
  if (top + height + pad > scrollTop + viewport) return top + height + pad - viewport
  return scrollTop
}

export type ColumnId = 'name' | 'folder' | 'modified' | 'type' | 'size'

export const COLUMN_WIDTHS: Record<Exclude<ColumnId, 'name'>, number> = { folder: 220, modified: 190, type: 170, size: 110 }
export const NAME_MIN = 220

/** Which columns fit: Name always; the others drop out, last first, when the list is narrow. */
export function visibleColumns(width: number, searching: boolean): ColumnId[] {
  const order: Exclude<ColumnId, 'name'>[] = searching ? ['folder', 'modified', 'size', 'type'] : ['modified', 'size', 'type']
  const out: ColumnId[] = ['name']
  let used = NAME_MIN
  for (const c of order) {
    if (used + COLUMN_WIDTHS[c] > width) continue
    out.push(c)
    used += COLUMN_WIDTHS[c]
  }
  const canonical: ColumnId[] = ['name', 'folder', 'modified', 'type', 'size']
  return canonical.filter((c) => out.includes(c))
}
