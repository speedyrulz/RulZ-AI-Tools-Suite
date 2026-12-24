import { axisLabel, gridPageLabel, gridRowLabel, type GridJob } from '@shared/grid'
import { cellAt, clampPage, imageKey, layoutGrid, pageRowSpan, promptHeader } from '../../lib/grid'
import { pageTotal, yRowLabel } from '../../lib/results'

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('An image of the grid could not be read.'))
    img.src = url
  })
}

/** Breaks text into lines no wider than maxW (words first, long words by character); at most maxLines, the last one cut with "...". */
function wrap(ctx: CanvasRenderingContext2D, text: string, maxW: number, maxLines: number): string[] {
  const lines: string[] = []
  let line = ''
  for (const word of text.split(/\s+/).filter(Boolean)) {
    const tryLine = line ? `${line} ${word}` : word
    if (ctx.measureText(tryLine).width <= maxW) {
      line = tryLine
      continue
    }
    if (line) lines.push(line)
    line = word
    while (ctx.measureText(line).width > maxW && line.length > 1) {
      let n = line.length - 1
      while (n > 1 && ctx.measureText(line.slice(0, n)).width > maxW) n--
      lines.push(line.slice(0, n))
      line = line.slice(n)
    }
  }
  if (line) lines.push(line)
  if (lines.length > maxLines) {
    const cut = lines.slice(0, maxLines)
    cut[maxLines - 1] = `${cut[maxLines - 1].replace(/.{0,1}$/, '')}…`
    return cut
  }
  return lines
}

/** The text with its middle left out until it fits: names of LoRA files start alike and differ at the end (the epoch). */
export function cutMiddle(text: string, fits: (t: string) => boolean): string {
  if (fits(text)) return text
  for (let n = text.length - 1; n > 1; n--) {
    const cut = `${text.slice(0, Math.floor(n / 2))}…${text.slice(text.length - Math.ceil(n / 2))}`
    if (fits(cut)) return cut
  }
  return text
}

/**
 * Draws the grid (headers, row labels, cell images) on an offscreen canvas and returns it as a PNG data: URL. With a
 * second setting it draws one page: X across, Y down, and the page's prompt or seed as a title line.
 */
export async function composeGridPng(job: GridJob, images: Record<string, string>, pageWanted = 0): Promise<string> {
  const req = job.request
  const cols = req.axis.values.length
  const page = clampPage(req, pageWanted)
  const { first, count: rows } = pageRowSpan(req, page)
  const loaded = new Map<string, HTMLImageElement>()
  let natW = 0
  let natH = 0
  for (const c of job.cells) {
    if (c.row < first || c.row >= first + rows) continue
    if (c.status !== 'done' || !c.file) continue
    const url = images[imageKey(job.id, c.file)]
    if (!url) continue
    const img = await loadImage(url)
    loaded.set(`${c.col}/${c.row}`, img)
    if (!natW) {
      natW = img.naturalWidth
      natH = img.naturalHeight
    }
  }
  if (!natW) throw new Error('There are no finished images to save yet.')
  const titled = !!req.axisY
  const titleH = titled ? 70 : 0
  const L = layoutGrid(cols, rows, natW, natH, undefined, titleH)
  const canvas = document.createElement('canvas')
  canvas.width = L.width
  canvas.height = L.height
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('The image could not be drawn.')
  ctx.fillStyle = '#0A0A0C'
  ctx.fillRect(0, 0, L.width, L.height)
  ctx.textBaseline = 'middle'
  const x0 = L.pad + L.labelW + L.gap
  const y0 = L.pad + L.titleH + L.headerH

  // Title line of a two-setting page: its prompt or seed, with the page number.
  if (titled) {
    ctx.fillStyle = '#E8E8EC'
    ctx.font = '600 22px sans-serif'
    ctx.textAlign = 'left'
    const pageText = pageTotal(job) > 1 ? `Page ${page + 1} of ${pageTotal(job)}: ` : ''
    const lines = wrap(ctx, `${pageText}${gridPageLabel(req, page)}`, L.width - L.pad * 2, 2)
    lines.forEach((ln, i) => ctx.fillText(ln, L.pad, L.pad + 14 + i * 28))
  }

  // Column headers.
  ctx.fillStyle = '#E8E8EC'
  ctx.font = '600 22px sans-serif'
  ctx.textAlign = 'center'
  job.request.axis.values.forEach((v, c) => {
    const label = axisLabel(job.request.axis, job.request.recipe, v)
    const text = job.request.axis.kind === 'loraFile' ? cutMiddle(label, (t) => wrap(ctx, t, L.cellW - 8, Infinity).length <= 2) : label
    const lines = wrap(ctx, text, L.cellW - 8, 2)
    const lh = 26
    const top = L.pad + L.titleH + L.headerH / 2 - ((lines.length - 1) * lh) / 2
    lines.forEach((ln, i) => ctx.fillText(ln, x0 + c * (L.cellW + L.gap) + L.cellW / 2, top + i * lh))
  })

  // Row labels and cells.
  ctx.textAlign = 'left'
  ctx.font = '400 20px sans-serif'
  for (let i = 0; i < rows; i++) {
    const r = first + i
    const y = y0 + i * (L.cellH + L.gap)
    ctx.fillStyle = '#B4B4BC'
    // With a second setting the row names the Y value (the page is in the title).
    const rowText = req.axisY ? yRowLabel(job, r) : gridRowLabel(req, r)
    const lines = wrap(ctx, promptHeader(rowText, 140), L.labelW - 12, Math.max(1, Math.floor(L.cellH / 26)))
    const top = y + L.cellH / 2 - ((lines.length - 1) * 26) / 2
    lines.forEach((ln, i) => ctx.fillText(ln, L.pad, top + i * 26))
    for (let c = 0; c < cols; c++) {
      const x = x0 + c * (L.cellW + L.gap)
      const img = loaded.get(`${c}/${r}`)
      if (img) {
        // Decoded off the main thread: drawing up to 64 images undecoded froze the window for over a second.
        await img.decode().catch(() => undefined)
        ctx.drawImage(img, x, y, L.cellW, L.cellH)
      } else {
        ctx.fillStyle = '#18181C'
        ctx.fillRect(x, y, L.cellW, L.cellH)
        ctx.fillStyle = '#8A8A94'
        ctx.textAlign = 'center'
        ctx.fillText(cellAt(job, c, r)?.status === 'error' ? 'Failed' : 'No image', x + L.cellW / 2, y + L.cellH / 2)
        ctx.textAlign = 'left'
      }
    }
  }
  // toBlob compresses the PNG in the background; toDataURL blocks the window meanwhile.
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
  // The blob is finished: the canvas's pixels (up to 96 MB) are freed before the PNG is read and sent.
  canvas.width = 0
  canvas.height = 0
  if (!blob) throw new Error('The image could not be drawn.')
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as string)
    reader.onerror = () => reject(new Error('The image could not be drawn.'))
    reader.readAsDataURL(blob)
  })
}
