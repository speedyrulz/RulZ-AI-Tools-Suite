// Reading a saved mask in the browser (MaskEditor.tsx). A module of its own: tests have no canvas and stand in for it.

/** The mask PNG (base64) as the editor's bitmap of w x h: 1 where it is black (ignored). */
export async function readMaskBits(png: string, w: number, h: number): Promise<Uint8Array> {
  const img = new Image()
  img.src = `data:image/png;base64,${png}`
  await img.decode()
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('This browser cannot show the painted areas.')
  ctx.imageSmoothingEnabled = false
  ctx.drawImage(img, 0, 0, w, h)
  const data = ctx.getImageData(0, 0, w, h).data
  const bits = new Uint8Array(w * h)
  for (let i = 0; i < bits.length; i++) bits[i] = data[i * 4] < 128 ? 1 : 0
  return bits
}
