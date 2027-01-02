import { useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { RemoteWait } from './RemoteFile'
import { useModal } from './ui'

export interface ViewerItem {
  url: string
  media?: 'image' | 'video' | 'clip'
  caption: string
  score?: string
}

/** The full-window picture viewer: arrows and the left/right keys move through the set, Escape closes. It opens with a picture to show. */
export function Viewer({ items, index, onIndex, onClose }: { items: ViewerItem[]; index: number; onIndex: (i: number) => void; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null)
  const it = items[index]
  const [failed, setFailed] = useState<string | null>(null)
  // Each visit to an item tries its video again.
  useEffect(() => { setFailed(null) }, [it?.url, index])
  // A modal like the others: the focus goes to Close, Tab stays in the viewer (the page behind is inert), Escape closes
  // it and the focus goes back. Until 4.136.0 it only moved the focus in: a second Tab left for the page under it.
  useModal(box, onClose)
  // Its picture is gone (the set got shorter): close, or the page behind stays inert with no viewer to see.
  const gone = !it
  useEffect(() => { if (gone) onClose() }, [gone, onClose])
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (e.key === 'ArrowLeft' && index > 0) { e.preventDefault(); onIndex(index - 1) }
      else if (e.key === 'ArrowRight' && index < items.length - 1) { e.preventDefault(); onIndex(index + 1) }
    }
    document.addEventListener('keydown', on)
    return () => document.removeEventListener('keydown', on)
  }, [index, items.length, onIndex, onClose])
  if (!it) return null
  const media = it.media === 'video'
    ? (failed === it.url
      ? <div className="rp-view__novideo" role="alert"><I.Info className="rz-icon" aria-hidden /><span>This video does not play in the browser.</span><a className="rz-btn rz-btn--secondary" href={it.url} download><I.Download className="rz-icon" aria-hidden />Download the video</a></div>
      : <video key={it.url} src={it.url} controls autoPlay loop onError={() => setFailed(it.url)} />)
    : <img key={it.url} src={it.url} alt={it.caption} />
  return (
    <div className="rp-view" role="dialog" aria-modal="true" aria-label="Picture viewer" ref={box}>
      <div className="rp-view__bar">
        <b className="rp-view__cap">{it.caption}</b>
        {it.score && <span className="rz-muted rz-tnum">{it.score}</span>}
        <span className="grow" />
        <span className="rz-faint rz-tnum rp-view__count">{index + 1} of {items.length}</span>
        <button type="button" className="rz-iconbtn" aria-label="Close the viewer" title="Close the viewer" data-autofocus onClick={onClose}><I.X className="rz-icon" aria-hidden /></button>
      </div>
      <div className="rp-view__stage" onClick={(e) => { if (e.target === e.currentTarget) onClose() }}>
        {index > 0 && <button type="button" className="rz-iconbtn rp-view__nav rp-view__nav--l" aria-label="Previous picture" title="Previous picture" onClick={() => onIndex(index - 1)}><I.ChevronLeft className="rz-icon" aria-hidden /></button>}
        {/* A clip is an animated WebP: a picture, as on the classic Samples tab; only a video (an mp4 with sound) needs the player. */}
        <RemoteWait url={it.url}>{media}</RemoteWait>
        {index < items.length - 1 && <button type="button" className="rz-iconbtn rp-view__nav rp-view__nav--r" aria-label="Next picture" title="Next picture" onClick={() => onIndex(index + 1)}><I.ChevronRight className="rz-icon" aria-hidden /></button>}
      </div>
    </div>
  )
}
