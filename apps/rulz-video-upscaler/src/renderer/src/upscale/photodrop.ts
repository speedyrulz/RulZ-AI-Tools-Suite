// A field that takes a photo by drag and drop, without the window taking the file for a new source.
import { useState, type DragEvent } from 'react'
import type { Store } from '../store'

export function usePhotoDrop(store: Store, onFile: (file: File) => void): { over: boolean; drop: { onDragOver(e: DragEvent): void; onDragLeave(): void; onDrop(e: DragEvent): void } } {
  const [over, setOver] = useState(false)
  return {
    over,
    drop: {
      onDragOver: (e) => {
        if (!e.dataTransfer.types.includes('Files')) return
        e.preventDefault()
        e.stopPropagation()
        e.dataTransfer.dropEffect = 'copy'
        setOver(true)
        store.setDropping(false)
      },
      onDragLeave: () => setOver(false),
      onDrop: (e) => {
        if (!e.dataTransfer.types.includes('Files')) return // words dragged into a field in here
        e.preventDefault()
        e.stopPropagation()
        setOver(false)
        store.setDropping(false)
        const file = e.dataTransfer.files[0]
        if (file) onFile(file)
      }
    }
  }
}
