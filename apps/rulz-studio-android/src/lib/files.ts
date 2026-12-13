import { Capacitor } from '@capacitor/core'
import { Directory, Filesystem } from '@capacitor/filesystem'
import { Share } from '@capacitor/share'
import type { PhoneChunk } from '@shared/phone'
import { isNative } from './native'
import { base64ToBytes, downloadFile, type DownloadSink } from './transfer'

// Originals downloaded from the computer live in the app's cache folder (Android may empty it when space is short),
// for the share sheet and for playing a clip. In a desktop browser (development) they are kept in memory instead.

const FOLDER = 'rulz-downloads'

export interface Downloaded {
  /** Something an <img> or <video> can load. */
  src: string
  mime: string
  bytes: number
  /** A file:// address the share sheet can use (native only). */
  uri?: string
  /** Deletes the file again. */
  remove: () => Promise<void>
}

/** Downloads the original of a gallery item to the cache, in pieces, reporting progress. */
export async function downloadOriginal(
  fetchPiece: (offset: number) => Promise<PhoneChunk>,
  fileName: string,
  onProgress: (done: number, total: number) => void,
  isCancelled?: () => boolean
): Promise<Downloaded> {
  const path = `${FOLDER}/${fileName}`
  if (!isNative) {
    const parts: Uint8Array[] = []
    const sink: DownloadSink = { write: async (b64) => void parts.push(base64ToBytes(b64)) }
    const { mime, total } = await downloadFile({ fetchPiece, sink, onProgress, isCancelled })
    const url = URL.createObjectURL(new Blob(parts as BlobPart[], { type: mime }))
    return { src: url, mime, bytes: total, remove: async () => URL.revokeObjectURL(url) }
  }
  const sink: DownloadSink = {
    write: async (b64, first) => {
      if (first) await Filesystem.writeFile({ path, data: b64, directory: Directory.Cache, recursive: true })
      else await Filesystem.appendFile({ path, data: b64, directory: Directory.Cache })
    }
  }
  const remove = (): Promise<void> => Filesystem.deleteFile({ path, directory: Directory.Cache }).then(() => undefined, () => undefined)
  try {
    const { mime, total } = await downloadFile({ fetchPiece, sink, onProgress, isCancelled })
    const { uri } = await Filesystem.getUri({ path, directory: Directory.Cache })
    return { src: Capacitor.convertFileSrc(uri), mime, bytes: total, uri, remove }
  } catch (e) {
    await remove()
    throw e
  }
}

/** Opens the Android share sheet with a downloaded file. In a browser it saves the file instead. */
export async function shareFile(file: Downloaded, fileName: string, title: string): Promise<void> {
  if (!isNative || !file.uri) {
    const a = document.createElement('a')
    a.href = file.src
    a.download = fileName
    a.click()
    return
  }
  await Share.share({ title, files: [file.uri], dialogTitle: 'Share' })
}

/** Removes what an earlier run left in the cache (a share sheet or a closed app can leave a file behind). */
export async function clearDownloads(): Promise<void> {
  if (!isNative) return
  try {
    await Filesystem.rmdir({ path: FOLDER, directory: Directory.Cache, recursive: true })
  } catch {
    // Nothing there.
  }
}
