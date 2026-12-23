import type { ReadmeDoc } from '@shared/types'
import { buildReadmeTree } from './readmeTree'

// Parses READMEs off the window's thread, so opening an app's page does not freeze the launcher.
self.onmessage = (e: MessageEvent<{ id: number; doc: ReadmeDoc }>) => {
  const { id, doc } = e.data
  try {
    self.postMessage({ id, tree: buildReadmeTree(doc) })
  } catch (err) {
    self.postMessage({ id, error: err instanceof Error ? err.message : String(err) })
  }
}
