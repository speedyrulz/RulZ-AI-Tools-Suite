import type { WindowItem } from '@shared/ipc'
import { api } from './api'

/** The item as a new render of its settings has to see it. An upscaled clip names its original as its source, which is not
 *  the picture or clip its settings started from: that one is named by the original. */
export async function withOwnSource(item: WindowItem): Promise<WindowItem> {
  if (!item.upscaled) return item
  const { sourceItemId, ...rest } = item
  const original = sourceItemId ? await api().library.get(sourceItemId).catch(() => null) : null
  return original?.sourceItemId ? { ...rest, sourceItemId: original.sourceItemId } : rest
}
