// The document parts for a chat message, with a note for the user when there are none because of a failure or a setting:
// the model answers all the same, and without the note that answer looks like one based on the documents.
import { ragBlock, withinBudget, type RagSettings } from '@shared/rag'
import type { RagRetriever } from '../chat/service'
import type { RagService } from './service'

export function documentRetriever(rag: Pick<RagService, 'find' | 'list'>, settings: () => RagSettings): RagRetriever {
  return async (ticked, query, cloud, signal) => {
    // A chat keeps the ids of folders that were removed since. They are no reason for a note under every reply.
    const known = new Set(rag.list().map((f) => f.id))
    const folderIds = ticked.filter((id) => known.has(id))
    if (!folderIds.length) return { block: '', sources: [] }
    const s = settings()
    if (cloud && !s.allowCloud) {
      return { block: '', sources: [], note: 'The document folders were not searched: OpenRouter models get no document parts unless you allow it in Settings ▸ Document folders.' }
    }
    try {
      const found = await rag.find(folderIds, query, s.topK, signal)
      const hits = withinBudget(found.hits, s.budgetTokens)
      return { block: hits.length ? ragBlock(hits) : '', sources: hits.map(({ text: _t, ...src }) => src), ...(found.note ? { note: found.note } : {}) }
    } catch (e) {
      // A reply the user stopped is not a failure.
      if (signal.aborted) return { block: '', sources: [] }
      const message = (e as Error).message
      console.warn(`Document search failed: ${message}`)
      return { block: '', sources: [], note: `The document search failed, so this reply was written without your documents. ${message}` }
    }
  }
}
