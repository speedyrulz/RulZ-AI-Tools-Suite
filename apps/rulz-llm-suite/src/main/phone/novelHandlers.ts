// The novel:* handlers a phone may call: the same store calls as the window's (novel/ipc.ts), with the phone
// connection's owner id in front. No Electron imports, so tests can use it.
import type { NovelTextFile } from '@shared/novel'
import type { NovelStore } from '../novel/store'
import { runAs } from '../novel/store'
import type { PhoneHandlerTable } from './registry'

/**
 * A read for a phone that may already have the file: it names the hash of its copy (a third argument, which older phones
 * do not send), and while the file is still that one it is told `same`, without the text. The text is left out, not
 * empty, so that this answer can't be taken for an empty file.
 */
async function readForPhone(store: NovelStore, folder: string, path: string, known: unknown): Promise<NovelTextFile> {
  const file = await store.readFile(folder, path)
  if (file.hash === '' || file.hash !== known) return file
  return { path: file.path, hash: file.hash, same: true } as unknown as NovelTextFile
}

/**
 * The same store calls for a phone, one table entry per channel in PHONE_NOVEL_CHANNELS. The first argument is the
 * phone connection's owner id ('phone:<clientId>'). The phone-only restrictions (openProject, saveFile) are in the
 * dispatch layer (phone/registry.ts), not here.
 */
export function novelPhoneHandlers(store: NovelStore): PhoneHandlerTable {
  return {
    'novel:listProjects': () => store.listProjects(),
    'novel:createProject': (owner, title) => runAs(owner, () => store.createProject(title, owner)),
    'novel:openProject': (owner, folder) => runAs(owner, () => store.openProject(folder, owner)),
    'novel:closeProject': (owner, folder) => runAs(owner, () => store.closeProject(folder, owner)),
    'novel:readFile': (_owner, folder, path, known?: unknown) => readForPhone(store, folder, path, known),
    'novel:saveFile': (owner, req) => runAs(owner, () => store.saveFile(req)),
    'novel:outlinePatch': (owner, folder, ops, expect) => runAs(owner, () => store.outlinePatch(folder, ops, expect)),
    'novel:projectPatch': (owner, folder, patch) => runAs(owner, () => store.projectPatch(folder, patch)),
    'novel:createEntry': (owner, folder, name, kind) => runAs(owner, () => store.createEntry(folder, name, kind)),
    'novel:deleteScene': (owner, folder, sceneId) => runAs(owner, () => store.deleteScene(folder, sceneId)),
    'novel:deleteChapter': (owner, folder, chapterId) => runAs(owner, () => store.deleteChapter(folder, chapterId)),
    'novel:deleteEntry': (owner, folder, entryId) => runAs(owner, () => store.deleteEntry(folder, entryId)),
    'novel:history': (_owner, folder, path) => store.history(folder, path),
    'novel:readSnapshot': (_owner, folder, snapshot) => store.readSnapshot(folder, snapshot),
    'novel:trash': (_owner, folder) => store.trash(folder),
    'novel:restoreTrash': (owner, folder, id) => runAs(owner, () => store.restoreTrash(folder, id)),
    'novel:statePatch': (owner, folder, ops) => runAs(owner, () => store.statePatch(folder, ops)),
    'novel:dismissFinding': (owner, folder, sceneId, key, dismissed) => runAs(owner, () => store.dismissFinding(folder, sceneId, key, dismissed))
  }
}
