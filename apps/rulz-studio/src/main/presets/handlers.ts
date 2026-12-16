// The window's looks and wildcard calls, as ipcMain handlers on 'studio:looks.<name>' and 'studio:wildcards.<name>'. They are
// registered for the window only: they are not part of the handlers that phone access can reach, and none of them is in
// PHONE_INVOKE.
import type { Look, LookInput } from '@shared/looks'
import type { WildcardList } from '@shared/wildcards'
import type { Handler } from '../ipc'
import { id, parseLook, parseWildcardList } from '../validate'
import type { NamedStore } from './store'

export interface PresetStores {
  looks: NamedStore<Look, LookInput>
  wildcards: NamedStore<WildcardList, { id?: string; name: string; lines: string[] }>
}

export function createPresetHandlers(d: PresetStores): Record<string, Handler> {
  return {
    'looks.list': () => d.looks.list(),
    'looks.save': (look) => d.looks.save(parseLook(look)),
    'looks.remove': (lookId) => d.looks.remove(id(lookId, 'The look id')),
    'wildcards.list': () => d.wildcards.list(),
    'wildcards.save': (list) => d.wildcards.save(parseWildcardList(list)),
    'wildcards.remove': (listId) => d.wildcards.remove(id(listId, 'The list id'))
  }
}
