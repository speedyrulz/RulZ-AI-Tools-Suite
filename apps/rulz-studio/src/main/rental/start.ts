// Puts the rental's parts together for the running app: the real vast.ai client, ssh, keys, machine lists and files.
import { homedir } from 'node:os'
import { join } from 'node:path'
import type { Recipe } from '@shared/types'
import type { RentalService } from './contract'
import { addFavorite, addIgnored, readMachines, removeFavorite, removeIgnored } from './ignoredMachines'
import { createRentalService } from './manager'
import { loadConstraints, loadManifest } from './manifest'
import { storedSecrets, type SafeStorageLike } from './secrets'
import { pickLocalPort, RentalTunnel, sshKeyInfo, SshRunner } from './ssh'
import { uploadFile } from './transfer'
import { VastApi } from './vastApi'

export interface StartRentalOptions {
  userDataDir: string
  /** The folder with manifest.json and constraints.txt. */
  rentalsDir: string
  safeStorage: SafeStorageLike
  recipes: () => readonly Recipe[]
}

/** Throws when the shipped model list is missing or damaged. Contacts nobody before begin(). */
export function startRental(o: StartRentalOptions): RentalService {
  const secrets = storedSecrets(o.safeStorage, o.userDataDir)
  return createRentalService({
    userDataDir: o.userDataDir,
    api: new VastApi({ key: async () => (await secrets.vastKey())?.value ?? null, ignored: () => readMachines() }),
    secrets,
    sshKey: () => sshKeyInfo(homedir()),
    ssh: (directory) => new SshRunner({ directory, knownHostsDir: join(o.userDataDir, 'rental-hosts') }),
    tunnel: (ssh, rentalId, port) => new RentalTunnel({ ssh, rentalId, pickPort: (p) => pickLocalPort(p ?? port) }),
    upload: (u) => uploadFile(u),
    // Node's fetch: Electron's throws on a redirect that is not to be followed.
    hfFetch: (url, init) => fetch(url, init),
    comfyProbe: async (url) => (await fetch(`${url}/system_stats`, { signal: AbortSignal.timeout(8000) })).ok,
    machines: {
      read: () => readMachines(),
      ignore: (r) => addIgnored(r),
      unignore: (id) => removeIgnored(id),
      favorite: (r) => addFavorite(r),
      unfavorite: (id) => removeFavorite(id)
    },
    recipes: o.recipes,
    manifest: loadManifest(o.rentalsDir),
    constraints: loadConstraints(o.rentalsDir)
  })
}
