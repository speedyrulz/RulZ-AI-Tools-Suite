// The launcher's first file. It only turns on Node's compile cache (V8's compiled code, kept in the profile) and then loads
// the launcher, so that its program is not compiled anew at every start. The cache has to be on before the launcher's file is
// loaded, so that file is a program file of its own (electron.vite.config.ts).
import { enableCompileCache } from 'node:module'
import { join } from 'node:path'
import { app } from 'electron'

try {
  // A cache that cannot be written is only a slower start (enableCompileCache says so in its result, it does not throw).
  enableCompileCache(join(app.getPath('userData'), 'compile-cache'))
} catch {
  // The profile's folder is not known: started without a cache.
}

// In the same turn of the event loop, so well before the app is ready (index.ts registers its scheme before that).
import('./index').catch((e: unknown) => {
  // As if it had been loaded directly: Electron shows an error that nobody caught.
  setImmediate(() => {
    throw e
  })
})
