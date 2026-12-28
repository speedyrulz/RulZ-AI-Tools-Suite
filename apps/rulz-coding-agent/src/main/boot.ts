// The first file of the app (package.json main). It only turns on Node's compile cache (V8's compiled code, kept in the
// data folder) and then loads the app, so that its program is not compiled anew at every start. The cache has to be on
// before the app's file is loaded, so that file is a program file of its own (electron.vite.config.ts).
import { enableCompileCache } from 'node:module'
import { join, resolve } from 'node:path'
import { app } from 'electron'

try {
  // The data folder index.ts uses. A cache that cannot be written is only a slower start (enableCompileCache says so in
  // its result, it does not throw).
  const data = process.env.RULZ_AGENT_USER_DATA
  enableCompileCache(join(data ? resolve(data) : app.getPath('userData'), 'compile-cache'))
} catch {
  // The data folder is not known: started without a cache.
}

// In the same turn of the event loop, so well before the app is ready (index.ts registers its scheme before that).
import('./index').catch((e: unknown) => {
  // As if it had been loaded directly: Electron shows an error that nobody caught.
  setImmediate(() => {
    throw e
  })
})
