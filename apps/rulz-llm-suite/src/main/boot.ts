// The first file the app runs. It turns on Node's compile cache and only then loads the app, because the cache has to be on
// before index.js is compiled: from the second start on, its 3.5 MB are not parsed and compiled again.
import { enableCompileCache, flushCompileCache } from 'node:module'
import { join } from 'node:path'
import { app } from 'electron'
import { PREVIEW_FLAG } from './preview/policy'

// A preview's process (preview/entry.ts) has a folder of its own that is deleted after it.
if (!process.argv.includes(PREVIEW_FLAG)) {
  try {
    // A folder that cannot be made or written, or a damaged file in it, only means that there is no cache.
    enableCompileCache(join(app.getPath('userData'), 'compile-cache'))
    // Saved when the app ends, but Windows may end it without asking.
    void app.whenReady().then(() => setTimeout(flushCompileCache, 10_000).unref())
  } catch (e) {
    console.warn('The compile cache is off:', e)
  }
}

require('./index.js')
