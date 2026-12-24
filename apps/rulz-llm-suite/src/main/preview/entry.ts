// The first import of index.ts, so this runs before anything of the app does. Started with PREVIEW_FLAG, the program is not
// the app but the separate process that shows one page a model wrote: the switches that cut it off from the network hold for
// a whole process, and in the app they would also stop the spell checker's dictionaries and the development server.
import { runPreview } from './child'
import { PREVIEW_FLAG } from './policy'

export const isPreviewProcess = process.argv.includes(PREVIEW_FLAG)
if (isPreviewProcess) runPreview()
