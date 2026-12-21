// Tests never read the real %APPDATA% list of ignored and favorite vast.ai machines.
import { mkdtempSync, realpathSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

// The app resolves folders to their real path, which on Windows spells out a short 8.3 name (the CI runner's temp folder
// is C:\Users\RUNNER~1\...). Tests build their expected paths from tmpdir(), so give them the real temp folder too.
if (process.platform === 'win32') process.env.TEMP = process.env.TMP = realpathSync.native(tmpdir())

// Job notes go nowhere unless a test gives them a folder (docs/job-notes-contract.md).
process.env.RULZ_EVENTS_DIR = ''
process.env.RULZ_VAST_MACHINES_FILE = join(mkdtempSync(join(tmpdir(), 'rulz-machines-')), 'vast-machines.json')
