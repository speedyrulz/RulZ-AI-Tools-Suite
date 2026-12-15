// Tests never read the real %APPDATA% list of ignored and favorite vast.ai machines.
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

// Job notes go nowhere unless a test gives them a folder (docs/job-notes-contract.md).
process.env.RULZ_EVENTS_DIR = ''
process.env.RULZ_VAST_MACHINES_FILE = join(mkdtempSync(join(tmpdir(), 'rulz-machines-')), 'vast-machines.json')
