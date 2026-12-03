// Tests never read the real %APPDATA% list of ignored and favorite vast.ai machines.
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

process.env.RULZ_VAST_MACHINES_FILE = join(mkdtempSync(join(tmpdir(), 'rulz-machines-')), 'vast-machines.json')
