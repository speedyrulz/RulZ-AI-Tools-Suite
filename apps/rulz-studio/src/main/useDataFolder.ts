// Imported FIRST by index.ts: it must run before anything reads userData (settings, jobs, window bounds) and before
// requestSingleInstanceLock, which looks in the data folder. See dataFolder.ts for why the folder keeps its old name.
import { app } from 'electron'
import { dataFolder } from './dataFolder'

const folder = dataFolder(app.getPath('appData'), app.commandLine.hasSwitch('user-data-dir'))
if (folder) {
  app.setPath('userData', folder)
  // Cookies, localStorage and Local State (the key of safeStorage) follow userData by default; say so, so they stay where they were.
  app.setPath('sessionData', folder)
}
