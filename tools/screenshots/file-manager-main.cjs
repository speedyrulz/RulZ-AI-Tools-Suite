// The Electron main process for capture_file_manager.mjs. It takes the place of RulZ File Manager's own: one window with
// no preload, so the built page finds no `window.files` and uses its own made-up tree (src/renderer/src/fake.ts). No code
// of the app's main process runs, so nothing can list, copy or delete a real file.
const { app, BrowserWindow } = require('electron')

app.whenReady().then(() => {
  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    useContentSize: true,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false }
  })
  void win.loadURL('about:blank')
})
app.on('window-all-closed', () => app.quit())
