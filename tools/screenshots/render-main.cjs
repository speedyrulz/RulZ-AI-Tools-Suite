// The Electron main process for capture_render.mjs. It takes the place of RulZ Render's own: one window with no preload,
// so the built page finds no `window.studio` and uses its own made-up stand-in (src/renderer/src/dev/fakeStudio.ts). No
// code of the app's main process runs: no library, settings or ComfyUI server is opened.
const { app, BrowserWindow } = require('electron')

app.whenReady().then(() => {
  const win = new BrowserWindow({
    width: 1344,
    height: 841,
    useContentSize: true,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false }
  })
  void win.loadURL('about:blank')
})
app.on('window-all-closed', () => app.quit())
