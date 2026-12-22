// The window's entry. Settings and the places load before the first paint of the list. In a plain browser
// (while the window is being built) there is no `window.files`: a fake with an in-memory tree takes its place.
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './guide/tokens.css'
import './guide/components.css'
import './app.css'
import { App } from './App'
import { FileManagerStore } from './store'
import { ThumbLoader } from './thumbs'

async function start(): Promise<void> {
  if (!window.files) {
    const { makeFakeFiles } = await import('./fake')
    window.files = makeFakeFiles()
  }
  const store = new FileManagerStore(window.files)
  const thumbs = new ThumbLoader(window.files)
  await store.boot()
  const { theme, zoom } = store.getState().settings
  document.documentElement.dataset.theme = theme
  document.documentElement.style.setProperty('--fm-zoom', String(zoom / 100))
  createRoot(document.getElementById('root') as HTMLElement).render(
    <StrictMode>
      <App store={store} thumbs={thumbs} />
    </StrictMode>
  )
}

void start()
