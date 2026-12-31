// The window's entry. In a plain browser there is no `window.upscaler`: a fake that keeps everything in memory takes its place.
// Only while working on the app: the built app has no fake in it.
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import type { Api } from '@shared/types'
import './guide/tokens.css'
import './guide/components.css'
import './app.css'
import { App } from './App'
import { Store } from './store'

async function start(): Promise<void> {
  const given = (window as unknown as { upscaler?: Api }).upscaler
  const fake = import.meta.env.DEV && !given ? await import('./fake') : null
  const api = given ?? (await (fake as typeof import('./fake')).makeFakeApi())
  const store = new Store(api, await api.state())
  fake?.showScene(store)
  createRoot(document.getElementById('root') as HTMLElement).render(
    <StrictMode>
      <App store={store} />
    </StrictMode>
  )
}

void start()
