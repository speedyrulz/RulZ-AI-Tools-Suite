import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { CrashScreen } from './components/CrashScreen'
import { useRecent } from './stores/recent'
import './styles.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <CrashScreen>
      <App />
    </CrashScreen>
  </StrictMode>
)

// The other pages, once the project list is on screen (loading them earlier would hold it up), or after a while without
// one (no computer yet, or not reachable). A tap that comes first loads its page itself.
const loadPages = (): void => {
  off()
  clearTimeout(timer)
  void import('./pages/Workspace').catch(() => undefined)
  void import('./pages/Settings').catch(() => undefined)
}
const timer = setTimeout(loadPages, 3000)
const off = useRecent.subscribe(() => {
  off()
  requestAnimationFrame(() => setTimeout(loadPages))
})
