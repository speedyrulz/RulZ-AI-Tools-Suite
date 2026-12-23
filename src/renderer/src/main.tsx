import { StrictMode, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { applyThemeClass, initialTheme } from './lib/theme'
import './styles.css'

applyThemeClass(initialTheme)

// The same page serves the quick-launch box (the global shortcut's window, opened with ?view=quick). Each window loads
// only its own part: the box stays in memory for as long as the launcher runs, and needs none of the launcher's pages.
const quick = new URLSearchParams(location.search).get('view') === 'quick'

async function page(): Promise<ReactNode> {
  if (quick) {
    const { QuickLaunch } = await import('./quick/QuickLaunch')
    return <QuickLaunch />
  }
  const { App } = await import('./App')
  return <App />
}

void page().then((view) => createRoot(document.getElementById('root')!).render(<StrictMode>{view}</StrictMode>))
