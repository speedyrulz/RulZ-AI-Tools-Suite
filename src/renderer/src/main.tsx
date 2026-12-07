import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { applyThemeClass, initialTheme } from './lib/theme'
import { QuickLaunch } from './quick/QuickLaunch'
import './styles.css'

applyThemeClass(initialTheme)

// The same page serves the quick-launch box (the global shortcut's window, opened with ?view=quick).
const quick = new URLSearchParams(location.search).get('view') === 'quick'

createRoot(document.getElementById('root')!).render(<StrictMode>{quick ? <QuickLaunch /> : <App />}</StrictMode>)
