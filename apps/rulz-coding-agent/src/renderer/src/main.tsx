import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { ErrorBoundary } from './components/ErrorBoundary'
import { Button } from './components/ui'
import './styles.css'

// The main process passes the saved look so the first paint matches it.
const initialTheme = new URLSearchParams(location.search).get('theme')
if (initialTheme === 'light' || initialTheme === 'dark') document.documentElement.classList.toggle('dark', initialTheme === 'dark')

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ErrorBoundary
      fallback={
        <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center text-sm">
          <p className="text-danger">Something went wrong and I could not show this window. A running task goes on.</p>
          <Button onClick={() => location.reload()}>Reload</Button>
        </div>
      }
    >
      <App />
    </ErrorBoundary>
  </StrictMode>
)
