import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import './styles.css'

// The main process passes the saved look so the first paint matches it.
const initialTheme = new URLSearchParams(location.search).get('theme')
if (initialTheme === 'light' || initialTheme === 'dark') document.documentElement.classList.toggle('dark', initialTheme === 'dark')

async function start(): Promise<void> {
  // Without the preload (a plain browser) the page runs on canned data.
  if (!window.studio) {
    const { createFakeStudio } = await import('./dev/fakeStudio')
    const { RENTAL_SCENARIOS } = await import('./dev/fakeRental')
    // ?rental=ready|installing|ask|stopped|unresolved|none ... puts the rental page in that state
    const query = new URLSearchParams(location.search)
    const asked = query.get('rental')
    const rental = RENTAL_SCENARIOS.find((s) => s === asked)
    // ?upscaler=list fills the list of clips being upscaled, ?upscaler=missing is a PC without RulZ Video Upscaler
    const upscaler = query.get('upscaler')
    const fake = createFakeStudio({ withVideo: true, withExtended: true, withUpscales: upscaler === 'list', noUpscaler: upscaler === 'missing', ...(rental ? { rental } : {}) })
    fake.fake.startAuto(1500)
    window.studio = fake
  }
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <App />
    </StrictMode>
  )
}

void start()
