import { useCallback, useEffect, useRef, useState } from 'react'
import { usePath } from './nav'
import { placeFromPath, PLACES } from './router'
import { useSnapshot } from './store'
import { chipModel, isStale, pillModel } from './pill'
import { applyTheme, otherTheme, readTheme, writeTheme, Theme } from './theme'
import { AppLink, BottomBar, Brand, HelpPanel, MachineChip, Pill, SearchBox, SettingsMenu, Tabs } from './components'
import { PlacePage } from './pages'
import { RunsPage } from './RunsPage'
import { RunPage } from './RunPage'
import { ComparePage } from './ComparePage'
import { NoSuchTest, TestPage } from './TestPage'
import { Toasts } from './Toasts'
import { SettingsPage } from './SettingsPage'
import { TrainPage } from './TrainPage'
import { DatasetsRoute } from './DatasetsPage'
import { parseRoute, SETTINGS_HREF } from './route'
import { ModelCleanupHost } from './ModelsPanel'
import * as I from './icons'

export function App() {
  const path = usePath()
  const place = placeFromPath(path)
  const route = parseRoute(path)
  const snap = useSnapshot()
  const [theme, setTheme] = useState<Theme>(() => readTheme())
  const [help, setHelp] = useState(false)
  const closeHelp = useCallback(() => setHelp(false), [])
  const helpBtn = useRef<HTMLButtonElement>(null)

  const onSettings = route.page === 'settings'
  const onTrain = route.page === 'place' && place === 'train'
  // The Settings page belongs to no place: the top bar highlights none of them.
  const shownPlace = onSettings ? null : place
  useEffect(() => {
    document.title = `${onSettings ? 'Settings' : PLACES.find((p) => p.id === place)?.label ?? 'Train'} - RulZ AI Trainer`
  }, [place, onSettings])

  const toggleTheme = () => {
    const next = otherTheme(theme)
    setTheme(next)
    applyTheme(next)
    writeTheme(next)
  }

  const stale = isStale(snap.state != null, snap.dropped)
  const loading = snap.state == null
  const pill = pillModel(snap.state)
  const chip = chipModel(snap.state)
  const rows = (snap.state?.machine?.rows ?? []).map((r) => `${r.label}: ${Math.round(r.free)} GB free of ${Math.round(r.total)}`).join('\n')

  return (
    <>
      <header className="rz-top" role="banner">
        <Brand theme={theme} />
        <Tabs place={shownPlace} />
        <span className="grow" />
        <SearchBox />
        <Pill m={pill} stale={stale} loading={loading} />
        <div className="rz-top__right">
          {chip && <MachineChip c={chip} rows={rows} stale={stale} />}
          {chip?.cloud && (
            <AppLink href={SETTINGS_HREF} className="rz-iconbtn" title="Downloaded models: free disk space" label="Downloaded models: free disk space">
              <I.HardDrive className="rz-icon" aria-hidden />
            </AppLink>
          )}
          <button ref={helpBtn} className="rz-iconbtn rz-help" aria-label="Help" aria-expanded={help} onClick={() => setHelp(!help)}>
            <I.Help className="rz-icon" aria-hidden />
          </button>
          <button className="rz-iconbtn" aria-label={theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme'} onClick={toggleTheme}>
            {theme === 'dark' ? <I.Sun className="rz-icon" aria-hidden /> : <I.Moon className="rz-icon" aria-hidden />}
          </button>
          <SettingsMenu />
        </div>
      </header>
      <main id="rz-main" className={route.page === 'runs' || route.page === 'run' || route.page === 'compare' || onTrain ? 'rz-main--work' : undefined}>
        {snap.fatal && (
          <div className="rz-lost" role="alert">
            <span>Lost the connection. Reload the page.</span>
            <button className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => location.reload()}>Reload</button>
          </div>
        )}
        {route.page === 'runs' && <RunsPage />}
        {route.page === 'run' && <RunPage key={route.id} id={route.id} view={route.view} />}
        {route.page === 'settings' && <SettingsPage />}
        {route.page === 'compare' && !route.test && !route.badTest && <ComparePage />}
        {route.page === 'compare' && route.badTest && <NoSuchTest />}
        {route.page === 'compare' && route.test && <TestPage key={`${route.test.where}/${route.test.id}`} where={route.test.where} id={route.test.id} />}
        {onTrain && <TrainPage />}
        {route.page === 'place' && place === 'datasets' && <DatasetsRoute path={path} />}
        {route.page === 'place' && !onTrain && place !== 'datasets' && <PlacePage place={place} pill={pill} showRun={false} stale={stale} loading={loading} />}
      </main>
      {help && <HelpPanel onClose={closeHelp} returnFocus={helpBtn} />}
      <BottomBar place={shownPlace} />
      <Toasts />
      <ModelCleanupHost />
    </>
  )
}
