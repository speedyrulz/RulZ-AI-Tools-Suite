import { useCallback, useEffect, useRef, useState } from 'react'
import { usePath } from './nav'
import { placeFromPath, PLACES } from './router'
import { useSnapshot } from './store'
import { chipModel, isStale, pillModel } from './pill'
import { applyTheme, otherTheme, readTheme, writeTheme, Theme } from './theme'
import { AppLink, BottomBar, Brand, MachineChip, Pill, SettingsMenu, Tabs } from './components'
import { HelpPanel } from './HelpPanel'
import { installHelpAddress, toggleHelp, useHelp } from './helpStore'
import { SearchLauncher, SearchPalette, SearchPhoneButton, useSearchKey } from './Search'
import { FirstRun } from './FirstRun'
import { openFirstRun, shouldShowFirstRun, useFirstRunOpen } from './firstRunModel'
import { useTrainEpoch } from './settingJump'
import { PlacePage } from './pages'
import { GpusPage } from './GpusPage'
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
import { SentFolders } from './SentFolders'
import * as I from './icons'
import { GpuBar } from './GpuBar'

export function App() {
  const path = usePath()
  const place = placeFromPath(path)
  const route = parseRoute(path)
  const snap = useSnapshot()
  const [theme, setTheme] = useState<Theme>(() => readTheme())
  const help = useHelp().open
  const firstRun = useFirstRunOpen()
  const trainEpoch = useTrainEpoch()
  const helpBtn = useRef<HTMLButtonElement>(null)
  useSearchKey()
  // the Help panel's place in the address (#help=...), and the first-run guide once per browser
  useEffect(() => installHelpAddress(), [])
  useEffect(() => {
    if (shouldShowFirstRun()) openFirstRun()
  }, [])

  const onSettings = route.page === 'settings'
  const onTrain = route.page === 'place' && place === 'train'
  // The Settings page belongs to no place: the top bar highlights none of them.
  const shownPlace = onSettings ? null : place
  useEffect(() => {
    document.title = `${onSettings ? 'Settings' : PLACES.find((p) => p.id === place)?.label ?? 'Train'} - RulZ AI Trainer`
  }, [place, onSettings])

  const pickTheme = useCallback((next: Theme) => {
    setTheme(next)
    applyTheme(next)
    writeTheme(next)
  }, [])
  const toggleTheme = () => pickTheme(otherTheme(theme))

  const stale = isStale(snap.state != null, snap.dropped)
  const loading = snap.state == null
  const pill = pillModel(snap.state)
  const chip = chipModel(snap.state)
  const rows = (snap.state?.machine?.rows ?? []).map((r) => `${r.label}: ${Math.round(r.free)} GB free of ${Math.round(r.total)}`).join('\n')

  return (
    <>
      <div className="rz-head">
      <header className="rz-top" role="banner">
        <Brand theme={theme} />
        <Tabs place={shownPlace} />
        <span className="grow" />
        <SearchLauncher />
        <Pill m={pill} stale={stale} loading={loading} />
        <div className="rz-top__right">
          {chip && <MachineChip c={chip} rows={rows} stale={stale} />}
          {chip?.cloud && (
            <AppLink href={SETTINGS_HREF} className="rz-iconbtn" title="Downloaded models: free disk space" label="Downloaded models: free disk space">
              <I.HardDrive className="rz-icon" aria-hidden />
            </AppLink>
          )}
          <SearchPhoneButton />
          <button ref={helpBtn} className="rz-iconbtn rz-help" aria-label="Help" aria-expanded={help} onClick={toggleHelp}>
            <I.Help className="rz-icon" aria-hidden />
          </button>
          <button className="rz-iconbtn rz-phone-only" aria-label="Help topics" aria-expanded={help} onClick={toggleHelp}>
            <I.Help className="rz-icon" aria-hidden />
          </button>
          <button className="rz-iconbtn" aria-label={theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme'} onClick={toggleTheme}>
            {theme === 'dark' ? <I.Sun className="rz-icon" aria-hidden /> : <I.Moon className="rz-icon" aria-hidden />}
          </button>
          <SettingsMenu />
        </div>
      </header>
      {/* the GPUs and memory on every page, under the top bar (the header and the bar share the grid's first row) */}
      <GpuBar />
      </div>
      <main id="rz-main" className={route.page === 'runs' || route.page === 'run' || route.page === 'compare' || onTrain ? 'rz-main--work' : undefined}>
        {snap.fatal && (
          <div className="rz-lost" role="alert">
            <span>Lost the connection. Reload the page.</span>
            <button className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => location.reload()}>Reload</button>
          </div>
        )}
        <SentFolders />
        {route.page === 'runs' && <RunsPage />}
        {route.page === 'run' && <RunPage key={route.id} id={route.id} view={route.view} />}
        {route.page === 'settings' && <SettingsPage />}
        {route.page === 'compare' && !route.test && !route.badTest && <ComparePage />}
        {route.page === 'compare' && route.badTest && <NoSuchTest />}
        {route.page === 'compare' && route.test && <TestPage key={`${route.test.where}/${route.test.id}`} where={route.test.where} id={route.test.id} />}
        {onTrain && <TrainPage key={trainEpoch} />}
        {route.page === 'place' && place === 'gpus' && <GpusPage />}
        {route.page === 'place' && place === 'datasets' && <DatasetsRoute path={path} />}
        {route.page === 'place' && !onTrain && place !== 'gpus' && place !== 'datasets' && <PlacePage place={place} pill={pill} showRun={false} stale={stale} loading={loading} />}
      </main>
      {help && <HelpPanel returnFocus={helpBtn} />}
      <SearchPalette />
      {firstRun && <FirstRun theme={theme} onTheme={pickTheme} />}
      <BottomBar place={shownPlace} />
      <Toasts />
      <ModelCleanupHost />
    </>
  )
}
