// The rail at the left: the pages, a ring for what is running, and at the bottom the settings and the theme.
import { Cpu, Images, ImageUpscale, Moon, Settings, Sun, type LucideIcon } from 'lucide-react'
import { isActive, percent } from './lib/jobtext'
import type { Page, State, Store } from './store'
import markDark from './assets/mark.png'
import markLight from './assets/mark-light.png'

const PAGES: { id: Page; label: string; icon: LucideIcon }[] = [
  { id: 'upscale', label: 'Upscale', icon: ImageUpscale },
  { id: 'results', label: 'Results', icon: Images },
  { id: 'engine', label: 'Engine', icon: Cpu }
]

const ROUND = 2 * Math.PI * 26

/** share null: something runs, nobody knows how far it is. */
function Ring(props: { share: number | null; label: string; onClick(): void }): React.JSX.Element {
  const { share } = props
  return (
    <button type="button" className={`vu-ring${share === null ? ' is-busy' : ''}`} title={props.label} aria-label={props.label} onClick={props.onClick}>
      <span className={`rz-ring${share === null ? ' rz-ring--busy' : ''}`}>
        <svg viewBox="0 0 60 60" aria-hidden>
          <circle className="rz-ring__track" cx="30" cy="30" r="26" />
          <circle className="rz-ring__fill" cx="30" cy="30" r="26" transform="rotate(-90 30 30)" strokeDasharray={`${ROUND * (share === null ? 0.25 : Math.max(share, 0.005))} ${ROUND}`} />
        </svg>
        {share !== null && <span className="rz-ring__pct">{percent(share)}%</span>}
      </span>
    </button>
  )
}

export function Rail(props: { store: Store; s: State; theme: 'dark' | 'light' }): React.JSX.Element {
  const { store, s, theme } = props
  const { job, engine } = s.app
  const install = engine.status === 'installing' ? engine.install : null
  return (
    <header className="vu-rail">
      <div className="rz-rail rz-rail--icons">
        <div className="rz-brand"><img src={theme === 'light' ? markLight : markDark} alt="RulZ Video Upscaler" /></div>
        <nav className="rz-tabs" aria-label="Pages">
          {PAGES.map((p) => {
            const Icon = p.icon
            return (
              <button key={p.id} type="button" className="rz-tab vu-tab" aria-current={s.page === p.id ? 'page' : undefined} onClick={() => store.go(p.id)}>
                <Icon className="rz-icon" aria-hidden />
                <span>{p.label}</span>
              </button>
            )
          })}
        </nav>
        <div className="rz-rail__mid vu-rail__mid">
          {job && isActive(job) ? (
            <Ring share={job.state === 'running' ? job.progress : null} label={`${job.sourceName} is being rendered, ${percent(job.progress)} percent. Show it.`} onClick={() => store.go('upscale')} />
          ) : engine.status === 'installing' ? (
            <Ring share={install ? (install.step - 1) / install.steps : null} label="The engine is being installed. Show it." onClick={() => store.go('engine')} />
          ) : null}
        </div>
        <div className="rz-rail__foot">
          <button type="button" className="rz-iconbtn" data-tip="Settings" aria-label="Settings" aria-haspopup="dialog" onClick={() => store.openDialog({ kind: 'settings' })}><Settings className="rz-icon" aria-hidden /></button>
          <button type="button" className="rz-iconbtn" data-tip={theme === 'dark' ? 'Light theme' : 'Dark theme'} aria-label={theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme'} onClick={() => store.setSettings({ theme: theme === 'dark' ? 'light' : 'dark' })}>
            {theme === 'dark' ? <Sun className="rz-icon" aria-hidden /> : <Moon className="rz-icon" aria-hidden />}
          </button>
        </div>
      </div>
    </header>
  )
}
