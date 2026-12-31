import { ArrowUpFromLine, ChevronDown, Cpu, FileText, LoaderCircle, MemoryStick, Moon, Sun } from 'lucide-react'
import { isBasalt, isLlamaInstance } from '@shared/basalt'
import { SAVING_CHATS_STAGE } from '@shared/defaults'
import type { LoadedInstance } from '@shared/types'
import { cn, formatBytes, formatMemoryUse, runningPercent } from '../../lib/format'
import { isDarkTheme, useApp } from '../../stores/app'
import { useModels } from '../../stores/models'
import { BasaltBadge } from '../models/BasaltBadge'
import { CostChip } from '../remote/CostChip'
import { OpenRouterChip } from '../cloud/CloudChip'
import { CloudBadge, HostBadge } from '../remote/HostBadge'
import { IconButton, Kbd, ProgressBar, Tooltip } from '../ui'

export function TopBar() {
  const instances = useModels((s) => s.instances)
  const activeModelId = useModels((s) => s.activeModelId)
  const openPicker = useApp((s) => s.openPicker)
  const active = instances.find((i) => i.modelId === activeModelId)

  return (
    <header className="flex h-14 shrink-0 items-center gap-3 border-b border-border bg-panel px-4">
      <div className="flex min-w-0 flex-1 items-center gap-2">
        <button
          onClick={() => openPicker()}
          // The model's whole name, for when the box is too narrow to show it.
          title={active?.modelName}
          // In a narrow window the box gives way, so that the loaded model's Eject and the chips beside it stay in reach.
          className="flex h-9 max-w-[460px] min-w-[min(300px,max(100%_-_13.75rem,6.5rem))] shrink-4 items-center gap-2.5 overflow-hidden rounded-lg border border-border bg-panel-2 px-3 text-left transition-colors hover:border-accent/60"
        >
          {active?.status === 'loading' ? (
            <LoaderCircle size={15} className="shrink-0 animate-spin text-accent" />
          ) : (
            <span className={cn('size-2 shrink-0 rounded-full', active?.status === 'ready' ? 'bg-ok' : 'bg-faint/50')} />
          )}
          <span className={cn('min-w-0 flex-1 truncate text-[13px]', !active && 'text-muted')}>
            {active ? active.modelName : 'Select a model to load'}
          </span>
          {active?.host && <HostBadge host={active.host} reconnecting={active.reconnecting} compact />}
          {active?.cloud && <CloudBadge compact />}
          {active && isBasalt(active) && <BasaltBadge compact />}
          <span className="shrink-0 max-xl:hidden">
            <Kbd>Ctrl+L</Kbd>
          </span>
          <ChevronDown size={14} className="shrink-0 text-faint" />
        </button>
        <div className="flex min-w-0 items-center gap-1.5 overflow-x-auto">
          {instances.map((i) => (
            <InstanceChip key={i.instanceId} inst={i} active={i.modelId === activeModelId} />
          ))}
        </div>
      </div>
      <CostChip />
      <OpenRouterChip />
      <HardwareMeters />
      <ThemeToggle />
    </header>
  )
}

function ThemeToggle() {
  const theme = useApp((s) => s.settings?.theme ?? 'dark')
  const setTheme = useApp((s) => s.setTheme)
  const dark = isDarkTheme(theme)
  return (
    <IconButton label={dark ? 'Switch to light mode' : 'Switch to dark mode'} onClick={() => void setTheme(dark ? 'light' : 'dark')}>
      {dark ? <Sun size={17} /> : <Moon size={17} />}
    </IconButton>
  )
}

function InstanceChip({ inst, active }: { inst: LoadedInstance; active: boolean }) {
  const setActive = useModels((s) => s.setActive)
  const unload = useModels((s) => s.unload)
  const setMoeCache = useModels((s) => s.setMoeCache)
  const moeBusy = useModels((s) => s.moeBusy.includes(inst.instanceId))
  const showLog = useApp((s) => s.showLog)
  const loading = inst.status === 'loading'
  const cache = inst.status === 'ready' && isLlamaInstance(inst) ? inst.moeCache : undefined
  const freed = cache?.state === 'released'

  return (
    <div
      className={cn(
        'group flex h-9 min-w-34 items-center gap-1 rounded-lg border pr-1 pl-2.5 text-xs transition-colors',
        active ? 'border-accent/50 bg-accent-soft/60' : 'border-border bg-panel-2'
      )}
    >
      <button title={inst.modelName} className="flex max-w-56 min-w-0 flex-col items-start overflow-hidden" onClick={() => setActive(inst.modelId)}>
        <span className="flex max-w-full items-center gap-1.5">
          <span className="truncate font-medium">{inst.modelName}</span>
          {inst.host && <HostBadge host={inst.host} reconnecting={inst.reconnecting} compact />}
          {inst.cloud && <CloudBadge compact />}
          {isBasalt(inst) && <BasaltBadge compact />}
        </span>
        {loading ? (
          <span className="flex w-40 max-w-full items-center gap-1.5 text-xs text-muted">
            <ProgressBar value={inst.progress} className="flex-1" />
            {runningPercent(inst.progress)}%
          </span>
        ) : (
          <span className="max-w-full truncate text-xs text-muted">
            {inst.status === 'stopping' ? (inst.cloud ? 'Disconnecting…' : inst.stage === SAVING_CHATS_STAGE ? `${SAVING_CHATS_STAGE}…` : 'Unloading…') : `${inst.cloud ? 'OpenRouter · ' : ''}${inst.contextLength ? `${inst.contextLength.toLocaleString()} ctx` : 'Ready'}${inst.hasVision ? ' · vision' : ''}${freed ? ' · VRAM freed' : ''}`}
          </span>
        )}
      </button>
      {cache && (
        <IconButton
          size="sm"
          className="shrink-0"
          label={moeBusy ? (freed ? 'Taking VRAM back…' : 'Freeing VRAM…') : freed ? 'Take VRAM back' : `Free VRAM (${formatBytes(cache.configuredMiB * 1024 ** 2)})`}
          active={freed}
          disabled={moeBusy}
          onClick={() => void setMoeCache(inst.instanceId, freed ? 'restore' : 'release')}
        >
          {moeBusy ? <LoaderCircle size={13} className="animate-spin" /> : <MemoryStick size={13} />}
        </IconButton>
      )}
      {!inst.cloud && (
        <IconButton size="sm" className="shrink-0" label="Server log" onClick={() => showLog(inst.instanceId)}>
          <FileText size={13} />
        </IconButton>
      )}
      <IconButton size="sm" className="shrink-0" label={loading ? (inst.cloud ? 'Cancel connecting' : 'Cancel loading') : inst.cloud ? 'Disconnect' : 'Eject'} onClick={() => void unload(inst.instanceId)} disabled={inst.status === 'stopping'}>
        <ArrowUpFromLine size={14} />
      </IconButton>
    </div>
  )
}

function HardwareMeters() {
  const hw = useModels((s) => s.hardware)
  if (!hw) return null
  return (
    <div className={cn('flex shrink-0 items-center gap-4', hw.gpus.length > 2 && 'max-xl:gap-2')}>
      {/* With three or more GPUs, a narrow window needs the room for the model picker. */}
      {hw.gpus.map((g) => (
        <Meter
          key={g.index}
          label={`GPU${g.index}`}
          title={`${g.name} · ${g.utilPct}% utilisation`}
          used={g.memUsedMiB * 1024 * 1024}
          total={g.memTotalMiB * 1024 * 1024}
        />
      ))}
      <Meter label="RAM" icon={<Cpu size={11} />} used={hw.ramUsedBytes} total={hw.ramTotalBytes} />
    </div>
  )
}

function Meter({ label, title, used, total, icon }: { label: string; title?: string; used: number; total: number; icon?: React.ReactNode }) {
  const frac = total ? used / total : 0
  return (
    <Tooltip content={title ?? label}>
      {/* 120px, and wider only where the text needs it: nothing wraps or lies over its neighbour. */}
      <div className="min-w-30 text-xs/[15px] whitespace-nowrap text-muted">
        <div className="mb-1 flex items-center justify-between gap-1.5">
          <span className="flex items-center gap-1 font-medium">
            {icon}
            {label}
          </span>
          <span className="tabular-nums">{formatMemoryUse(used, total)}</span>
        </div>
        <div className="h-1 overflow-hidden rounded-full bg-track">
          <div
            className={cn('h-full rounded-full', frac > 0.92 ? 'bg-danger' : frac > 0.75 ? 'bg-warn' : 'bg-accent')}
            style={{ width: `${Math.round(frac * 100)}%` }}
          />
        </div>
      </div>
    </Tooltip>
  )
}
