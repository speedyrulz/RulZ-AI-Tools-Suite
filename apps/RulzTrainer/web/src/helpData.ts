// What the help and search parts read from the Train page's data, outside the Train page: the settings list, its layout and
// the draft (only read), plus the calls for a setting's text.
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from 'react'
import { fetchSetting, fetchTopic, fetchTopics, type SettingHelp, type TopicBody, type TopicInfo } from './helpStore'
import { performJump, planJump, type JumpPlan } from './settingJump'
import { draftStore, useSchema } from './trainData'
import type { Layout } from './trainModel'
import type { Draft, Schema } from './trainTypes'

export interface TrainData {
  schema: Schema | null
  layout: Layout | null
  draft: Draft | null
}

/** The settings list, its layout and the held draft. The draft is asked for once when none is held. */
export function useTrainData(wantDraft = true): TrainData {
  const { schema, layout } = useSchema()
  const snap = useSyncExternalStore(draftStore.subscribe, draftStore.getSnapshot)
  // a draft held from earlier (the Train page left, another tab changed it) is read again whenever this is shown
  useEffect(() => {
    if (wantDraft) void draftStore.load()
  }, [wantDraft])
  return { schema, layout, draft: snap.draft ?? null }
}

/** Setting key -> label, for the lists of settings in the help. */
export function useSettingLabels(schema: Schema | null): Map<string, string> {
  return useMemo(() => new Map((schema?.settings ?? []).map((s) => [s.key, s.label || s.key])), [schema])
}

export function useJump(data: TrainData): { plan: (key: string) => JumpPlan | null; go: (key: string) => Promise<boolean> } {
  const { layout, schema, draft } = data
  const plan = useCallback((key: string) => planJump(layout, schema, draft, key), [layout, schema, draft])
  const go = useCallback((key: string) => performJump(layout, schema, draft, key), [layout, schema, draft])
  return { plan, go }
}

export type Loadable<T> = { state: 'loading' } | { state: 'ready'; data: T } | { state: 'none' } | { state: 'error'; message: string }

const msg = (e: unknown): string => (e instanceof Error ? e.message : 'The request failed')

function useLoad<T>(make: () => Promise<T | null>, deps: unknown[]): Loadable<T> & { retry: () => void } {
  const [st, setSt] = useState<Loadable<T>>({ state: 'loading' })
  const [again, setAgain] = useState(0)
  useEffect(() => {
    let dead = false
    setSt({ state: 'loading' })
    make().then(
      (d) => { if (!dead) setSt(d == null ? { state: 'none' } : { state: 'ready', data: d }) },
      (e: unknown) => { if (!dead) setSt({ state: 'error', message: msg(e) }) }
    )
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, again])
  return { ...st, retry: () => setAgain((n) => n + 1) }
}

export const useTopics = () => useLoad<TopicInfo[]>(() => fetchTopics(), [])
export const useTopicBody = (id: string) =>
  useLoad<TopicBody>(() => fetchTopic(id).catch((e: unknown) => { if ((e as { status?: number }).status === 404) return null; throw e }), [id])
export const useSettingHelp = (key: string) => useLoad<SettingHelp>(() => fetchSetting(key), [key])
