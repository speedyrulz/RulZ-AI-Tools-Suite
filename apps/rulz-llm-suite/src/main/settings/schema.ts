import { z } from 'zod'
import { clampScale } from '@shared/adapters'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING, DEFAULT_SETTINGS } from '@shared/defaults'
import type { EngineBuildRecord } from '@shared/engineUpdate'
import { cleanModelRules } from '@shared/modelRules'
import { GITHUB_REPO } from '@shared/basalt'
import { PYTHON_TIMEOUT_MAX, PYTHON_TIMEOUT_MIN } from '@shared/python'
import { RAG_BUDGET_MAX, RAG_BUDGET_MIN, RAG_TOPK_MAX } from '@shared/rag'
import { APP_MODES, modeDefaultsEmpty, type AllModeDefaults, type ModeDefaults, type ModelModeDefaults } from '@shared/modes'
import { KV_CACHE_TYPES, REASONING_EFFORTS, type AppSettings, type FolderProject, type FolderProjectEntry, type LoadAdapter, type LoadConfig, type Preset, type SamplingParams } from '@shared/types'

// Every field falls back to its default on its own, so one bad value never resets the rest.
const L = DEFAULT_LOAD_CONFIG
/** A whole number: a typed fraction is rounded, so it does not cost the setting. `limits` adds the range. */
const whole = (limits: (n: z.ZodNumber) => z.ZodNumber = (n) => n) => z.number().transform(Math.round).pipe(limits(z.number().int()))
/** At most `max` texts: a longer list keeps its first ones instead of being replaced by the default. */
const texts = (max: number) => z.array(z.string()).transform((list) => list.slice(0, max))
const kvType = z.enum(KV_CACHE_TYPES as [string, ...string[]])
const posIntOrNull = whole((n) => n.positive()).nullable()
const gpuIndex = whole((n) => n.min(0).max(63))
const B = L.basalt

/** Most adapters one model can load. */
export const MAX_ADAPTERS = 16

/** One adapter entry: bad entries are dropped, the strength is clamped, later duplicates of an id are dropped. */
function cleanAdapters(raw: unknown): LoadAdapter[] {
  if (!Array.isArray(raw)) return []
  const out: LoadAdapter[] = []
  for (const e of raw) {
    const id = (e as { id?: unknown } | null)?.id
    if (typeof id !== 'string' || !id || out.some((o) => o.id === id)) continue
    out.push({ id, scale: clampScale((e as { scale?: unknown }).scale) })
    if (out.length >= MAX_ADAPTERS) break
  }
  return out
}

/** A chat's adapter strengths: null (use the model's defaults) or a cleaned list. Never throws. */
export function parseChatAdapters(raw: unknown): LoadAdapter[] | null {
  return Array.isArray(raw) ? cleanAdapters(raw) : null
}

export const loadConfigSchema = z.object({
  contextLength: posIntOrNull.catch(L.contextLength),
  gpuLayers: z.union([z.literal('auto'), z.literal('all'), whole((n) => n.min(0))]).catch(L.gpuLayers),
  cpuMoe: z.union([z.literal('off'), z.literal('all'), whole((n) => n.min(1))]).catch(L.cpuMoe),
  moeCache: z.boolean().catch(L.moeCache),
  moeCacheKeep: z.boolean().catch(L.moeCacheKeep),
  overrideTensors: z.string().catch(L.overrideTensors),
  splitMode: z.enum(['auto', 'single', 'custom', 'fill']).catch(L.splitMode),
  mainGpu: whole((n) => n.min(0)).catch(L.mainGpu),
  tensorSplit: z.string().catch(L.tensorSplit),
  fillLimitGb: z.number().min(0.5).max(1024).nullable().catch(L.fillLimitGb),
  flashAttention: z.enum(['auto', 'on', 'off']).catch(L.flashAttention),
  cacheTypeK: kvType.catch(L.cacheTypeK),
  cacheTypeV: kvType.catch(L.cacheTypeV),
  threads: posIntOrNull.catch(L.threads),
  batchSize: posIntOrNull.catch(L.batchSize),
  ubatchSize: posIntOrNull.catch(L.ubatchSize),
  useMmap: z.boolean().catch(L.useMmap),
  useMlock: z.boolean().catch(L.useMlock),
  useMmproj: z.boolean().catch(L.useMmproj),
  mmprojOnCpu: z.boolean().catch(L.mmprojOnCpu),
  useDraft: z.boolean().catch(L.useDraft),
  draftFile: z.string().min(1).nullable().catch(L.draftFile),
  draftTokens: z.union([z.literal('auto'), whole((n) => n.min(1).max(64))]).nullable().catch(L.draftTokens),
  draftMinTokens: whole((n) => n.min(0).max(64)).nullable().catch(L.draftMinTokens),
  draftPMin: z.number().min(0).max(1).nullable().catch(L.draftPMin),
  draftSampling: z.enum(['auto', 'greedy', 'probabilistic']).catch(L.draftSampling),
  draftGpu: z.enum(['auto', 'gpu', 'cpu']).catch(L.draftGpu),
  ngramSuffix: z.boolean().catch(L.ngramSuffix),
  decensor: z.enum(['off', 'auto', 'file']).catch(L.decensor),
  decensorFile: z.string().min(1).max(1000).nullable().catch(L.decensorFile),
  decensorStrength: z.number().min(0.1).max(2).catch(L.decensorStrength),
  draftCacheTypeK: kvType.catch(L.draftCacheTypeK),
  draftCacheTypeV: kvType.catch(L.draftCacheTypeV),
  seed: whole().nullable().catch(L.seed),
  chatTemplateFile: z.string().catch(L.chatTemplateFile),
  engineDir: z.string().max(1000).catch(L.engineDir),
  thinking: z.enum(['auto', 'on', 'off']).catch(L.thinking),
  reasoningEffort: z.enum(REASONING_EFFORTS as [string, ...string[]]).catch(L.reasoningEffort),
  thinkingBudget: whole((n) => n.min(0).max(1_000_000)).nullable().catch(L.thinkingBudget),
  parallel: whole((n) => n.min(1).max(64)).catch(L.parallel),
  extraArgs: z.string().catch(L.extraArgs),
  adapters: z.unknown().transform(cleanAdapters).catch([]),
  sampling: z
    .object({
      temperature: z.number().min(0).max(5).nullable().catch(null),
      topK: whole((n) => n.min(0)).nullable().catch(null),
      topP: z.number().min(0).max(1).nullable().catch(null),
      minP: z.number().min(0).max(1).nullable().catch(null),
      repeatPenalty: z.number().min(0).max(5).nullable().catch(null),
      presencePenalty: z.number().min(-2).max(2).nullable().catch(null),
      dryMultiplier: z.number().min(0).max(5).nullable().catch(null),
      dryBase: z.number().min(1).max(10).nullable().catch(null),
      dryAllowedLength: whole((n) => n.min(1).max(1000)).nullable().catch(null),
      dryPenaltyLastN: whole((n) => n.min(-1)).nullable().catch(null),
      drySequenceBreakers: texts(64).nullable().catch(null),
      xtcProbability: z.number().min(0).max(1).nullable().catch(null),
      xtcThreshold: z.number().min(0).max(1).nullable().catch(null),
      override: z.boolean().catch(false)
    })
    .catch(L.sampling),
  basalt: z
    .object({
      gpu: gpuIndex.nullable().catch(B.gpu),
      moreGpus: z.array(gpuIndex).max(8).transform((list) => [...new Set(list)]).catch(B.moreGpus),
      gpuMode: z.enum(['peer', 'split', 'tensor']).catch(B.gpuMode),
      kv: z.string().regex(/^[a-z0-9]{2,12}$/).catch(B.kv),
      drafter: z.enum(['auto', 'off', 'dmtp', 'dflash2', 'mtp']).catch(B.drafter),
      draftWindow: whole((n) => n.min(2).max(32)).nullable().catch(B.draftWindow),
      suffixDraft: z.boolean().catch(B.suffixDraft),
      vision: z.enum(['dynamic', 'gpu', 'cpu', 'off']).catch(B.vision),
      vramReserveMiB: whole((n) => n.min(256).max(65536)).nullable().catch(B.vramReserveMiB),
      ramReserveMiB: whole((n) => n.min(0).max(1048576)).nullable().catch(B.ramReserveMiB),
      expertRamGiB: whole((n) => n.min(1).max(4096)).nullable().catch(B.expertRamGiB),
      conversationCacheMiB: whole((n) => n.min(0).max(1048576)).catch(B.conversationCacheMiB)
    })
    .catch({ ...B, moreGpus: [] })
})

const S = DEFAULT_SAMPLING
export const samplingSchema = z.object({
  temperature: z.number().min(0).max(5).catch(S.temperature),
  topK: whole((n) => n.min(0)).catch(S.topK),
  topP: z.number().min(0).max(1).catch(S.topP),
  minP: z.number().min(0).max(1).catch(S.minP),
  repeatPenalty: z.number().min(0).catch(S.repeatPenalty),
  presencePenalty: z.number().catch(S.presencePenalty),
  frequencyPenalty: z.number().catch(S.frequencyPenalty),
  dryMultiplier: z.number().min(0).max(5).catch(S.dryMultiplier),
  dryBase: z.number().min(1).max(10).catch(S.dryBase),
  dryAllowedLength: whole((n) => n.min(1).max(1000)).catch(S.dryAllowedLength),
  dryPenaltyLastN: whole((n) => n.min(-1)).catch(S.dryPenaltyLastN),
  drySequenceBreakers: texts(64).catch(S.drySequenceBreakers),
  xtcProbability: z.number().min(0).max(1).catch(S.xtcProbability),
  xtcThreshold: z.number().min(0).max(1).catch(S.xtcThreshold),
  avoidWords: texts(500).catch(S.avoidWords),
  avoidStrength: z.number().min(0).max(100).catch(S.avoidStrength),
  maxTokens: posIntOrNull.catch(S.maxTokens),
  stop: z.array(z.string()).catch(S.stop),
  seed: whole().nullable().catch(S.seed),
  jsonSchema: z.string().catch(S.jsonSchema),
  thinking: z.enum(['auto', 'on', 'off']).catch(S.thinking),
  reasoningEffort: z.enum(REASONING_EFFORTS as [string, ...string[]]).catch(S.reasoningEffort),
  thinkingBudget: whole((n) => n.min(0)).nullable().catch(S.thinkingBudget),
  thinkingBudgetMessage: z.string().catch(S.thinkingBudgetMessage)
})

const D = DEFAULT_SETTINGS
export const settingsSchema = z.object({
  modelsDir: z.string().catch(D.modelsDir),
  enginePath: z.string().catch(D.enginePath),
  theme: z.enum(['dark', 'light', 'system']).catch(D.theme),
  themeChosen: z.boolean().catch(D.themeChosen),
  unloadPreviousOnLoad: z.boolean().catch(D.unloadPreviousOnLoad),
  checkModelUpdates: z.boolean().catch(D.checkModelUpdates),
  web: z
    .object({
      enabled: z.boolean().catch(D.web.enabled),
      provider: z.enum(['duckduckgo', 'brave', 'searxng']).catch(D.web.provider),
      searxngUrl: z.string().max(500).catch(D.web.searxngUrl),
      allowLocal: z.boolean().catch(D.web.allowLocal)
    })
    .catch(D.web),
  python: z
    .object({
      enabled: z.boolean().catch(D.python.enabled),
      timeoutSeconds: whole((n) => n.min(PYTHON_TIMEOUT_MIN).max(PYTHON_TIMEOUT_MAX)).catch(D.python.timeoutSeconds)
    })
    .catch(D.python),
  rag: z
    .object({
      embeddingModelId: z.string().max(2000).nullable().catch(D.rag.embeddingModelId),
      gpuLayers: whole((n) => n.min(0).max(999)).catch(D.rag.gpuLayers),
      topK: whole((n) => n.min(1).max(RAG_TOPK_MAX)).catch(D.rag.topK),
      budgetTokens: whole((n) => n.min(RAG_BUDGET_MIN).max(RAG_BUDGET_MAX)).catch(D.rag.budgetTokens),
      allowCloud: z.boolean().catch(D.rag.allowCloud)
    })
    .catch(D.rag),
  voice: z
    .object({
      whisperServer: z.string().max(2000).catch(D.voice.whisperServer),
      whisperModel: z.string().max(2000).catch(D.voice.whisperModel),
      language: z.string().regex(/^(auto|[a-z]{2,3})$/).catch(D.voice.language),
      whisperGpu: z.boolean().catch(D.voice.whisperGpu),
      ttsModel: z.string().max(2000).catch(D.voice.ttsModel),
      ttsVocoder: z.string().max(2000).catch(D.voice.ttsVocoder),
      ttsGpuLayers: whole((n) => n.min(0).max(999)).catch(D.voice.ttsGpuLayers),
      autoRead: z.boolean().catch(D.voice.autoRead)
    })
    .catch(D.voice),
  defaultLoadConfig: loadConfigSchema.catch(D.defaultLoadConfig),
  defaultSampling: samplingSchema.catch(D.defaultSampling),
  defaultSystemPrompt: z.string().catch(D.defaultSystemPrompt),
  contextOverflow: z.enum(['stop', 'truncateMiddle']).catch(D.contextOverflow),
  expandThinking: z.boolean().catch(D.expandThinking),
  keepThinkingOpen: z.boolean().catch(D.keepThinkingOpen),
  rightPanelOpen: z.boolean().catch(D.rightPanelOpen),
  minimizeToTray: z.boolean().catch(D.minimizeToTray),
  closeToTray: z.boolean().catch(D.closeToTray),
  notifyWhenDone: z.boolean().catch(D.notifyWhenDone),
  writingRoot: z.string().catch(D.writingRoot),
  guidedModels: z
    .object({ planModelId: z.string().catch(''), writingModelId: z.string().catch('') })
    .catch(D.guidedModels),
  phoneEnabled: z.boolean().catch(D.phoneEnabled),
  phonePort: whole((n) => n.min(1).max(65535)).catch(D.phonePort),
  phoneToken: z.string().catch(D.phoneToken),
  toolsEnabled: z.boolean().catch(D.toolsEnabled),
  confirmToolCalls: z.boolean().catch(D.confirmToolCalls),
  allowedTools: z.array(z.string()).catch(D.allowedTools),
  disabledTools: z.array(z.string()).catch(D.disabledTools),
  toolMode: z.enum(['auto', 'all', 'dynamic']).catch(D.toolMode),
  toolBudgetTokens: whole((n) => n.min(500).max(200000)).catch(D.toolBudgetTokens),
  compactToolResults: z.boolean().catch(D.compactToolResults),
  keepFullToolResults: whole((n) => n.min(0).max(100)).catch(D.keepFullToolResults),
  apiServer: z
    .object({
      autoStart: z.boolean().catch(D.apiServer.autoStart),
      port: whole((n) => n.min(1).max(65535)).catch(D.apiServer.port),
      bind: z.enum(['localhost', 'lan']).catch(D.apiServer.bind),
      apiKey: z.string().catch(D.apiServer.apiKey),
      cors: z.boolean().catch(D.apiServer.cors),
      idleUnloadMinutes: z.number().min(0).max(100000).catch(D.apiServer.idleUnloadMinutes),
      defaultModelId: z.string().catch(D.apiServer.defaultModelId),
      unknownModelFallback: z.boolean().catch(D.apiServer.unknownModelFallback),
      autoUnloadIdle: z.boolean().optional().catch(false),
      answerRoom: z.boolean().optional().catch(true),
      modelMap: z.unknown().transform(cleanModelRules).catch([])
    })
    .catch({ ...D.apiServer, modelMap: [] }),
  basalt: z
    .object({
      folder: z.string().max(2000).catch(D.basalt.folder),
      repo: z.string().regex(GITHUB_REPO).catch(D.basalt.repo)
    })
    .catch(D.basalt),
  promptCache: z
    .object({
      enabled: z.boolean().catch(D.promptCache.enabled),
      maxGB: z.number().min(1).max(10000).catch(D.promptCache.maxGB)
    })
    .catch(D.promptCache),
  re: z
    .object({
      modelId: z.string().catch(D.re.modelId),
      kitDir: z.string().catch(D.re.kitDir),
      collect: z.boolean().catch(D.re.collect),
      autoApproveStatic: z.boolean().catch(D.re.autoApproveStatic),
      maxToolRounds: whole((n) => n.min(1).max(500)).catch(D.re.maxToolRounds),
      toolBudgetTokens: whole((n) => n.min(500).max(200000)).catch(D.re.toolBudgetTokens),
      recordApi: z.boolean().catch(D.re.recordApi),
      cloneMaxToolRounds: whole((n) => n.min(1).max(2000)).catch(D.re.cloneMaxToolRounds),
      skills: z.boolean().catch(D.re.skills),
      triage: z.boolean().catch(D.re.triage),
      skillsDir: z.string().catch(D.re.skillsDir),
      practiceSkills: z.boolean().catch(D.re.practiceSkills)
    })
    .catch(D.re),
  engineBuilds: z.unknown().transform(parseEngineBuilds).catch([]),
  previousEngineDir: z.string().catch(D.previousEngineDir)
})

const engineBuildSchema = z.object({
  dir: z.string().min(1),
  exeDir: z.string().min(1),
  build: z.number().int().min(0),
  commit: z.string().catch(''),
  createdAt: z.number().catch(0),
  state: z.enum(['building', 'ready', 'failed', 'cancelled']),
  cmakeArgs: z.array(z.string()).catch([]),
  note: z.string().catch('')
})

/** The updater's build records: a bad entry is dropped on its own, so it never costs the others. */
export function parseEngineBuilds(raw: unknown): EngineBuildRecord[] {
  if (!Array.isArray(raw)) return []
  return raw.flatMap((r) => {
    const p = engineBuildSchema.safeParse(r)
    return p.success ? [p.data as EngineBuildRecord] : []
  })
}

export const presetSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  systemPrompt: z.string().catch(''),
  sampling: samplingSchema.catch(S),
  updatedAt: z.number().catch(0)
})

export function parseSettings(raw: unknown): AppSettings {
  return settingsSchema.parse(raw ?? {}) as AppSettings
}

export function parseLoadConfig(raw: unknown): LoadConfig {
  return loadConfigSchema.parse(raw ?? {}) as LoadConfig
}

export function parseSampling(raw: unknown): SamplingParams {
  return samplingSchema.parse(raw ?? {}) as SamplingParams
}

/** One mode's entry: load settings or null, sampling (never with a JSON schema) or null, a prompt text. Never throws. */
export function parseModeEntry(raw: unknown): ModeDefaults {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const load = r.load && typeof r.load === 'object' && !Array.isArray(r.load) ? parseLoadConfig(r.load) : null
  const sampling = r.sampling && typeof r.sampling === 'object' && !Array.isArray(r.sampling) ? { ...parseSampling(r.sampling), jsonSchema: '' } : null
  return { load, sampling, systemPrompt: typeof r.systemPrompt === 'string' ? r.systemPrompt : '' }
}

/** One model's modes: unknown modes and entries that set nothing are dropped. */
export function parseModelModes(raw: unknown): ModelModeDefaults {
  const out: ModelModeDefaults = {}
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return out
  const own = raw as Record<string, unknown>
  for (const mode of APP_MODES) {
    if (!Object.prototype.hasOwnProperty.call(own, mode)) continue
    const entry = parseModeEntry(own[mode])
    if (!modeDefaultsEmpty(entry)) out[mode] = entry
  }
  return out
}

/** The whole model-mode-defaults file. A bad entry never costs the others; a model with no modes left is dropped. */
export function parseModeDefaults(raw: unknown): AllModeDefaults {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const entries: [string, ModelModeDefaults][] = []
  for (const [id, modes] of Object.entries(raw)) {
    const parsed = parseModelModes(modes)
    if (Object.keys(parsed).length) entries.push([id, parsed])
  }
  // fromEntries makes '__proto__' an ordinary key instead of setting a prototype.
  return Object.fromEntries(entries)
}

export function parsePresets(raw: unknown): Preset[] {
  if (!Array.isArray(raw)) return []
  return raw.flatMap((p) => {
    const r = presetSchema.safeParse(p)
    return r.success ? [r.data as Preset] : []
  })
}

/** One folder's project settings: a bad field is dropped; null when nothing is left. */
export function parseFolderProject(raw: unknown): FolderProject | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const p = raw as { [K in keyof FolderProject]: unknown }
  const text = (v: unknown): v is string => typeof v === 'string' && !!v.trim()
  const ragFolders = Array.isArray(p.ragFolders) ? [...new Set(p.ragFolders.filter(text))] : []
  const out: FolderProject = {
    ...(text(p.instructions) ? { instructions: p.instructions } : {}),
    ...(text(p.presetId) ? { presetId: p.presetId } : {}),
    ...(ragFolders.length ? { ragFolders } : {}),
    ...(text(p.modelId) ? { modelId: p.modelId } : {})
  }
  return Object.keys(out).length ? out : null
}

/** The whole folder-settings file. A bad entry never costs the others. */
export function parseFolderSettings(raw: object): FolderProjectEntry[] {
  return Object.entries(raw).flatMap(([folder, value]): FolderProjectEntry[] => {
    const project = parseFolderProject(value)
    return folder.trim() && project ? [[folder, project]] : []
  })
}
