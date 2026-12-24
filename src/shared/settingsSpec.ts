// The field table of the settings backup: for every app, the files that may travel and the fields in them. Nothing that is
// not named here is ever saved or restored (see docs/settings-backup.md). Each field was checked against the app's own
// source: its name, its type, its range from the app's own clamps and its default.
//
// What stays out on purpose, in every app: keys, tokens, passwords and webhook addresses (they are named in each store's
// `secrets` so that any text containing one is dropped from the export), commands, extra arguments and environment values,
// and everything that is state (models, outputs, chats, queues, histories, rentals, window places).
//
// 'confirm' marks what belongs to one PC (ports, graphics cards, program folders), addresses, and switches that make an
// app act by itself, open it to other devices, send things elsewhere or ask less.
import type { AppSpec, CollectionSpec, FieldKind, FieldSpec } from './settingsBackup'

// ---------- Small builders, so that the table below reads like a table ----------

const at = (dotted: string): readonly string[] => dotted.split('.')

const BOOL: FieldKind = { t: 'bool' }
const FOLDER: FieldKind = { t: 'path', of: 'folder' }
const FILE: FieldKind = { t: 'path', of: 'file' }
const WSL: FieldKind = { t: 'wslPath' }
const WINDOWS_PATH: FieldKind = { t: 'text', max: 300, notLinux: true }
const URL1: FieldKind = { t: 'url' }
const URLS: FieldKind = { t: 'url', lines: true }
const int = (min: number, max: number): FieldKind => ({ t: 'int', min, max })
const num = (min: number, max: number): FieldKind => ({ t: 'num', min, max })
const pick = (...values: (string | number)[]): FieldKind => ({ t: 'enum', values })
const text = (max: number): FieldKind => ({ t: 'text', max })
const lines = (max: number): FieldKind => ({ t: 'text', max, lines: true })
const many = (of: FieldKind, max: number): FieldKind => ({ t: 'list', of, max })

interface Extra {
  warn?: string
  needs?: { path: readonly string[]; why: string }
  emptyOk?: boolean
  nullOk?: boolean
  group?: string
}

function auto(path: string, kind: FieldKind, label: string, extra: Extra = {}): FieldSpec {
  return { path: at(path), kind, cls: 'auto', label, ...extra }
}

function ask(path: string, kind: FieldKind, label: string, warn?: string, extra: Extra = {}): FieldSpec {
  return { path: at(path), kind, cls: 'confirm', label, ...(warn ? { warn } : {}), ...extra }
}

const secret = (...paths: string[]): readonly (readonly string[])[] => paths.map(at)
const need = (path: string, why: string): { path: readonly string[]; why: string } => ({ path: at(path), why })

// Texts that the same words warn about, so that the same sentence is not typed twice.
const WARN_PORT = 'A port number belongs to one PC. Another program there may already use it.'
const WARN_LISTEN = 'An address other than 127.0.0.1 opens the page to every device on your network.'
const WARN_PROGRAM_FOLDER = 'A program in this folder is started by the app, so only accept a folder you trust.'

const THEME_LD = pick('dark', 'light')
const KV_TYPES = pick('f16', 'bf16', 'f32', 'q8_0', 'q5_1', 'q5_0', 'q4_1', 'q4_0', 'iq4_nl')

// ---------- RulZ AI Trainer ----------

const rulzTrainer: AppSpec = {
  appId: 'rulz-trainer',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'install', rel: '.rulz_settings.json' },
      // Read as defaults when missing (comfycopy.load_settings, ledger.load_settings, modelstore.load_settings), so a new file is safe.
      missing: 'create',
      fields: [
        auto('comfy_loras', FOLDER, 'ComfyUI LoRA folder', { emptyOk: true }),
        auto('comfy_subfolders', BOOL, 'Sort copied LoRAs into one folder per model family'),
        ask('ledger.daily_budget', num(0, 1000000), 'Daily spending alert in dollars'),
        ask('ledger.low_hours', num(0, 100000), 'Low credit alert in hours left'),
        ask('model_cleanup.ask_on_model_change', BOOL, 'Ask before clearing models off a rental',
          'Switched off, the app clears models off a rented machine without asking you first.')
      ],
      // The notification links are webhook addresses; the after-queue command is a shell command that may hold a key.
      secrets: secret('notify.channels.*.url', 'after_queue.command')
    },
    {
      id: 'market',
      label: 'Rent GPUs choices',
      format: 'json',
      place: { base: 'home', rel: '.rulz_vast/market.json', env: { name: 'RULZ_VAST_HOME', is: 'dir', rel: 'market.json' } },
      // rulz_market._load_json returns {} for a missing file and every pref has a default (_prefs_out).
      missing: 'create',
      fields: [
        auto('prefs.filters.type', pick('ask', 'bid', 'reserved'), 'Rental type'),
        auto('prefs.filters.num_gpus', pick('any', '1', '2', '4', '8', '9+'), 'Number of GPUs'),
        auto('prefs.filters.region', pick('earth', 'na', 'sa', 'eu', 'as', 'af', 'oc'), 'Region'),
        auto('prefs.filters.sort', pick('auto', 'dlperf_per_dollar', 'dlperf', 'tflops_per_dollar', 'tflops', 'price_up', 'price_down', 'vram', 'vram_per_dollar'), 'Sort rentals by'),
        auto('prefs.filters.disk', num(10, 4000), 'Container size in GB'),
        auto('prefs.filters.reliability', num(0, 100), 'Reliability in percent'),
        auto('prefs.filters.duration', num(0, 365), 'Rentable for at least, in days', { nullOk: true }),
        auto('prefs.filters.total_flops', num(0, 2000), 'Total TFLOPS at least', { nullOk: true }),
        auto('prefs.filters.min_cuda', num(10, 14), 'Lowest CUDA version', { nullOk: true }),
        auto('prefs.filters.secure_cloud', BOOL, 'Secure cloud only'),
        auto('prefs.filters.unverified', BOOL, 'Show unverified machines'),
        auto('prefs.filters.incompatible', BOOL, 'Show machines the trainer image cannot run on'),
        auto('prefs.filters.unavailable', BOOL, 'Show offers that are not available'),
        auto('prefs.filters.static_ip', BOOL, 'Static IP only'),
        auto('prefs.filters.has_avx', BOOL, 'Needs AVX'),
        ask('prefs.idle_minutes', int(10, 1440), 'Minutes a rental may sit idle',
          'A rented machine can stop itself after this many minutes without work.')
      ],
      secrets: []
    }
  ],
  notIncluded: 'Notification links, the after-queue action, training forms and drafts, recipes, queues, histories, keys, rental state, the machine, host, template and bucket choices and the range and list filters of Rent GPUs are not in a backup.'
}

// ---------- RulZ Music Trainer ----------

const musicTrainer: AppSpec = {
  appId: 'music-trainer',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'install', rel: '.webui_settings.json', env: { name: 'RULZMUSIC_APP_DIR', is: 'dir', rel: '.webui_settings.json' } },
      // settings.load() gives the defaults for a missing file, and the licence stays "not accepted" until the owner accepts it.
      missing: 'create',
      fields: [
        auto('theme', THEME_LD, 'Look'),
        auto('output_dir', FOLDER, 'Folder for training runs', { emptyOk: true }),
        auto('dataset_dir', FOLDER, 'Folder where the dataset page starts', { emptyOk: true }),
        auto('hf_cache_dir', FOLDER, 'Hugging Face model cache folder', { emptyOk: true })
      ],
      secrets: []
    },
    {
      id: 'ledger',
      label: 'Spending alerts',
      format: 'json',
      place: { base: 'home', rel: '.rulz_music_vast/ledger_settings.json', env: { name: 'RULZMUSIC_VAST_HOME', is: 'dir', rel: 'ledger_settings.json' } },
      missing: 'create',
      fields: [
        ask('daily_budget', num(0, 1000000), 'Daily spending alert in dollars'),
        ask('low_hours', num(0, 100000), 'Low credit alert in hours left')
      ],
      secrets: []
    }
  ],
  notIncluded: 'The Stability AI licence acceptance, notification links, the after-queue action, jobs, votes, datasets, keys and rental state are not in a backup.'
}

// ---------- RulZ LLM Trainer ----------

const llmTrainer: AppSpec = {
  appId: 'llm-trainer',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'install', rel: '.webui_settings.json', env: { name: 'RULZLLM_APP_DIR', is: 'dir', rel: '.webui_settings.json' } },
      missing: 'create',
      fields: [
        auto('theme', THEME_LD, 'Look'),
        auto('output_dir', FOLDER, 'Folder for training runs', { emptyOk: true }),
        auto('models_dir', FOLDER, 'Folder where Copy GGUF starts', { emptyOk: true }),
        ask('llama_cpp_dir', FOLDER, 'llama.cpp folder for the GGUF export', WARN_PROGRAM_FOLDER, { emptyOk: true })
      ],
      secrets: []
    }
  ],
  notIncluded: 'Training jobs, run records and the LLM Suite settings are not in a backup.'
}

// ---------- RulZ AI Trainer Optimizer ----------

const trainerOptimizer: AppSpec = {
  appId: 'trainer-optimizer',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ-AI-Trainer-Optimizer/settings.json', env: { name: 'RULZ_OPT_CONFIG_DIR', is: 'dir', rel: 'settings.json' } },
      // _load() gives Settings() for a missing file.
      missing: 'create',
      fields: [
        auto('export_dir', FOLDER, 'Folder for exported configs', { emptyOk: true }),
        auto('run_roots', many(FOLDER, 50), 'Extra folders to search for runs'),
        auto('advisor', pick('claude', 'codex', 'grok', 'agy', 'none'), 'Default AI helper'),
        auto('dark_mode', pick('dark', 'light', 'auto'), 'Look'),
        auto('look_chosen', BOOL, 'The look was chosen'),
        ask('trainer_dir', FOLDER, 'RulZ AI Trainer folder', WARN_PROGRAM_FOLDER, { emptyOk: true }),
        ask('host', text(100), 'Address the page listens on', WARN_LISTEN),
        ask('port', int(1, 65535), 'Port of the page', WARN_PORT)
      ],
      secrets: []
    }
  ],
  notIncluded: 'The last chosen model and goals, the model names for each AI helper, run marks and the export history are not in a backup.'
}

// ---------- RulZ Model Library ----------

const rootKinds = pick('comfyui', 'trainer', 'llm', 'hf_cache', 'custom')

// Only folders on a drive letter travel: a WSL folder needs the same distro and fails the folder check. An entry that
// would be a new folder is a question, and an entry whose folder overlaps another is refused by the app itself (the
// restore must check that too, because the app's own add_root refuses it).
const modelLibraryRoots: CollectionSpec = {
  path: at('roots'),
  shape: 'list',
  label: 'Model folders',
  maxItems: 50,
  match: [at('path'), at('side')],
  fields: [
    auto('path', FOLDER, 'Folder'),
    auto('side', pick('win'), 'Where the folder is'),
    auto('label', text(100), 'Name'),
    auto('kind', rootKinds, 'What the folder holds'),
    auto('enabled', BOOL, 'Scanned')
  ],
  required: [at('path'), at('side')],
  onNew: 'confirm',
  noOverlap: at('path'),
  noOverlapWith: [at('inbox_path')],
  // detected = false is what the app writes for a folder the owner added (Root.from_dict defaults it to true).
  newDefaults: { detected: false },
  newId: { path: at('id'), form: 'hex8' }
}

const modelLibraryWorkflows: CollectionSpec = {
  path: at('workflow_folders'),
  shape: 'list',
  label: 'Workflow folders',
  maxItems: 50,
  match: [at('path'), at('side')],
  fields: [
    auto('path', FOLDER, 'Folder'),
    auto('side', pick('win'), 'Where the folder is'),
    auto('label', text(100), 'Name'),
    auto('enabled', BOOL, 'Read')
  ],
  required: [at('path'), at('side')],
  onNew: 'confirm',
  newDefaults: { detected: false },
  newId: { path: at('id'), form: 'hex8' }
}

const modelLibrary: AppSpec = {
  appId: 'model-library',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ-Model-Library/settings.json', env: { name: 'RULZ_ML_HOME', is: 'dir', rel: 'settings.json' } },
      // A missing file starts the first-start detection and a missing holding_days reads as 30 days (permanent removal), so
      // the app has to have been started once. A settings.json.bak without its main file puts the library in recovery.
      missing: 'startOnce',
      recoverySibling: 'settings.json.bak',
      fields: [
        auto('dark', BOOL, 'Dark look'),
        auto('verify_budget_gb', int(10, 100000), 'Most gigabytes a health check reads'),
        ask('hash_auto', BOOL, 'Hash new files after each scan', 'The app reads every new or changed model file by itself after a scan.'),
        ask('civitai_auto', BOOL, 'Look up every hashed file on Civitai', 'The fingerprint of each model file is sent to Civitai.'),
        ask('civitai_previews', BOOL, 'Download preview pictures from Civitai', 'The app connects to Civitai by itself to download pictures.'),
        ask('civitai_updates', BOOL, 'Check Civitai for newer versions', 'The Civitai number of each model is sent to Civitai.'),
        // The app takes 0 or 5 to 1440, which one range cannot say, so the usual choices are listed.
        ask('auto_rescan_minutes', pick(0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440), 'Rescan the folders every so many minutes (0 is never)',
          'The app scans your model folders by itself.'),
        ask('verify_days', int(0, 365), 'Check the disk health every so many days (0 is never)', 'The app reads your model files by itself.'),
        ask('inbox_path', FOLDER, 'Downloads inbox folder', 'The app watches this folder for new downloads.', { emptyOk: true }),
        ask('wsl_distro', text(100), 'Linux (WSL) distribution', undefined, { emptyOk: true }),
        ask('host', text(100), 'Address the page listens on', WARN_LISTEN),
        ask('port', int(1, 65535), 'Port of the page', WARN_PORT)
      ],
      collections: [modelLibraryRoots, modelLibraryWorkflows],
      secrets: []
    }
  ],
  notIncluded: 'How long deleted files are held, the Linux (WSL) folders, which folder the inbox suggests, the index, previews and logs are not in a backup.'
}

// ---------- RulZ Hugging Face Manager ----------

const hfManager: AppSpec = {
  appId: 'hf-manager',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ-HF-Manager/settings.json', env: { name: 'RULZ_HF_CONFIG_DIR', is: 'dir', rel: 'settings.json' } },
      // _load() gives Settings() for a missing file.
      missing: 'create',
      fields: [
        auto('dark_mode', pick('dark', 'light', 'auto'), 'Look'),
        auto('look_chosen', BOOL, 'The look was chosen'),
        auto('show_hidden', BOOL, 'Show hidden files'),
        auto('repo_dates', BOOL, 'Show the date each file was updated'),
        auto('page_size', pick(50, 100, 250, 0), 'Rows per page (0 is all)'),
        auto('vast_layout', pick('keep', 'flat', 'repo', 'cache'), 'How downloads to a rental are laid out'),
        auto('download_dir', FOLDER, 'Download folder', { emptyOk: true }),
        ask('host', text(100), 'Address the page listens on', WARN_LISTEN),
        ask('port', int(1, 65535), 'Port of the page', WARN_PORT)
      ],
      // token and vast_api_key are keys; ssh_key names the private key file used to log in to a rental.
      secrets: secret('token', 'vast_api_key', 'ssh_key')
    }
  ],
  notIncluded: 'The Hugging Face token, the vast.ai key, the SSH key, the saved rental connection, favorites and recent repos are not in a backup.'
}

// ---------- RulZ Training Captioner ----------

const captionerPrompts: CollectionSpec = {
  path: [],
  shape: 'list',
  label: 'Caption prompts',
  maxItems: 100,
  match: [at('name')],
  fields: [
    auto('name', text(100), 'Prompt name'),
    auto('system', lines(4000), 'System prompt', { emptyOk: true }),
    auto('user', lines(4000), 'User message', { emptyOk: true })
  ],
  required: [at('name')],
  onNew: 'add'
}

const captioner: AppSpec = {
  appId: 'training-captioner',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'appData', rel: 'RulzCaptioner/settings.json', env: { name: 'RULZ_CAPTIONER_DIR', is: 'dir', rel: 'settings.json' } },
      // load_settings() overlays the saved keys on the defaults, so a file with only some keys loses nothing.
      missing: 'create',
      fields: [
        auto('ctx_size', int(512, 262144), 'Context per request'),
        auto('ngl', int(0, 999), 'Layers on the graphics card'),
        auto('slots_per_server', int(1, 16), 'Requests at once per server'),
        auto('external_model', text(200), 'Model name for the other server', { emptyOk: true }),
        auto('temperature', num(0, 2), 'Temperature'),
        auto('max_tokens', int(16, 8192), 'Most new tokens per caption'),
        auto('max_image_side', int(256, 4096), 'Longest picture side sent, in pixels'),
        auto('video_frames', int(1, 8), 'Frames taken from each video clip'),
        auto('video_max_side', int(256, 4096), 'Longest side of a video frame, in pixels'),
        auto('video_system', lines(4000), 'System prompt for video clips', { emptyOk: true }),
        auto('video_user', lines(4000), 'User message for video clips', { emptyOk: true }),
        auto('skip_existing', BOOL, 'Skip pictures that already have a caption'),
        auto('single_line', BOOL, 'Put each caption on one line'),
        auto('disable_thinking', BOOL, 'Switch thinking off'),
        auto('thinking_budget', int(-1, 32768), 'Thinking limit in tokens (-1 is unlimited)'),
        auto('prefix', text(2000), 'Text at the start of each caption', { emptyOk: true }),
        auto('suffix', text(2000), 'Text at the end of each caption', { emptyOk: true }),
        auto('trigger', text(200), 'Trigger word', { emptyOk: true }),
        auto('flag_words', text(4000), 'Words to flag', { emptyOk: true }),
        auto('required_words', text(4000), 'Words a caption must have', { emptyOk: true }),
        auto('banned_words', text(4000), 'Words a caption must not have', { emptyOk: true }),
        auto('review_skip', text(200), 'Caption checks switched off', { emptyOk: true }),
        auto('thumb_size', int(96, 256), 'Thumbnail size'),
        auto('theme', pick('', 'dark', 'light'), 'Look'),
        ask('backend', pick('managed', 'external'), 'Where captions come from', 'The other choice sends your pictures to another program or server.'),
        ask('llama_server', FILE, 'llama-server program', 'This program is started on your PC when you caption.', { emptyOk: true }),
        ask('model', FILE, 'Model file', undefined, { emptyOk: true }),
        ask('mmproj', FILE, 'Vision projector file', undefined, { emptyOk: true }),
        ask('trainer_dir', FOLDER, 'RulZ AI Trainer folder', WARN_PROGRAM_FOLDER, { emptyOk: true }),
        ask('external_urls', URLS, 'Addresses of the other servers',
          'Your pictures and your access key are sent to these addresses.'),
        ask('base_port', int(1024, 65000), 'First port for the servers', WARN_PORT),
        ask('gpus', many(int(0, 64), 16), 'Graphics cards to use'),
        ask('gpu_mode', pick('parallel', 'split'), 'One copy per card, or one copy split over the cards'),
        ask('tensor_split', text(100), 'How the model is split over the cards', undefined, { emptyOk: true })
      ],
      // api_key and the two others are keys; extra_args is handed to llama-server and can carry its --api-key.
      secrets: secret('api_key', 'vast_api_key', 'hf_token', 'extra_args')
    },
    {
      id: 'prompts',
      label: 'Caption prompts',
      format: 'json',
      place: { base: 'appData', rel: 'RulzCaptioner/prompts.json', env: { name: 'RULZ_CAPTIONER_DIR', is: 'dir', rel: 'prompts.json' } },
      // A missing prompts file makes load_prompts() save the four built-in prompts; a file with fewer would hide them.
      missing: 'startOnce',
      fields: [],
      collections: [captionerPrompts],
      secrets: []
    }
  ],
  notIncluded: 'The keys, extra llama-server arguments, the settings of single folders, the export choices, the last folder and prompt, and rental runs are not in a backup.'
}

// ---------- RulZ Image Preparer (Windows registry) ----------

const imagePreparer: AppSpec = {
  appId: 'image-preparer',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'registry',
      key: 'Software\\RulZ\\RulZ Image Preparer',
      missing: 'startOnce',
      fields: [
        auto('theme', THEME_LD, 'Look'),
        auto('global.color', int(0, 100), 'Color noise removal'),
        auto('global.jpeg', int(0, 100), 'JPEG artifact removal'),
        auto('global.detail', int(0, 100), 'Detail recovery'),
        auto('jpeg_mode', pick('balanced', 'best'), 'JPEG clean-up mode'),
        auto('compare_mode', pick('side', 'slider'), 'How before and after are compared'),
        auto('shadow_brush', int(1, 100), 'Brush size'),
        auto('shadow_show_areas', BOOL, 'Show the painted areas'),
        auto('last_open_dir', FOLDER, 'Folder where Open starts', { emptyOk: true }),
        auto('last_save_dir', FOLDER, 'Folder where Save starts', { emptyOk: true }),
        auto('autocrop.last_dir', FOLDER, 'Folder where Auto crop saves', { emptyOk: true })
      ],
      secrets: []
    }
  ],
  notIncluded: 'The Auto crop settings are one block of text inside a single setting and cannot be checked piece by piece, so they are not in a backup.'
}

// ---------- RulZ Image Crawler ----------

const imageCrawler: AppSpec = {
  appId: 'rulz-image-crawler',
  stores: [
    {
      id: 'export',
      label: 'Dataset export options',
      format: 'json',
      place: { base: 'install', rel: 'export_settings.json', env: { name: 'CRAWLER_EXPORT_SETTINGS', is: 'file' } },
      // load_saved_settings() gives defaults for a missing file and for each missing key.
      missing: 'create',
      fields: [
        auto('trigger', text(200), 'Trigger word', { emptyOk: true }),
        auto('min_side', int(0, 20000), 'Smallest picture side, in pixels (0 is off)'),
        auto('resize_long_edge', int(64, 16384), 'Shrink pictures to this long side', { nullOk: true }),
        auto('crop_square', BOOL, 'Crop each picture square around the subject'),
        auto('caption_prompt', lines(4000), 'Caption prompt', { emptyOk: true }),
        auto('target', FOLDER, 'Folder to export to', { emptyOk: true })
      ],
      secrets: []
    }
  ],
  notIncluded: 'Saved site sign-ins, the search queue, checklists, outputs and run history are not in a backup.'
}

// ---------- RulZ Pose and Body Match ----------

const poseMatch: AppSpec = {
  appId: 'pose-match',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'localAppData', rel: 'RulZ Pose and Body Match/settings.json' },
      // load() gives Settings() for a missing file.
      missing: 'create',
      fields: [
        auto('theme', THEME_LD, 'Look'),
        auto('engine', pick('nlf-l', 'rtmw3d-x'), 'Pose engine'),
        auto('idle_minutes', int(1, 1440), 'Minutes before the engine is unloaded'),
        auto('pose_weight', int(0, 100), 'Weight of the pose'),
        auto('facing_weight', int(0, 100), 'Weight of the facing direction'),
        auto('allow_mirror', BOOL, 'Allow mirrored matches'),
        auto('min_score', int(0, 100), 'Lowest score shown'),
        auto('top_n', int(1, 100000), 'Most results shown'),
        auto('save_to_dir', FOLDER, 'Folder for saved copies', { nullOk: true }),
        ask('device', text(200), 'Graphics card (a card name, cpu or auto)')
      ],
      secrets: []
    }
  ],
  notIncluded: 'The library, its index, models, the last chosen library, which UI opens (old or new) and the page size of the new UI are not in a backup.'
}

// ---------- RulZ Model Quantization Optimizer ----------

const quantizationOptimizer: AppSpec = {
  appId: 'quantization-optimizer',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'localAppData', rel: 'RulZ Model Quantization Optimizer/settings.json' },
      // JobManager._load_settings fills in every missing field (setdefault).
      missing: 'create',
      fields: [
        ask('python', FILE, 'Python that runs the jobs (the ComfyUI venv)', 'Every job is started with this program, so only accept one you trust.'),
        auto('max_local', int(1, 8), 'Local GPU jobs at once')
      ],
      secrets: []
    }
  ],
  notIncluded: 'The job list, job logs, app window and the keys in the .env file are not in a backup.'
}

// ---------- RulZ Studio ----------

const studioServers: CollectionSpec = {
  path: at('manualServers'),
  shape: 'list',
  label: 'Extra ComfyUI servers',
  maxItems: 50,
  match: [at('url')],
  fields: [
    auto('url', URL1, 'Address'),
    auto('name', text(80), 'Name'),
    ask('wslComfyRoot', WSL, 'ComfyUI folder in Linux (WSL)'),
    ask('wslDistro', text(100), 'Linux (WSL) distribution')
  ],
  required: [at('url')],
  // Studio connects to every server in the list when it starts, so a new one is a question.
  onNew: 'confirm'
}

const rulzStudio: AppSpec = {
  appId: 'rulz-studio',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      // The data folder keeps the name the app had before it became RulZ Render (0.15.0), so that updates find it.
      place: { base: 'appData', rel: 'RulZ Studio/settings.json' },
      // A missing file means the first start: Studio then adds its default servers, which a created file would skip.
      missing: 'startOnce',
      fields: [
        auto('theme', THEME_LD, 'Look'),
        auto('libraryDir', FOLDER, 'Picture library folder'),
        auto('ramMarginGiB', num(0, 512), 'Memory to keep free, in gigabytes'),
        auto('promptHelper.url', { t: 'url', max: 300 }, 'Prompt helper address'),
        auto('promptHelper.model', text(300), 'Prompt helper model', { emptyOk: true }),
        ask('phoneEnabled', BOOL, 'Phone access',
          'Opens RulZ Render to your phone, and to any device that has the pairing code, on your private network.'),
        ask('phonePort', int(1024, 65535), 'Port for phone access', WARN_PORT)
      ],
      collections: [studioServers],
      secrets: secret('phoneToken')
    }
  ],
  notIncluded: 'The phone pairing code, the client id, the server used for new pictures, the last used recipe and settings, the list of turned-off servers, jobs, tests and the picture library are not in a backup.'
}

// ---------- RulZ Model Merger ----------

const modelMerger: AppSpec = {
  appId: 'model-merger',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ Model Merger/settings.json' },
      // load() takes a file without `settingsVersion: 2` (not a setting, so not in this table) for one from the WSL days
      // and puts its folders back to the defaults: the app has to make the file.
      missing: 'startOnce',
      fields: [
        auto('theme', THEME_LD, 'Look'),
        auto('connection.mode', pick('own', 'url'), 'Use its own server or an address'),
        auto('connection.url', URL1, 'ComfyUI address', { emptyOk: true }),
        auto('ownServer.minFreeRamGiB', num(0, 1024), 'Memory to keep free, in gigabytes'),
        auto('ownServer.stopTimeoutSec', int(1, 600), 'Seconds to wait when stopping the server'),
        // Since 0.27.0 the app runs on Windows: these are Windows folders, and the old WSL distro field is gone.
        // One Linux path among them (from an older backup) makes load() put all four back to the defaults.
        ask('ownServer.comfyDir', WINDOWS_PATH, 'ComfyUI folder', WARN_PROGRAM_FOLDER),
        ask('ownServer.python', WINDOWS_PATH, 'Python program',
          'This program is started every time you start the server.'),
        ask('ownServer.baseDir', WINDOWS_PATH, 'Working folder'),
        ask('ownServer.modelsDir', WINDOWS_PATH, 'Models folder', undefined, { emptyOk: true }),
        ask('ownServer.portStart', int(1024, 65535), 'First port for the server', WARN_PORT),
        // The graphics card is one object in the file, so its three parts are one row.
        ask('ownServer.device.kind', pick('cpu', 'gpu'), 'Run on the graphics card or the processor', undefined, { group: 'Graphics card or processor' }),
        ask('ownServer.device.index', int(0, 64), 'Graphics card number', undefined, { group: 'Graphics card or processor' }),
        ask('ownServer.device.name', text(200), 'Graphics card name', undefined, { group: 'Graphics card or processor' }),
        ask('ownServer.loadCustomNodes', BOOL, 'Load ComfyUI custom nodes',
          'Custom nodes are programs that ComfyUI runs when the server starts.')
      ],
      // extraArgs is put on the server's command line and can carry a key.
      secrets: secret('ownServer.extraArgs')
    }
  ],
  notIncluded: 'The extra server arguments, the run history, saved keys, reports and grids are not in a backup.'
}

// ---------- RulZ LLM Suite ----------

// The sampling block of the default sampling and of each preset (samplingSchema in the app).
function samplingFields(prefix: string): FieldSpec[] {
  const p = (name: string): string => prefix + name
  return [
    auto(p('temperature'), num(0, 5), 'Temperature'),
    auto(p('topK'), int(0, 100000), 'Top K'),
    auto(p('topP'), num(0, 1), 'Top P'),
    auto(p('minP'), num(0, 1), 'Min P'),
    auto(p('repeatPenalty'), num(0, 10), 'Repeat penalty'),
    auto(p('presencePenalty'), num(-2, 2), 'Presence penalty'),
    auto(p('frequencyPenalty'), num(-2, 2), 'Frequency penalty'),
    auto(p('dryMultiplier'), num(0, 5), 'DRY multiplier'),
    auto(p('dryBase'), num(1, 10), 'DRY base'),
    auto(p('dryAllowedLength'), int(1, 1000), 'DRY allowed length'),
    auto(p('dryPenaltyLastN'), int(-1, 1000000), 'DRY look-back length'),
    auto(p('drySequenceBreakers'), many(lines(40), 64), 'DRY sequence breakers'),
    auto(p('xtcProbability'), num(0, 1), 'XTC probability'),
    auto(p('xtcThreshold'), num(0, 1), 'XTC threshold'),
    auto(p('avoidWords'), many(text(100), 500), 'Words to avoid'),
    auto(p('avoidStrength'), num(0, 100), 'How strongly to avoid words'),
    auto(p('maxTokens'), int(1, 10000000), 'Most tokens in a reply', { nullOk: true }),
    auto(p('stop'), many(lines(200), 100), 'Stop texts'),
    auto(p('seed'), int(-2147483648, 2147483647), 'Seed', { nullOk: true }),
    auto(p('jsonSchema'), lines(20000), 'JSON schema for replies', { emptyOk: true }),
    auto(p('thinking'), pick('auto', 'on', 'off'), 'Thinking'),
    auto(p('reasoningEffort'), pick('default', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'), 'Reasoning effort'),
    auto(p('thinkingBudget'), int(0, 1000000), 'Thinking limit in tokens', { nullOk: true }),
    auto(p('thinkingBudgetMessage'), text(500), 'Text shown when the thinking limit is reached', { emptyOk: true })
  ]
}

// The load settings of a model. The ones that belong to one PC (graphics card, threads) are questions in the defaults
// and are left out of the per-model map, where a new entry is added without a question.
function loadFields(prefix: string, ofThisPc: boolean): FieldSpec[] {
  const p = (name: string): string => prefix + name
  const out: FieldSpec[] = [
    auto(p('contextLength'), int(1, 10000000), 'Context length', { nullOk: true }),
    auto(p('flashAttention'), pick('auto', 'on', 'off'), 'Flash attention'),
    auto(p('cacheTypeK'), KV_TYPES, 'Cache type for K'),
    auto(p('cacheTypeV'), KV_TYPES, 'Cache type for V'),
    auto(p('batchSize'), int(1, 65536), 'Batch size', { nullOk: true }),
    auto(p('ubatchSize'), int(1, 65536), 'Micro batch size', { nullOk: true }),
    auto(p('useMmap'), BOOL, 'Map the model file into memory'),
    auto(p('useMlock'), BOOL, 'Lock the model in memory'),
    auto(p('useMmproj'), BOOL, 'Use the vision projector'),
    auto(p('mmprojOnCpu'), BOOL, 'Run the vision projector on the processor'),
    auto(p('useDraft'), BOOL, 'Use a draft model'),
    auto(p('draftTokens'), int(1, 64), 'Draft tokens', { nullOk: true }),
    auto(p('draftMinTokens'), int(0, 64), 'Fewest draft tokens', { nullOk: true }),
    auto(p('draftPMin'), num(0, 1), 'Draft acceptance chance', { nullOk: true }),
    auto(p('draftSampling'), pick('auto', 'greedy', 'probabilistic'), 'Draft sampling'),
    auto(p('draftCacheTypeK'), KV_TYPES, 'Draft cache type for K'),
    auto(p('draftCacheTypeV'), KV_TYPES, 'Draft cache type for V'),
    auto(p('seed'), int(-2147483648, 2147483647), 'Seed', { nullOk: true }),
    auto(p('thinking'), pick('auto', 'on', 'off'), 'Thinking'),
    auto(p('reasoningEffort'), pick('default', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'), 'Reasoning effort'),
    auto(p('thinkingBudget'), int(0, 1000000), 'Thinking limit in tokens', { nullOk: true }),
    auto(p('parallel'), int(1, 64), 'Requests at once')
  ]
  if (ofThisPc) {
    out.push(
      ask(p('splitMode'), pick('auto', 'single', 'custom', 'fill'), 'How the model is split over graphics cards'),
      ask(p('fillLimitGb'), num(0.5, 1024), 'Most memory to use on the card filled first, in gigabytes', undefined, { nullOk: true }),
      ask(p('mainGpu'), int(0, 64), 'Main graphics card number'),
      ask(p('tensorSplit'), text(100), 'How the model is split over the cards', undefined, { emptyOk: true }),
      ask(p('threads'), int(1, 1024), 'Processor threads', undefined, { nullOk: true }),
      ask(p('draftGpu'), pick('auto', 'gpu', 'cpu'), 'Where the draft model runs')
    )
  }
  return out
}

const suitePresets: CollectionSpec = {
  path: [],
  shape: 'list',
  label: 'Presets',
  maxItems: 200,
  match: [at('name')],
  fields: [auto('name', text(100), 'Preset name'), auto('systemPrompt', lines(20000), 'System prompt', { emptyOk: true }), ...samplingFields('sampling.')],
  required: [at('name')],
  onNew: 'add',
  newId: { path: at('id'), form: 'uuid' }
}

const suiteModelDefaults: CollectionSpec = {
  path: [],
  shape: 'map',
  label: 'Load settings per model',
  maxItems: 500,
  keyMax: 300,
  fields: loadFields('', false),
  required: [],
  onNew: 'add'
}

const llmSuite: AppSpec = {
  appId: 'llm-suite',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ LLM Suite/settings.json' },
      // init() gives the defaults for a missing file (parseSettings({})).
      missing: 'create',
      fields: [
        auto('theme', pick('dark', 'light', 'system'), 'Look'),
        auto('themeChosen', BOOL, 'The look was chosen'),
        auto('modelsDir', FOLDER, 'Models folder'),
        auto('writingRoot', FOLDER, 'Writing folder', { emptyOk: true }),
        auto('unloadPreviousOnLoad', BOOL, 'Unload the old model when a new one loads'),
        ask('defaultSystemPrompt', lines(20000), 'System prompt for new chats',
          'This text is given to the model in every new chat, so read it first.', { emptyOk: true }),
        auto('contextOverflow', pick('stop', 'truncateMiddle'), 'When a chat gets too long'),
        auto('expandThinking', BOOL, 'Show thinking expanded'),
        auto('keepThinkingOpen', BOOL, 'Keep thinking open'),
        auto('rightPanelOpen', BOOL, 'Show the right panel'),
        auto('minimizeToTray', BOOL, 'Minimize to the tray'),
        auto('closeToTray', BOOL, 'Close to the tray'),
        auto('toolMode', pick('auto', 'all', 'dynamic'), 'Which tools are offered'),
        auto('toolBudgetTokens', int(500, 200000), 'Tokens for tool descriptions'),
        auto('compactToolResults', BOOL, 'Shorten old tool results'),
        auto('keepFullToolResults', int(0, 100), 'Tool results kept whole'),
        auto('apiServer.idleUnloadMinutes', num(0, 100000), 'Minutes before an idle model is unloaded'),
        auto('apiServer.unknownModelFallback', BOOL, 'Use the default model for an unknown model name'),
        auto('apiServer.autoUnloadIdle', BOOL, 'Unload an idle model by itself'),
        auto('re.maxToolRounds', int(1, 500), 'Most tool rounds in analysis'),
        auto('re.toolBudgetTokens', int(500, 200000), 'Tokens for tool descriptions in analysis'),
        auto('re.cloneMaxToolRounds', int(1, 2000), 'Most tool rounds when rebuilding'),
        auto('re.skills', BOOL, 'Use skills in analysis'),
        auto('re.practiceSkills', BOOL, 'Practice skills'),
        ask('enginePath', FOLDER, 'llama.cpp folder', WARN_PROGRAM_FOLDER, { emptyOk: true }),
        ask('re.kitDir', FOLDER, 'Analysis kit folder', WARN_PROGRAM_FOLDER, { emptyOk: true }),
        ask('re.skillsDir', FOLDER, 'Skills folder', 'The skills in this folder are given to the model, so only accept a folder you trust.', { emptyOk: true }),
        ask('re.autoApproveStatic', BOOL, 'Approve analysis steps without asking', 'The app stops asking before it runs analysis steps.'),
        ask('re.collect', BOOL, 'Collect analysis results', 'The app keeps records of what it analyses.'),
        ask('re.recordApi', BOOL, 'Record the server traffic', 'The app records what is sent to and from the model server.'),
        ask('toolsEnabled', BOOL, 'Let models use tools', 'Models can then read files and run tools on your PC.'),
        ask('confirmToolCalls', BOOL, 'Ask before a tool runs', 'Switched off, tools run without asking you first.'),
        ask('allowedTools', many(text(100), 200), 'Tools that never ask', 'The listed tools run without asking you first.'),
        ask('disabledTools', many(text(100), 200), 'Tools that are turned off'),
        ask('apiServer.autoStart', BOOL, 'Start the model server when the app opens', 'The app starts a server on your PC by itself every time it opens.'),
        ask('apiServer.port', int(1, 65535), 'Port of the model server', WARN_PORT),
        ask('apiServer.bind', pick('localhost', 'lan'), 'Who can reach the model server',
          'The network choice lets every device on your network use your models. It needs an access key.',
          { needs: need('apiServer.apiKey', 'Network access needs an access key. Set one in the app first.') }),
        ask('apiServer.cors', BOOL, 'Let web pages use the model server', 'Web pages opened on this PC can then call the server.'),
        ask('phoneEnabled', BOOL, 'Phone access',
          'Opens the app to your phone, and to any device that has the pairing code, on your private network.'),
        ask('phonePort', int(1, 65535), 'Port for phone access', WARN_PORT),
        ...samplingFields('defaultSampling.'),
        ...loadFields('defaultLoadConfig.', true)
      ],
      // The two keys; the extra arguments and engine build arguments are handed to programs and can carry a key.
      secrets: secret('apiServer.apiKey', 'phoneToken', 'defaultLoadConfig.extraArgs', 'engineBuilds.*.cmakeArgs.*')
    },
    {
      id: 'presets',
      label: 'Presets',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ LLM Suite/presets.json' },
      missing: 'create',
      fields: [],
      collections: [suitePresets],
      secrets: []
    },
    {
      id: 'model-defaults',
      label: 'Load settings per model',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ LLM Suite/model-defaults.json' },
      missing: 'create',
      fields: [],
      collections: [suiteModelDefaults],
      secrets: secret('*.extraArgs')
    }
  ],
  notIncluded: 'Tool servers (mcp.json), keys and phone codes, cloud and remote rental data, conversations, the engine folders and builds, extra arguments, tensor overrides, template files, model names and the adapter and graphics-card lists are not in a backup.'
}

// ---------- RulZ Coding Agent ----------

const agentSampling: CollectionSpec = {
  path: at('modelSampling'),
  shape: 'map',
  label: 'Sampling per model',
  maxItems: 200,
  keyMax: 300,
  fields: [
    auto('temperature', num(0, 2), 'Temperature'),
    auto('topP', num(0, 1), 'Top P'),
    auto('topK', int(0, 1000), 'Top K'),
    auto('repeatPenalty', num(0.5, 2), 'Repeat penalty'),
    auto('maxOutputTokens', int(256, 131072), 'Most tokens in a reply'),
    auto('thinking', pick('on', 'off'), 'Thinking'),
    auto('reasoningEffort', pick('minimal', 'low', 'medium', 'high', 'xhigh', 'max'), 'Reasoning effort'),
    auto('thinkingBudget', int(0, 131072), 'Thinking limit in tokens'),
    auto('thinkingBudgetMessage', text(500), 'Text shown when the thinking limit is reached', { emptyOk: true })
  ],
  required: [],
  onNew: 'add'
}

const codingAgent: AppSpec = {
  appId: 'coding-agent',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ Coding Agent/settings.json', env: { name: 'RULZ_AGENT_USER_DATA', is: 'dir', rel: 'settings.json' } },
      // init() reads {} for a missing file and parseSettings fills the defaults.
      missing: 'create',
      fields: [
        auto('theme', pick('dark', 'light', 'system'), 'Look'),
        auto('keepThinkingOpen', BOOL, 'Keep thinking open'),
        auto('maxSteps', int(5, 500), 'Most steps per task'),
        auto('commandTimeoutMin', num(1, 120), 'Minutes a command may run'),
        auto('projectsDir', FOLDER, 'Projects folder'),
        ask('serverUrl', URL1, 'Model server address',
          'Your requests, your project text and your access key are sent to this address.', { emptyOk: true }),
        ask('model', text(300), 'Model name', undefined, { emptyOk: true }),
        ask('instructions', lines(4000), 'Standing instructions for the agent',
          'These instructions are given to the agent with every task, so read them first.', { emptyOk: true }),
        ask('approval', pick('careful', 'balanced', 'handsoff'), 'How much the agent asks first',
          'The hands-off choice lets the agent run commands on your PC without asking you.'),
        ask('remoteEnabled', BOOL, 'Remote control',
          'Lets a phone, and any device that has the pairing code, control the agent over your private network.'),
        ask('remotePort', int(1024, 65535), 'Port for remote control', WARN_PORT)
      ],
      collections: [agentSampling],
      secrets: secret('apiKey', 'remoteToken')
    }
  ],
  notIncluded: 'The model server key, the remote pairing code, the last server address, projects, chats, snapshots and run records are not in a backup.'
}

// ---------- RulZ Image Organizer ----------

const imageOrganizer: AppSpec = {
  appId: 'image-organizer',
  stores: [
    {
      id: 'look',
      label: 'Look',
      format: 'qtini',
      place: { base: 'localAppData', rel: 'RulZ Image Organizer/settings.ini', env: { name: 'RULZ_DATA_DIR', is: 'dir', rel: 'settings.ini' } },
      // saved_choice() reads None for a missing file, which only brings back the first-run look question.
      missing: 'create',
      fields: [auto('theme', THEME_LD, 'Look')],
      secrets: []
    },
    {
      id: 'ai',
      label: 'Tagging with AI',
      format: 'json',
      place: { base: 'localAppData', rel: 'RulZ Image Organizer/ai_settings.json', env: { name: 'RULZ_DATA_DIR', is: 'dir', rel: 'ai_settings.json' } },
      // load() overlays the saved keys on DEFAULTS.
      missing: 'create',
      fields: [
        auto('model', text(200), 'Model name', { emptyOk: true }),
        auto('concurrency', int(1, 16), 'Requests at once per address'),
        auto('temperature', num(0, 2), 'Temperature'),
        auto('tag_max_tokens', int(16, 8192), 'Most tokens for tags'),
        auto('look_max_tokens', int(1, 2048), 'Most tokens for Look for'),
        auto('max_tags', int(1, 200), 'Most tags per photo'),
        auto('max_image_side', int(256, 4096), 'Longest photo side sent, in pixels'),
        auto('timeout', int(10, 3600), 'Seconds to wait for a reply'),
        auto('disable_thinking', BOOL, 'Switch thinking off'),
        auto('tag_system', lines(4000), 'System prompt for tags (empty is the built-in one)', { emptyOk: true }),
        auto('tag_user', lines(4000), 'User message for tags (empty is the built-in one)', { emptyOk: true }),
        auto('look_system', lines(4000), 'System prompt for Look for (empty is the built-in one)', { emptyOk: true }),
        auto('look_user', lines(4000), 'User message for Look for (empty is the built-in one)', { emptyOk: true }),
        ask('mode', pick('off', 'own', 'captioner'), 'Where tags come from', 'The other choices send your photos to a program or server.'),
        ask('urls', URLS, 'Addresses of the AI servers', 'Your photos and your access key are sent to these addresses.'),
        ask('managed_port', int(1024, 65000), 'First port for the built-in server', WARN_PORT)
      ],
      secrets: secret('api_key')
    }
  ],
  notIncluded: 'The access key, the library with its people and faces, thumbnails and the window place are not in a backup.'
}

// ---------- RulZ Image Tournament ----------

const imageTournament: AppSpec = {
  appId: 'image-tournament',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'ini',
      place: { base: 'appData', rel: 'RulZ Image Tournament/settings.ini', env: { name: 'RULZ_TOURNAMENT_DATA', is: 'dir', rel: 'RulZ Image Tournament/settings.ini' } },
      // Settings.Load() gives defaults for a missing file; a missing theme only brings back the first-run look question.
      missing: 'create',
      fields: [
        auto('theme', THEME_LD, 'Look'),
        // 2 is "Delete permanently" and never travels: 0 moves, 1 sends to the Recycle Bin, 3 leaves in place.
        auto('loserAction', pick(0, 1, 3), 'What happens to the pictures that lose'),
        auto('losersFolder', FOLDER, 'Folder for the pictures that lose', { emptyOk: true }),
        auto('subfolders', BOOL, 'Include subfolders'),
        auto('shuffle', BOOL, 'Shuffle the pictures'),
        auto('keepZoom', BOOL, 'Keep the zoom between pictures'),
        auto('viewMode', pick('SideBySide', 'Split'), 'How two pictures are shown'),
        auto('flip', BOOL, 'Flip view'),
        auto('blind', BOOL, 'Hide names until there is a champion'),
        auto('geninfo', BOOL, 'Show generation settings')
      ],
      secrets: []
    }
  ],
  notIncluded: 'The delete-permanently choice, which UI opens (old or new), the page size of the new UI, the last folder, the window place and the saved tournament are not in a backup.'
}

// ---------- RulZ Image Grid ----------

const imageGrid: AppSpec = {
  appId: 'image-grid',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'ini',
      place: { base: 'appData', rel: 'RulZ Image Grid/settings.ini', env: { name: 'RULZ_IMAGEGRID_DATA', is: 'dir', rel: 'RulZ Image Grid/settings.ini' } },
      missing: 'create',
      fields: [auto('theme', THEME_LD, 'Look')],
      secrets: []
    }
  ],
  notIncluded: 'Which UI opens (old or new) and the page size of the new UI are not in a backup.'
}

// ---------- RulZ Clip Extractor (Windows registry) ----------

const encodeFields = (group: string): FieldSpec[] => [
  auto(`${group}.codec`, pick('h264_nvenc', 'hevc_nvenc', 'av1_nvenc'), 'Video codec'),
  auto(`${group}.cq`, int(0, 51), 'Quality number (lower is better)'),
  auto(`${group}.preset`, pick('p1', 'p3', 'p4', 'p5', 'p6', 'p7'), 'Encoder speed'),
  auto(`${group}.audio`, pick('copy', 'aac', 'none'), 'What happens to the sound'),
  auto(`${group}.fps`, text(20), 'Frame rate (empty is the same as the source)', { emptyOk: true })
]

const clipExtractor: AppSpec = {
  appId: 'clip-extractor',
  stores: [
    {
      id: 'settings',
      label: 'Settings',
      format: 'registry',
      key: 'Software\\SimpleCut\\SimpleCut',
      missing: 'startOnce',
      fields: [
        auto('ui.theme', THEME_LD, 'Look'),
        ...encodeFields('defaults'),
        auto('defaults.prefer_lossless', BOOL, 'Choose lossless when the cut allows it'),
        auto('defaults.aspect', pick('Free', '16:9', '9:16', '4:3', '3:4', '1:1', '21:9', '2.39:1', '3:2', '2:3', 'Custom…'), 'Picture shape'),
        auto('defaults.custom_aspect', text(40), 'Own picture shape', { emptyOk: true }),
        auto('defaults.fixed_seconds', num(0.01, 1000000), 'Clip length in seconds'),
        auto('defaults.fixed_frames', int(1, 10000000), 'Clip length in frames'),
        auto('defaults.fixed_unit', pick('seconds', 'frames'), 'Clip length unit'),
        auto('quick.same_as_export', BOOL, 'Quick export uses the export choices'),
        auto('quick.lossless_when_possible', BOOL, 'Quick export is lossless when it can be'),
        ...encodeFields('quick'),
        auto('scene_sensitivity', pick('low', 'normal', 'high'), 'How sensitive scene cuts are'),
        auto('show_waveform', BOOL, 'Show the sound wave'),
        auto('waveform_span', num(1, 120), 'Seconds of sound wave shown'),
        auto('volume', int(0, 100), 'Volume'),
        auto('muted', BOOL, 'Muted'),
        auto('output_dir', FOLDER, 'Folder for clips and pictures', { emptyOk: true }),
        auto('last_export', FILE, 'Last exported file', { emptyOk: true }),
        auto('ref_photo', FILE, 'Reference photo for colour matching', { emptyOk: true }),
        auto('repair.colors.vertical', text(20), 'Colour of the vertical lines'),
        auto('repair.colors.horizontal', text(20), 'Colour of the horizontal lines'),
        auto('repair.colors.grid', text(20), 'Colour of the grid'),
        auto('repair.colors.horizon', text(20), 'Colour of the horizon line'),
        auto('repair.colors.tilt', text(20), 'Colour of the tilt line'),
        auto('repair.crop_opacity', int(0, 100), 'Opacity of the crop mask'),
        auto('repair.crop_grid', BOOL, 'Show the crop grid'),
        auto('repair.persp_autopreview', BOOL, 'Preview perspective changes by itself'),
        auto('repair.preset_dir', FOLDER, 'Folder for distortion repair settings', { emptyOk: true })
      ],
      secrets: []
    }
  ],
  notIncluded: 'The last distortion repair adjustments, clip lists, scene and sound caches are not in a backup.'
}

// ---------- RulZ ComfyUI Launcher ----------

const comfyProfiles: CollectionSpec = {
  path: at('profiles'),
  shape: 'list',
  label: 'ComfyUI profiles',
  maxItems: 50,
  match: [at('name'), at('comfy_dir')],
  fields: [
    auto('name', text(100), 'Profile name'),
    auto('comfy_dir', text(300), 'ComfyUI folder'),
    // Without it the app takes a new profile for one in WSL.
    ask('backend', pick('wsl', 'windows'), 'Where ComfyUI runs (Linux in WSL, or Windows)'),
    auto('restart_max_tries', int(1, 20), 'Automatic restarts allowed'),
    auto('restart_window_minutes', int(1, 1440), 'Minutes the restarts are counted over'),
    auto('log_to_file', BOOL, 'Also write the server output to a log file'),
    auto('idle_stop_minutes', int(0, 1440), 'Stop the server after this many idle minutes (0 is never)'),
    ask('distro', text(100), 'Linux (WSL) distribution'),
    ask('user', text(100), 'Linux (WSL) user'),
    ask('port', int(1, 65535), 'Port of the server', WARN_PORT),
    // 'select' needs the list of cards, which stays on its PC: without it the app refuses to start the server.
    ask('gpu_mode', pick('auto', 'cpu', 'least'), 'Which graphics cards the server uses'),
    ask('restart_on_crash', BOOL, 'Start again by itself after a crash', 'The server is started again by itself when it crashes.'),
    ask('auto_open', BOOL, 'Open the browser when the server is ready', 'A browser tab opens by itself each time the server is ready.'),
    ask('open_rulzflow', BOOL, 'Open RulZ Flow when the server is ready', 'A page opens by itself each time the server is ready.')
  ],
  required: [at('name'), at('comfy_dir')],
  // A new profile is one question for the whole entry, so what is dangerous in a profile (the Python program, the listen
  // address, keep running, start at sign-in, extra arguments, environment, commands) is not in the table at all.
  onNew: 'confirm',
  newId: { path: at('id'), form: 'hex8' }
}

const comfyLauncher: AppSpec = {
  appId: 'comfyui-launcher',
  stores: [
    {
      id: 'config',
      label: 'Settings and profiles',
      format: 'json',
      place: { base: 'appData', rel: 'RulZ ComfyUI Launcher/config.json' },
      // ConfigStore.load() starts one default profile for a missing file, and for a file with no profiles.
      missing: 'create',
      fields: [
        auto('settings.stagger_seconds', num(0, 120), 'Seconds between servers that start together'),
        auto('settings.stop_timeout', int(1, 300), 'Seconds to wait when stopping a server'),
        auto('settings.log_max_lines', int(200, 200000), 'Log lines kept on screen'),
        auto('settings.close_to_tray', BOOL, 'Close to the tray'),
        auto('settings.theme', THEME_LD, 'Look'),
        auto('settings.notify_ready', BOOL, 'Tell me when a server is ready'),
        auto('settings.notify_crash', BOOL, 'Tell me when a server crashes'),
        auto('settings.notify_stopped', BOOL, 'Tell me when a server stops'),
        auto('settings.ram_warn_percent', int(1, 50), 'Warn when free memory is below this percent'),
        auto('settings.ram_notify', BOOL, 'Also tell me about low memory'),
        auto('settings.log_file_max_mb', int(1, 500), 'Size of one log file in megabytes'),
        auto('settings.log_files_keep', int(1, 100), 'Log files kept for each profile'),
        ask('settings.autostart_checked', BOOL, 'Start the ticked profiles when you sign in',
          'The ticked servers start by themselves every time you sign in to Windows.'),
        ask('settings.control_http_enabled', BOOL, 'Control service', 'Starts a small control service on this PC.'),
        ask('settings.control_http_port', int(1024, 65535), 'Port of the control service', WARN_PORT)
      ],
      collections: [comfyProfiles],
      // The environment values, start commands, extra arguments and option values of a profile can hold keys.
      secrets: secret('profiles.*.env.*.*', 'profiles.*.pre_commands', 'profiles.*.extra_args', 'profiles.*.options.*.value')
    }
  ],
  notIncluded: 'Environment values, start commands, extra arguments, options, the Python program, the listen address, keep running, the ticked profiles, graphics card lists and the window place are not in a backup.'
}

// ---------- The table ----------

// workflow-to-bucket has no settings file (only a token the browser keeps), so it is not in the table.
export const SETTINGS_SPEC: readonly AppSpec[] = [
  rulzTrainer,
  musicTrainer,
  llmTrainer,
  trainerOptimizer,
  modelLibrary,
  hfManager,
  captioner,
  imagePreparer,
  imageCrawler,
  poseMatch,
  quantizationOptimizer,
  rulzStudio,
  modelMerger,
  llmSuite,
  codingAgent,
  imageOrganizer,
  imageTournament,
  imageGrid,
  clipExtractor,
  comfyLauncher
]
