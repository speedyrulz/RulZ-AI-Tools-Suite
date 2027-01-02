import type { CatalogApp } from './types'

// The apps in the suite. Their source is in apps/ in the suite repository, which also hosts their releases (tagged
// <id>-v<version>). Screenshots, icons and a README snapshot for each live in catalog/<id>/ (refresh the README
// copies with `npm run sync-catalog`).

export const SUITE_REPO = 'speedyrulz/RulZ-AI-Tools-Suite'

/** The categories, in the order the home page lists them, each with a line on what its apps are for. */
export const CATEGORIES: { name: string; blurb: string }[] = [
  { name: 'Training', blurb: 'Train LoRAs for image, video, music and language models' },
  { name: 'Datasets', blurb: 'Caption and clean up training images' },
  { name: 'Models', blurb: 'Find, check, share and shrink your model files' },
  { name: 'Images', blurb: 'Collect, sort, compare and lay out pictures' },
  { name: 'Video', blurb: 'Cut and repair clips, and make them bigger and sharper' },
  { name: 'LLM', blurb: 'Run local language models and build apps with them' },
  { name: 'ComfyUI', blurb: 'Start and manage your ComfyUI servers' },
  { name: 'Files', blurb: 'Browse and tidy the files on your PC' }
]

export const CATALOG: CatalogApp[] = [
  {
    id: 'rulz-trainer',
    name: 'RulZ AI Trainer',
    tagline: 'LoRA trainer for diffusion models, with a guided WebUI',
    description:
      'Train LoRAs for image models (Krea 2, MOSS-Image, Bria FIBO 2.0, Qwen-Image 2.1, FLUX 3 Klein, FLUX.2 Klein ' +
      '9B and 4B, Z-Image, Ideogram 4, SDXL, P-H3-Image and MiniMax-H3-Image) and video models (MiniMax H3, PAN 2, ' +
      'Wan 2.2, LTX-2.3 and LTX-2.5, from pictures or video clips) in your browser. A step-by-step wizard ' +
      'recommends every setting from your GPU memory and dataset, likeness probes score each checkpoint against ' +
      'your photos, and the Fleet tab queues runs ' +
      'on your vast.ai instances. The finished LoRAs load in ComfyUI (FIBO 2.0 LoRAs in diffusers; PAN 2 needs a ' +
      'ComfyUI build with PAN 2 support).',
    category: 'Training',
    repo: SUITE_REPO,
    path: 'apps/RulzTrainer',
    tagPrefix: 'rulz-trainer-v',
    branch: 'app/rulz-trainer',
    install: {
      kind: 'source',
      setup: [{ label: 'Installing the Python environment and CUDA PyTorch', run: ['install.bat'] }]
    },
    launch: {
      target: 'run_webui.bat',
      icon: 'assets\\icon.ico',
      options: [
        {
          id: 'tailscale',
          label: 'Tailscale remote access',
          hint:
            'Also serves the WebUI over HTTPS to your own Tailscale devices (tailscale serve). Needs Tailscale ' +
            'installed and logged in, with HTTPS certificates on for the tailnet.',
          env: { RULZ_TAILSCALE: '1' }
        },
        {
          id: 'console',
          label: 'Show console window',
          hint:
            'Starts the app in a console window that shows its output, as before. Closing that window stops the app. ' +
            'Off: the app runs with an icon in the system tray (notification area) instead.',
          env: { RULZ_CONSOLE: '1' }
        }
      ]
    },
    requirements: [
      { id: 'python', note: 'Python 3.10 to 3.12' },
      { id: 'nvidia', note: 'CUDA GPU; 16 GB of VRAM or more recommended' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulzTrainer',
    receives: { file: 'rulz-receive.json', kinds: ['folder'] },
    jobs: { file: 'rulz-jobs.json', module: 'rulztrainer.jobs', python: 'venv\\Scripts\\python.exe', kinds: ['dataset-check', 'train', 'lora-test'] },
    webui: { port: 7870, trayName: 'RulZ AI Trainer' },
    gpuHeavy: true,
    needsTorch: true,
    longJob: true,
    notes: [
      'Setup downloads CUDA PyTorch and the training libraries (about 4 GB).',
      'Base models (about 10 to 35 GB each, up to 50 GB for the biggest) are downloaded later from the WebUI, into this folder.',
      'Launch puts an icon in the system tray and opens the app in your browser. Right-click the icon to open the app again, open its log, or quit it.',
      'Turn on Tailscale remote access on this page to use the WebUI from your laptop or phone; the tray icon menu has Open Tailscale address.'
    ],
    worksWith: [
      { id: 'trainer-optimizer', why: 'Suggests starting settings, reads runs from here and queues new ones.' },
      { id: 'image-preparer', why: 'Cleans up and crops your images before you train here.' },
      { id: 'training-captioner', why: 'Writes caption files for the images you train on here.' },
      { id: 'model-library', why: 'Lists the LoRAs you train here and links each to its run.' },
      { id: 'hf-manager', why: 'Uploads LoRAs and model cards from here to Hugging Face.' },
      { id: 'comfyui-launcher', why: 'Lets this app detect your ComfyUI folder to copy finished LoRAs there.' }
    ],
    highlights: [
      'Image and video models',
      'Wizard with recommended settings',
      'Likeness probes',
      'Multi-GPU and vast.ai fleet',
      'ComfyUI-ready LoRAs'
    ],
    keywords: ['lora', 'loras', 'training', 'finetune', 'fine-tune']
  },
  {
    id: 'music-trainer',
    name: 'RulZ Music Trainer',
    tagline: 'LoRA trainer for local music models, with a guided WebUI',
    description:
      'Train LoRAs (or full fine-tunes) for ACE-Step 1.5 (2B and XL, MIT weights) from songs with lyrics and captions, ' +
      'and for Stable Audio 3 (instrumental music and sound effects). Render samples with WebUI players, compare ' +
      'checkpoints by ear and export LoRAs for ComfyUI. Trains on this PC or on rented vast.ai GPUs. YuE2 and HeartMuLa ' +
      '(songs with vocals) train too, so far checked on tiny test models only. MiniMax-Music3 is planned.',
    category: 'Training',
    repo: SUITE_REPO,
    path: 'apps/rulz-music-trainer',
    tagPrefix: 'music-trainer-v',
    branch: 'app/music-trainer',
    install: { kind: 'source', setup: [{ label: 'Installing the Python environment and CUDA PyTorch', run: ['install.bat'] }] },
    launch: {
      target: 'run_webui.bat',
      icon: 'assets\\icon.ico',
      options: [
        {
          id: 'console',
          label: 'Show console window',
          hint:
            'Starts the app in a console window that shows its output, as before. Closing that window stops the app. ' +
            'Off: the app runs with an icon in the system tray (notification area) instead.',
          env: { RULZ_CONSOLE: '1' }
        }
      ]
    },
    requirements: [
      { id: 'python', note: 'Python 3.10 to 3.12' },
      { id: 'nvidia', note: 'NVIDIA CUDA GPU; 16 GB of VRAM is enough for ACE-Step 1.5 2B' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulzMusicTrainer',
    webui: { port: 7880, trayName: 'RulZ Music Trainer' },
    gpuHeavy: true,
    needsTorch: true,
    longJob: true,
    notes: [
      'Setup downloads CUDA PyTorch and libraries (about 4 GB).',
      'The first run of a model downloads it into the Hugging Face cache: about 11 GB for ACE-Step 1.5, 3.5 GB for Stable Audio 3 Small, 10.5 GB for Medium.',
      'Launch puts an icon in the system tray and opens the app in your browser. Right-click the icon to open the app again, open its log, or quit it.',
      'Train only on music you have the rights to: your own, licensed, or public domain.'
    ],
    highlights: ['ACE-Step 1.5 and Stable Audio 3', 'Players for every sample', 'ComfyUI-ready exports', 'Runs on a 16 GB GPU'],
    keywords: ['lora', 'loras', 'training', 'audio', 'songs', 'ace-step', 'stable audio']
  },
  {
    id: 'llm-trainer',
    name: 'RulZ LLM Trainer',
    tagline: 'LoRA trainer for local LLMs on 16 GB GPUs, with a WebUI',
    description: 'Train LoRA adapters for local language models on one or two 16 GB cards (Two copies for speed, or Split model for larger models such as 14B), including long agent sessions exported from RulZ LLM Suite. Bases load in bf16, int8 or 4-bit, and finished adapters export as GGUF for RulZ LLM Suite. MoE models, DPO and full fine-tuning are planned.',
    category: 'Training',
    repo: SUITE_REPO,
    path: 'apps/rulz-llm-trainer',
    tagPrefix: 'llm-trainer-v',
    branch: 'app/llm-trainer',
    install: { kind: 'source', setup: [{ label: 'Installing the Python environment and CUDA PyTorch', run: ['install.bat'] }] },
    launch: {
      target: 'run_webui.bat',
      icon: 'assets\\icon.ico',
      options: [
        {
          id: 'console',
          label: 'Show console window',
          hint:
            'Starts the app in a console window that shows its output, as before. Closing that window stops the app. ' +
            'Off: the app runs with an icon in the system tray (notification area) instead.',
          env: { RULZ_CONSOLE: '1' }
        }
      ]
    },
    requirements: [
      { id: 'python', minVersion: '3.12', keepsVenv: 'venv', note: 'Python 3.12' },
      { id: 'nvidia', note: 'NVIDIA CUDA GPU with 16 GB of VRAM' },
      { id: 'git', optional: true, note: "Fetches llama.cpp's converter for GGUF export and lets the launcher update it" }
    ],
    folderName: 'RulzLlmTrainer',
    webui: { port: 7890, trayName: 'RulZ LLM Trainer' },
    gpuHeavy: true,
    needsTorch: true,
    longJob: true,
    notes: [
      'Setup downloads CUDA PyTorch and libraries (about 4 GB).',
      'Base models come from Hugging Face, for example Qwen3-8B (about 16 GB).',
      'Launch puts an icon in the system tray and opens the app in your browser at http://localhost:7890. Right-click the icon to open the app again, open its log, or quit it.'
    ],
    worksWith: [
      { id: 'llm-suite', why: 'Exports sessions you can train on here, and loads the finished adapters.' }
    ],
    highlights: ['One or two 16 GB GPUs', 'Two copies or Split model', 'Long agent sessions from LLM Suite', 'bf16, int8 and 4-bit bases', 'GGUF adapters for LLM Suite'],
    keywords: ['lora', 'loras', 'training', 'finetune', 'fine-tune', 'adapter', 'language model']
  },
  {
    id: 'trainer-optimizer',
    name: 'RulZ AI Trainer Optimizer',
    tagline: 'Character LoRA starting settings, run analysis and an AI opinion',
    description:
      'Recommends starting settings for a character LoRA in RulZ AI Trainer, one model at a time, drawn from ' +
      'community reports and measured runs. Every setting shows the value, the reason, a confidence and the ' +
      'sources. Export the config or queue it on this PC or on vast.ai, read finished runs to see what went ' +
      'wrong and get a corrected next config, and ask Claude Code, Codex, Grok Build or Antigravity for a ' +
      'second opinion. It does not train anything and needs no GPU.',
    category: 'Training',
    repo: SUITE_REPO,
    path: 'apps/RulZ-AI-Trainer-Optimizer',
    tagPrefix: 'trainer-optimizer-v',
    branch: 'app/trainer-optimizer',
    install: {
      kind: 'source',
      setup: [
        { label: 'Creating the Python environment', run: ['python', '-m', 'venv', '.venv'] },
        {
          label: 'Installing NiceGUI, PyYAML and Pillow',
          run: ['.venv\\Scripts\\python.exe', '-m', 'pip', 'install', '-r', 'requirements.txt']
        }
      ]
    },
    launch: {
      target: 'start-windows.bat',
      icon: 'assets\\icon.ico',
      options: [
        {
          id: 'console',
          label: 'Show console window',
          hint:
            'Starts the app in a console window that shows its output, as before. Closing that window stops the app. ' +
            'Off: the app runs with an icon in the system tray (notification area) instead.',
          env: { RULZ_CONSOLE: '1' }
        }
      ]
    },
    requirements: [
      { id: 'python', minVersion: '3.11', note: 'Python 3.11 or newer. RulZ AI Trainer is optional, and only for Validate and Queue.' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulZ AI Trainer Optimizer',
    webui: { port: 8775, settingsDir: 'RulZ-AI-Trainer-Optimizer', trayName: 'RulZ AI Trainer Optimizer' },
    notes: [
      'Setup installs NiceGUI, PyYAML and Pillow. The app does not train anything and needs no GPU.',
      'Launch puts an icon in the system tray and opens the app in your browser at http://localhost:8775. Right-click the icon to open the app again, open its log, or quit it.',
      'RulZ AI Trainer is optional. Validate and Queue need an install on this PC, and vast.ai also needs the fleet set up there. A trainer folder next to this app is found by itself.',
      'The recommendations are a starting point. They have not yet been checked against a finished training run.',
      'Settings are kept in %APPDATA%\\RulZ-AI-Trainer-Optimizer, separate from the program.'
    ],
    worksWith: [
      { id: 'rulz-trainer', why: 'Trains your LoRAs; this app reads its run folders and adds to its queue.' }
    ],
    highlights: [
      'Starting settings per model',
      'Queue locally or on vast.ai',
      'Analyse runs and propose fixes',
      'Ask Claude, Codex, Grok or Antigravity'
    ],
    keywords: ['settings', 'config', 'recommendations', 'advisor']
  },
  {
    id: 'model-library',
    name: 'RulZ Model Library',
    tagline: 'Every model file on this PC in one table, duplicates and damage found',
    description:
      'Lists the checkpoints, LoRAs, VAEs, text encoders and GGUF models on this PC: your ComfyUI models folder in ' +
      'WSL, RulZ AI Trainer outputs, the LLM Suite models folder, the Hugging Face cache and any folder you add. ' +
      'It reads the training details stored in each file, hashes them in the background to find duplicates and ' +
      'damaged copies, names files from Civitai and the Hugging Face cache, and links each LoRA to the RulZ AI ' +
      'Trainer run that made it. It can also rename, move and delete them: every action shows its plan first, and ' +
      'deleted files wait in a holding folder you can restore from.',
    category: 'Models',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Model-Library',
    tagPrefix: 'model-library-v',
    branch: 'app/model-library',
    install: {
      kind: 'source',
      setup: [
        { label: 'Creating the Python environment', run: ['python', '-m', 'venv', '.venv'] },
        {
          label: 'Installing NiceGUI',
          run: ['.venv\\Scripts\\python.exe', '-m', 'pip', 'install', '-r', 'requirements.txt']
        }
      ]
    },
    launch: {
      target: 'start-windows.bat',
      icon: 'assets\\icon.ico',
      options: [
        {
          id: 'console',
          label: 'Show console window',
          hint:
            'Starts the app in a console window that shows its output, as before. Closing that window stops the app. ' +
            'Off: the app runs with an icon in the system tray (notification area) instead.',
          env: { RULZ_CONSOLE: '1' }
        }
      ]
    },
    requirements: [
      { id: 'python', minVersion: '3.11', note: 'Python 3.11 or newer' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulZ Model Library',
    webui: { port: 8785, settingsDir: 'RulZ-Model-Library', trayName: 'RulZ Model Library' },
    notes: [
      'Setup installs NiceGUI. The app needs no GPU.',
      'Launch puts an icon in the system tray and opens the app in your browser at http://localhost:8785. Right-click the icon to open the app again, open its log, or quit it.',
      'Folders in WSL are read by a small helper that runs inside the distro with its own python3, which is much faster than reading them from Windows.',
      'Civitai lookups send only the file’s SHA-256, and only when you ask or turn on automatic lookup.',
      'Settings and the index are kept in %APPDATA%\\RulZ-Model-Library, separate from the program.'
    ],
    worksWith: [
      { id: 'rulz-trainer', why: 'Trains the LoRAs that this app lists and links to their runs.' },
      { id: 'llm-suite', why: 'Stores its models in a folder this app lists.' },
      { id: 'quantization-optimizer', why: 'Builds the nvfp4 and int8 mixed models that this app lists.' }
    ],
    highlights: ['Every model folder in one table', 'Duplicates and damaged copies', 'Civitai and HF names', 'LoRA to training run', 'Safe rename, move and delete'],
    keywords: ['models', 'checkpoints', 'safetensors', 'gguf', 'duplicates', 'civitai']
  },
  {
    id: 'image-organizer',
    name: 'RulZ Image Organizer',
    tagline: 'Finds and groups the faces in your photo library, fully offline',
    description:
      'A photo library that works like Google Photos’ People view. Add folders and it detects every face, groups ' +
      'them by person, and lets you search by person, expression, head direction and body pose. Nothing leaves your PC.',
    category: 'Images',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Image-Organizer',
    tagPrefix: 'image-organizer-v',
    branch: 'main',
    install: { kind: 'zip', asset: '^RulZ-Image-Organizer-v[\\d.]+-win64\\.zip$' },
    launch: { target: 'RulZ Image Organizer.exe' },
    requirements: [],
    folderName: 'RulZ Image Organizer',
    notes: ['Library data is kept in %LOCALAPPDATA%\\RulZ Image Organizer, separate from the program.'],
    worksWith: [
      { id: 'training-captioner', why: 'Holds the vision model server settings this app can use for AI tagging.' },
      { id: 'pose-match', why: 'Ranks the photos you find here by how well the body pose matches.' }
    ],
    highlights: ['Face grouping', 'Keeps your corrections', 'Search by expression & pose', 'HEIC support', 'Runs offline'],
    keywords: ['photos', 'faces', 'people', 'face recognition', 'gallery']
  },
  {
    id: 'image-tournament',
    name: 'RulZ Image Tournament',
    tagline: 'Finds your favorite image, two at a time',
    description:
      'A single-elimination tournament for your images. Compare two side by side or in a split view with synced ' +
      'zoom and pan, keep one, and the other goes to a Losers folder (or the Recycle Bin, or stays where it is) ' +
      'until one champion is left.',
    category: 'Images',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Image-Tournament',
    tagPrefix: 'image-tournament-v',
    branch: 'main',
    install: { kind: 'zip', asset: '^RulZ-Image-Tournament-v[\\d.]+-win64\\.zip$' },
    launch: { target: 'RulZ Image Tournament.exe' },
    requirements: [{ id: 'dotnet-fx' }],
    folderName: 'RulZ Image Tournament',
    detect: ['%LOCALAPPDATA%\\Programs\\RulZ Image Tournament\\RulZ Image Tournament.exe'],
    notes: ['A single .exe. Settings and tournament progress are kept in %APPDATA%\\RulZ Image Tournament.'],
    highlights: ['Side by side & split view', 'Synced zoom and pan', 'Undo', 'Resumes where you left off'],
    keywords: ['compare', 'pick', 'best', 'versus', 'bracket']
  },
  {
    id: 'llm-suite',
    name: 'RulZ LLM Suite',
    tagline: 'Run local LLMs with llama.cpp: models, chat, tools and an API server',
    description:
      'A desktop app for running local LLMs in your own llama.cpp build. Browse your GGUF models, load them with a ' +
      'memory estimate (MoE experts can stay in system RAM), chat with streaming and reasoning blocks, use MCP ' +
      'tools, write novels in Writing mode (and from your phone with RulZ Writer for Android, the QR code in the ' +
      'Phone app box on this page), analyse or clone programs on the Reverse Engineering page, and serve OpenAI- and ' +
      'Anthropic-compatible APIs.',
    category: 'LLM',
    repo: SUITE_REPO,
    path: 'apps/rulz-llm-suite',
    tagPrefix: 'llm-suite-v',
    branch: 'main',
    install: {
      kind: 'installer',
      asset: '^RulZ-LLM-Suite-Setup-[\\d.]+\\.exe$',
      uninstallName: 'RulZ LLM Suite',
      shortcutName: 'RulZ LLM Suite'
    },
    launch: { target: 'RulZ LLM Suite.exe' },
    requirements: [
      { id: 'nvidia', optional: true, note: 'For GPU offload in llama.cpp' },
      { id: 'python', optional: true, note: 'For the calc tool of Reverse Engineering mode' }
    ],
    folderName: 'RulZ LLM Suite',
    gpuHeavy: true,
    longJob: true,
    notes: [
      'Needs a llama.cpp build with llama-server.exe; set its folder in the app under Settings ▸ Engine.',
      'Models are read from C:\\LLM unless you pick another folder under Settings ▸ Models.',
      'The Writing mode phone app (RulZ Writer for Android) needs Tailscale on this computer and the phone (same ' +
        'account), and "Let my phone connect" turned on under Settings ▸ Phone access.',
      'Installs with its own setup program (silently), and can be removed from Windows Settings too.'
    ],
    phoneApp: 'writer-android',
    worksWith: [
      { id: 'coding-agent', why: 'Builds apps with the models you run here.' },
      { id: 'llm-trainer', why: 'Trains LoRA adapters on sessions you export here, for use in this app.' },
      { id: 'model-library', why: "Lists the files in this app's models folder and finds duplicates and damage." },
      { id: 'rulz-studio', why: 'Asks the model server here to expand and vary its picture prompts.' }
    ],
    highlights: ['GGUF model library', 'Chat with tools (MCP)', 'Speculative decoding', 'Local OpenAI/Anthropic API'],
    keywords: ['llama', 'llama.cpp', 'chat', 'gguf', 'server', 'api', 'writing']
  },
  {
    id: 'coding-agent',
    name: 'RulZ Coding Agent',
    tagline: 'Describe an app in plain English and a local AI model builds it',
    description:
      'Type what you want ("make a video upscaler with a drag-and-drop window") and a local model creates the files, ' +
      'installs what is needed, runs the app, reads the errors and fixes them, asking for your OK before risky steps. ' +
      'Every task can be undone, and History takes the project back to before any earlier one. It talks to RulZ ' +
      'LLM Suite, so nothing leaves your computer, and its Android app (the QR code in the Phone app box on this ' +
      'page) lets you follow and steer it from your phone.',
    category: 'LLM',
    repo: SUITE_REPO,
    path: 'apps/rulz-coding-agent',
    tagPrefix: 'coding-agent-v',
    branch: 'main',
    install: {
      kind: 'installer',
      asset: '^RulZ-Coding-Agent-Setup-[\\d.]+\\.exe$',
      uninstallName: 'RulZ Coding Agent',
      shortcutName: 'RulZ Coding Agent'
    },
    launch: { target: 'RulZ Coding Agent.exe' },
    requirements: [{ id: 'git', optional: true, note: 'Lets Undo keep full restore points' }],
    folderName: 'RulZ Coding Agent',
    notes: [
      'Needs a model server: in RulZ LLM Suite open the Developer page and start the server (Qwen3-Coder works best).',
      'The phone app needs Tailscale on this computer and the phone (same account), and the "Let my phone ' +
        'connect" switch turned on under Settings ▸ Phone access.',
      'Installs with its own setup program (silently), and can be removed from Windows Settings too.'
    ],
    phoneApp: 'coding-agent-android',
    worksWith: [
      { id: 'llm-suite', why: 'Runs the model server this app talks to.', needed: true }
    ],
    highlights: ['Plain-English app building', 'Asks before risky steps', 'Undo and task history', 'Runs fully local'],
    keywords: ['code', 'coder', 'programming', 'developer', 'build apps']
  },
  {
    id: 'training-captioner',
    name: 'Rulz Training Captioner',
    tagline: 'Captions image datasets with a local vision LLM',
    description:
      'Caption training datasets with a local vision model. A thumbnail grid with an editable caption under every ' +
      'image, saved as .txt files next to them. Runs llama.cpp across one or more GPUs, uses any ' +
      'OpenAI-compatible server, or rents a vast.ai GPU for one job.',
    category: 'Datasets',
    repo: SUITE_REPO,
    path: 'apps/Rulz-Training-Captioner',
    tagPrefix: 'training-captioner-v',
    branch: 'app/training-captioner',
    install: {
      kind: 'source',
      setup: [
        { label: 'Creating the Python environment', run: ['python', '-m', 'venv', '.venv'] },
        {
          label: 'Installing PySide6 and requests',
          run: ['.venv\\Scripts\\python.exe', '-m', 'pip', 'install', '-r', 'requirements.txt']
        }
      ]
    },
    launch: { target: '.venv\\Scripts\\pythonw.exe', args: ['main.py'], icon: 'assets\\icon.ico' },
    requirements: [
      { id: 'python', note: 'Python 3.10 or newer' },
      { id: 'nvidia', optional: true, note: 'For managed llama.cpp mode' }
    ],
    components: [
      {
        id: 'llama-cpp',
        label: 'llama.cpp (CUDA 13 build)',
        description: 'The llama-server the app starts in managed mode. Skip it if you use LM Studio, Ollama or vLLM.',
        sizeHint: 'about 700 MB',
        default: true,
        repo: 'ggml-org/llama.cpp',
        assets: ['^llama-b\\d+-bin-win-cuda-13\\.\\d+-x64\\.zip$', '^cudart-llama-bin-win-cuda-13\\.\\d+-x64\\.zip$'],
        dest: 'llama.cpp'
      }
    ],
    folderName: 'Rulz Training Captioner',
    receives: { file: 'rulz-receive.json', kinds: ['folder'] },
    jobs: { file: 'rulz-jobs.json', module: 'captioner.jobs', python: '.venv\\Scripts\\python.exe', kinds: ['caption'] },
    gpuHeavy: true,
    longJob: true,
    notes: [
      'You also need a vision-capable GGUF model and its mmproj file (Qwen-VL, Gemma 3, MiniCPM-V…).',
      'Settings and saved prompts are kept in %APPDATA%\\RulzCaptioner, separate from the program.'
    ],
    worksWith: [
      { id: 'rulz-trainer', why: 'Trains on the caption files this app writes.' },
      { id: 'image-preparer', why: 'Cleans up and crops images before you caption them here.' },
      { id: 'image-organizer', why: 'Can use the server you set up here for its AI tagging.' }
    ],
    highlights: ['Editable caption grid', 'Multi-GPU parallel or split', 'Custom prompts', 'Any OpenAI-compatible server'],
    keywords: ['caption', 'captions', 'tag', 'tagger', 'dataset', 'vlm']
  },
  {
    id: 'clip-extractor',
    name: 'RulZ Simple Video Clip Extractor',
    tagline: 'Frame-accurate clip extraction with lossless cuts and NVENC export',
    description:
      'A small video trimmer: step frame by frame or keyframe by keyframe, mark In and Out, and export losslessly or ' +
      're-encoded with NVIDIA NVENC. A clip list exports several clips of a video in one go, scene cuts find where ' +
      'the shots change, and a sound waveform under the timeline helps place In and Out. Crop, rotate, ' +
      'fixed-length clips, Quick export and skin-tone colour matching included, plus a ' +
      'Distortion repair window (lens, perspective, horizon, reshape and miniature effect) applied to the preview, ' +
      'frame PNGs and every export.',
    category: 'Video',
    repo: SUITE_REPO,
    path: 'apps/rulz-simple-video-clip-extractor',
    tagPrefix: 'clip-extractor-v',
    branch: 'main',
    install: { kind: 'zip', asset: '^RulZ-Simple-Video-Clip-Extractor-v[\\d.]+-win64\\.zip$' },
    launch: { target: 'RulZ Clip Extractor.exe' },
    requirements: [
      { id: 'ffmpeg', note: 'ffmpeg and ffprobe on PATH' },
      { id: 'nvidia', optional: true, note: 'For NVENC export' }
    ],
    folderName: 'RulZ Clip Extractor',
    highlights: ['Frame-accurate', 'Lossless cuts', 'NVENC export', 'Crop & colour match', 'Distortion repair'],
    keywords: ['trim', 'cut', 'cutter', 'editor', 'ffmpeg', 'crop']
  },
  {
    id: 'rulz-video-upscaler',
    name: 'RulZ Video Upscaler',
    tagline: 'Makes videos and pictures bigger and sharper on your NVIDIA card',
    description:
      'Open a clip or a picture, pick Full HD or 2K, and an AI model on your own graphics card redraws it with finer ' +
      'detail. Draw boxes around faces, signs or objects to give them extra care, each with its own words and photo; a ' +
      'box can follow its subject. Hard cuts are found, so every shot is done on its own, and you can leave shots out. ' +
      'Afterwards you compare before and after on one timeline. Finished parts are kept, so a second start only renders ' +
      'what changed, and your source file is never replaced. A mode that turns a normal clip into HDR10 is experimental. ' +
      'The rendering is done by WanGP with the LTX-2.5 model: the app sets WanGP up for you, or uses the one you have.',
    category: 'Video',
    repo: SUITE_REPO,
    path: 'apps/rulz-video-upscaler',
    tagPrefix: 'rulz-video-upscaler-v',
    branch: 'main',
    install: {
      kind: 'installer',
      asset: '^RulZ-Video-Upscaler-Setup-[\\d.]+\\.exe$',
      uninstallName: 'RulZ Video Upscaler',
      shortcutName: 'RulZ Video Upscaler'
    },
    launch: { target: 'RulZ Video Upscaler.exe' },
    requirements: [{ id: 'nvidia', note: 'NVIDIA RTX card with driver 580 or newer' }],
    folderName: 'RulZ Video Upscaler',
    gpuHeavy: true,
    longJob: true,
    notes: [
      'Scenery and slow things gain the most. Small faces that move fast are only enlarged, as the model gets them wrong.',
      'Tested on one clip, at Full HD, on an RTX 4060 Ti with 16 GB. About 45 GB of main memory were in use. 2K, HDR, still pictures and PCs with 32 GB or less were not tried yet.',
      'The app itself is small. The engine is set up from inside it: about 10 GB for WanGP and its Python, in a folder you pick.',
      'About 43 GB of models are downloaded at the first render, only after you agreed to their license in the app. The first HDR render downloads 1.3 GB more.',
      'You already have WanGP? Pick its folder in the app: it installs and updates nothing there, and finds the models you have.',
      'WanGP and the LTX-2.5 models have licenses of their own. Companies with $10 million or more yearly revenue need a paid license for the models.',
      'Installs with its own setup program (silently), and can be removed from Windows Settings too. The engine folder stays until you delete it.'
    ],
    worksWith: [{ id: 'rulz-studio', why: 'Sends its finished clips here and gets them back larger and sharper.' }],
    highlights: ['Full HD or 2K', 'Boxes for faces and objects', 'Shot by shot', 'Before and after compare', 'Finished parts are kept'],
    keywords: ['upscale', 'upscaler', 'upscaling', 'enhance', 'sharpen', 'restore', 'super resolution', 'resolution', '2k', 'hdr', 'ltx', 'wangp']
  },
  {
    id: 'rulz-image-crawler',
    name: 'RulZ Image Crawler',
    tagline: 'Saves the images from a website or folder that match your description',
    description:
      'Describe what you want ("women with red hair", "sunsets over the sea"), point it at a website or a folder, ' +
      'and a local vision model checks every picture and saves the ones that match, full size where it can find ' +
      'them. The pictures are checked on your own NVIDIA GPU, not by an online service.',
    category: 'Images',
    repo: SUITE_REPO,
    path: 'apps/rulz-image-crawler',
    tagPrefix: 'rulz-image-crawler-v',
    branch: 'app/rulz-image-crawler',
    install: {
      kind: 'source',
      setup: [
        { label: 'Creating the Python environment', run: ['python', '-m', 'venv', '.venv'] },
        {
          label: 'Installing the app and its Python packages',
          run: ['.venv\\Scripts\\python.exe', '-m', 'pip', 'install', '-e', '.\\image_detection', '-e', '.\\crawler_app']
        },
        {
          label: 'Installing the browser it crawls with (Chromium)',
          run: ['.venv\\Scripts\\python.exe', '-m', 'playwright', 'install', 'chromium']
        },
        {
          label: 'Downloading the vision model (about 9.7 GB)',
          run: ['.venv\\Scripts\\python.exe', 'image_detection\\scripts\\download_model.py']
        }
      ]
    },
    launch: {
      target: 'Start Image Crawler.bat',
      icon: 'assets\\icon.ico',
      options: [
        {
          id: 'console',
          label: 'Show console window',
          hint:
            'Starts the app in a console window that shows its output, as before. Closing that window stops the app. ' +
            'Off: the app runs with an icon in the system tray (notification area) instead.',
          env: { RULZ_CONSOLE: '1' }
        }
      ]
    },
    requirements: [
      { id: 'python', minVersion: '3.11', note: 'Python 3.11 or newer' },
      { id: 'nvidia', note: 'NVIDIA GPU with about 12 GB of VRAM or more' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    components: [
      {
        id: 'llama-cpp',
        label: 'llama.cpp (CUDA 13 build)',
        description: 'The llama-server that runs the vision model. Skip it if LM Studio is installed (it uses its llama.cpp).',
        sizeHint: 'about 700 MB',
        default: true,
        repo: 'ggml-org/llama.cpp',
        assets: ['^llama-b\\d+-bin-win-cuda-13\\.\\d+-x64\\.zip$', '^cudart-llama-bin-win-cuda-13\\.\\d+-x64\\.zip$'],
        dest: 'llama.cpp'
      }
    ],
    folderName: 'RulZ Image Crawler',
    jobs: { file: 'rulz-jobs.json', module: 'crawler_app.jobs', python: '.venv\\Scripts\\python.exe', kinds: ['crawl'] },
    webui: { port: 8000, trayName: 'RulZ Image Crawler' },
    gpuHeavy: true,
    longJob: true,
    notes: [
      'Setup downloads the Qwen3-VL vision model (about 9.7 GB) and a Chromium browser for crawling (about 150 MB).',
      'Launch puts an icon in the system tray and opens the app in your browser. Right-click the icon to open the app again, open its log, or quit it.',
      'Matched images are saved in the output folder inside the install folder.'
    ],
    worksWith: [
      { id: 'image-preparer', why: 'Cleans up and crops the images you save here.' }
    ],
    highlights: ['Websites or folders', 'Describe it in plain words', 'Full-size originals', 'Uses every GPU'],
    keywords: ['scrape', 'scraper', 'download', 'website', 'spider']
  },
  {
    id: 'image-preparer',
    name: 'RulZ Image Preparer',
    tagline: 'Cleans up and crops image datasets before training',
    description:
      'Drop in a folder of training images and clean them up in one go: remove color noise, remove JPEG ' +
      'compression artifacts (a fast filter, or an AI model on your GPU for the best quality) and sharpen detail ' +
      'back up. Global sliders set every image at once, any image can be fine-tuned on its own with a side-by-side ' +
      'or slider before/after view, shadows can be painted over to brighten them to match their surroundings, and ' +
      'Save all writes them out. Auto crop crops pictures to whatever you ' +
      'describe (a face, a dog), found by the SAM 3.1 AI model, and can clean them up in the same pass.',
    category: 'Datasets',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Image-Preparer',
    tagPrefix: 'image-preparer-v',
    branch: 'app/image-preparer',
    install: {
      kind: 'source',
      setup: [
        { label: 'Creating the Python environment', run: ['python', '-m', 'venv', '.venv'] },
        {
          label: 'Installing PySide6, OpenCV and NumPy',
          run: ['.venv\\Scripts\\python.exe', '-m', 'pip', 'install', '-r', 'requirements.txt']
        }
      ]
    },
    launch: { target: '.venv\\Scripts\\pythonw.exe', args: ['run.py'], icon: 'assets\\icon.ico' },
    requirements: [
      { id: 'python', note: 'Python 3.10 or newer' },
      { id: 'nvidia', optional: true, note: 'For the Best quality (AI) JPEG mode and Auto crop' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulZ Image Preparer',
    receives: { file: 'rulz-receive.json', kinds: ['folder', 'pictures'] },
    jobs: { file: 'rulz-jobs.json', module: 'rulz.jobs', python: '.venv\\Scripts\\python.exe', kinds: ['prepare'] },
    notes: [
      'Setup installs the app’s Python packages (about 160 MB to download, 440 MB on disk).',
      'Best quality JPEG mode is optional: the first time you pick it, the app offers to install CUDA PyTorch ' +
        '(about 3 GB) and download the FBCNN model (288 MB) into %LOCALAPPDATA%\\RulZ\\Image Preparer.',
      'Auto crop is optional too: the first time you use it, the app offers to install CUDA PyTorch (shared with ' +
        'Best quality), Transformers and TorchVision (about 100 MB), and to download the SAM 3.1 model (1.7 GB).'
    ],
    worksWith: [
      { id: 'rulz-image-crawler', why: 'Saves images from a website or folder that you can prepare here.' },
      { id: 'training-captioner', why: 'Captions the images you prepare here.' },
      { id: 'rulz-trainer', why: 'Trains a LoRA on the dataset you prepare here.' }
    ],
    highlights: ['Color noise removal', 'JPEG artifact removal (fast or AI)', 'Auto crop with SAM 3.1', 'Shadow lift', 'Global + per-image'],
    keywords: ['denoise', 'jpeg', 'sharpen', 'crop', 'dataset', 'cleanup']
  },
  {
    id: 'image-grid',
    name: 'RulZ Image Grid',
    tagline: 'Arranges images into a labelled grid and exports it as one picture',
    description:
      'Drop in images or a folder and lay them out in a grid with their file names underneath and your own row and ' +
      'column labels. Drag tiles to rearrange them, set the columns, padding, text and background, then export the ' +
      'whole grid as one PNG or JPG at 1 to 200% of full resolution, with the exact size shown before you save.',
    category: 'Images',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Image-Grid',
    tagPrefix: 'image-grid-v',
    branch: 'main',
    install: { kind: 'zip', asset: '^RulZ-Image-Grid-v[\\d.]+-win64\\.zip$' },
    launch: { target: 'RulZ Image Grid.exe' },
    requirements: [{ id: 'dotnet-fx' }],
    folderName: 'RulZ Image Grid',
    detect: ['%LOCALAPPDATA%\\Programs\\RulZ Image Grid\\RulZ Image Grid.exe'],
    notes: ['A single .exe. Settings are kept in %APPDATA%\\RulZ Image Grid.'],
    highlights: ['Drag-and-drop layout', 'Row & column labels', 'Full-resolution export', 'PNG or JPG'],
    keywords: ['collage', 'contact sheet', 'montage', 'comparison', 'labels']
  },
  {
    id: 'pose-match',
    name: 'RulZ Pose and Body Match',
    tagline: 'Ranks reference images by how closely the body pose matches yours',
    description:
      'Pick an input image and a folder of reference images, and the app ranks the references by how closely the ' +
      "person's body pose and facing direction match the person in the input image. It shows the best matches first, " +
      'with a compare view that shows the two people side by side with their skeletons, and you can drag a match onto ' +
      "ComfyUI's page. Two pose engines are built in: NLF, which needs an NVIDIA graphics card, and RTMW3D-x, which " +
      'runs on the CPU. Your reference images are only read, never changed.',
    category: 'Images',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Pose-and-Body-Match',
    tagPrefix: 'pose-match-v',
    branch: 'app/pose-match',
    install: {
      kind: 'source',
      setup: [
        {
          label: "Installing the Python environment, CUDA PyTorch and the app's libraries",
          run: ['install.bat']
        }
      ]
    },
    launch: { target: 'start-windows.bat', icon: 'assets\\icon.ico' },
    requirements: [
      { id: 'python', minVersion: '3.12', keepsVenv: '.venv', viaPy: true, note: 'Python 3.12' },
      { id: 'nvidia', optional: true, note: 'The NLF engine needs an NVIDIA card; the RTMW3D-x engine runs on the CPU' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulZ Pose and Body Match',
    needsTorch: true,
    notes: [
      'Setup downloads CUDA PyTorch and the app’s libraries, about 3 GB.',
      'Before the first analysis, run “Setup models.bat” in the app folder once. It shows the license notes of the model files, asks, and then downloads about 1.01 GB.',
      'The NLF model file is released for noncommercial research use only, and the terms of the person detector are not confirmed. You are responsible for following them.',
      'Settings and the image index are kept in %LOCALAPPDATA%\\RulZ Pose and Body Match, separate from the program.',
      'Your reference images are only read, never changed.'
    ],
    worksWith: [
      { id: 'comfyui-launcher', why: 'Starts the ComfyUI server that you drag the matching images into.' },
      { id: 'image-organizer', why: 'Finds the photos of one person; this app then ranks them by pose.' }
    ],
    highlights: ['Ranks by pose and facing', 'NLF on GPU or RTMW3D-x on CPU', 'Compare view', 'References never changed'],
    keywords: ['pose', 'body', 'match', 'skeleton', 'reference', 'rank', 'similar', 'nlf', 'rtmw3d', 'comfyui']
  },
  {
    id: 'hf-manager',
    name: 'RulZ Huggingface Manager',
    tagline: 'Manage your Hugging Face repos and storage buckets from one page',
    description:
      'Every repo and storage bucket in your Hugging Face account in one table, with sizes and visibility. Open one ' +
      'to browse its files, then upload, download, rename, move, copy or delete them with a click: changes to a repo ' +
      'go into one commit (or a pull request), bucket moves run on the Hub, and big uploads are read straight from ' +
      'disk. Send models and whole repos to your vast.ai instance, which downloads them itself, and run commands on ' +
      'it from the same page. Runs in your browser on this computer; your token stays here.',
    category: 'Models',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Huggingface-Manager',
    tagPrefix: 'hf-manager-v',
    branch: 'app/hf-manager',
    install: {
      kind: 'source',
      setup: [
        { label: 'Creating the Python environment', run: ['python', '-m', 'venv', '.venv'] },
        {
          label: 'Installing NiceGUI and huggingface_hub',
          run: ['.venv\\Scripts\\python.exe', '-m', 'pip', 'install', '-r', 'requirements.txt']
        }
      ]
    },
    launch: {
      target: 'start-windows.bat',
      icon: 'assets\\icon.ico',
      options: [
        {
          id: 'console',
          label: 'Show console window',
          hint:
            'Starts the app in a console window that shows its output, as before. Closing that window stops the app. ' +
            'Off: the app runs with an icon in the system tray (notification area) instead.',
          env: { RULZ_CONSOLE: '1' }
        }
      ]
    },
    requirements: [
      { id: 'python', minVersion: '3.11', note: 'Python 3.11 or newer' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulZ Huggingface Manager',
    webui: { port: 8765, settingsDir: 'RulZ-HF-Manager', trayName: 'RulZ Huggingface Manager' },
    notes: [
      'Setup installs the app’s Python packages (about 110 MB).',
      'Launch puts an icon in the system tray and opens the app in your browser. Right-click the icon to open the app again, open its log, or quit it.',
      'Add a Hugging Face access token (Write) under Settings. It is kept in %APPDATA%\\RulZ-HF-Manager, ' +
        'separate from the program.',
      'Sending to vast.ai needs ssh (built into Windows 10 and 11) and your ssh key in your vast.ai account.'
    ],
    worksWith: [
      { id: 'rulz-trainer', why: 'Creates the LoRAs and model cards this app uploads.' },
      { id: 'workflow-to-bucket', why: 'Builds Hugging Face buckets from ComfyUI workflows, which this app manages.' }
    ],
    highlights: ['Repos and buckets in one table', 'Move, copy, rename in one commit', 'Send to vast.ai', 'Bucket sync'],
    keywords: ['hf', 'hugging face', 'hub', 'upload', 'repos', 'buckets']
  },
  {
    id: 'quantization-optimizer',
    name: 'RulZ Model Quantization Optimizer',
    tagline: 'Measures which layers of a model can go to nvfp4 and builds the mix',
    description:
      'Finds, layer by layer, which parts of a ComfyUI image or video model can go to nvfp4 (smallest and fastest on ' +
      'RTX 50 cards) and which should stay at int8 or bf16, then builds one mixed .safetensors file that ComfyUI loads ' +
      'as it is, and checks it against the original with SSIM and LPIPS on your own workflow. A step-by-step ' +
      'guide builds the job; then choose the mix from the measurement and compare the result with the original, all ' +
      'in the app. It can also remove blocks from a model to make it smaller and faster. Start a measurement, ' +
      'a dry run with the cost estimate, a verify or a build on this PC or on a rented vast.ai GPU, and follow each ' +
      'job live: its step, progress, time, cost and log. A vast.ai job destroys its instance when it ends or is ' +
      'stopped, and the vast.ai page shows every instance on your account.',
    category: 'Models',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Model-Quantization-Optimizer',
    tagPrefix: 'quantization-optimizer-v',
    branch: 'app/quantization-optimizer',
    install: { kind: 'source', setup: [] },
    launch: { target: 'start-windows.bat', icon: 'assets\\icon.ico' },
    requirements: [
      { id: 'python', note: 'Jobs run with the Python of your ComfyUI folder (C:\\ai\\ComfyUI\\venv by default)' },
      { id: 'nvidia', optional: true, note: 'Local jobs need an NVIDIA card; nvfp4 speed is measured on RTX 50 cards only' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulZ Model Quantization Optimizer',
    gpuHeavy: true,
    longJob: true,
    notes: [
      'Needs a Windows ComfyUI install with its own venv (C:\\ai\\ComfyUI by default; another one can be set in Settings). The app installs nothing into it.',
      'Launch opens the app in its own window. It keeps running in the background while a job runs; Quit (the power button) stops it, and jobs keep running without it.',
      'It uses the vast.ai, Hugging Face and Civitai keys saved in Settings > Keys; a .env file in the install folder wins over them. The saved Hugging Face and Civitai tokens stay on this PC: a vast.ai run gets only tokens put in .env.',
      'Local jobs that use the graphics card wait in a queue, one at a time. A large model also needs a lot of RAM: close other memory-heavy programs first.',
      'Its job list, logs and settings are kept in %LOCALAPPDATA%\\RulZ Model Quantization Optimizer, separate from the program.'
    ],
    worksWith: [
      { id: 'model-merger', why: 'Also quantizes to int8, nvfp4 or a measured mix, with the same engine.' },
      { id: 'model-library', why: 'Lists the mixed models this app builds next to your other model files.' }
    ],
    highlights: ['Per-layer nvfp4 / w6a8 / int8 mix', 'Checked on your own workflow', 'Local or vast.ai jobs', 'Live step, cost and log'],
    keywords: ['quantize', 'quantization', 'nvfp4', 'w6a8', 'int8', 'fp4', 'mixed precision', 'vast', 'mqo']
  },
  {
    id: 'comfyui-launcher',
    name: 'RulZ ComfyUI Launcher',
    tagline: 'Starts and manages ComfyUI servers in WSL or on Windows',
    description:
      'Save a configuration for each way you run ComfyUI: in WSL or on Windows, the ComfyUI folder, the GPU, the port ' +
      'and the launch arguments. Start and stop several servers from one window, watch each one’s log and GPU ' +
      'memory, and open ComfyUI in your browser when it is ready. A configuration can open the RulZFlow page ' +
      'instead of ComfyUI’s own, if the server has the RulZFlow extension.',
    category: 'ComfyUI',
    repo: SUITE_REPO,
    path: 'apps/RulZ-ComfyUI-Launcher',
    tagPrefix: 'comfyui-launcher-v',
    branch: 'main',
    install: { kind: 'zip', asset: '^RulZ-ComfyUI-Launcher-v[\\d.]+-win64\\.zip$' },
    launch: { target: 'RulZ ComfyUI Launcher.exe' },
    requirements: [{ id: 'nvidia', optional: true, note: 'Only to pick a GPU for a server and to show its memory' }],
    folderName: 'RulZ ComfyUI Launcher',
    gpuHeavy: true,
    longJob: true,
    notes: [
      'Needs Windows 10 or 11 and a ComfyUI that is already installed, in a WSL 2 distro or on Windows itself. The launcher does not install either.',
      'Configurations and settings are kept in %APPDATA%\\RulZ ComfyUI Launcher, separate from the program.',
      'Closing the launcher asks first, then stops the servers it started. A server in WSL can keep running (Keep running when the launcher closes), and Preferences can keep the launcher in the tray instead.'
    ],
    worksWith: [
      { id: 'rulz-trainer', why: 'Finds your ComfyUI folder through this app to copy finished LoRAs there.' },
      { id: 'model-merger', why: 'Merges models using a ComfyUI server, including one you start here.' },
      { id: 'pose-match', why: 'Drag its matching images onto the ComfyUI page of a server started here.' },
      { id: 'rulz-studio', why: 'Reads the servers set up here and sends its pictures to them.' },
      { id: 'workflow-to-bucket', why: 'Packs the workflows you run here into a bucket for a cloud GPU pod.' }
    ],
    phoneApp: 'comfyui-android-remote',
    highlights: ['Several servers at once', 'Per-server GPU and arguments', 'Live log and GPU memory', 'RulZFlow page option'],
    keywords: ['comfy', 'wsl', 'servers']
  },
  {
    id: 'model-merger',
    name: 'RulZ Model Merger',
    tagline: 'Merges checkpoints and LoRAs with ComfyUI and compares mixes in grids',
    description:
      'A Windows app for merging image models through ComfyUI: checkpoint with checkpoint, LoRAs baked into a ' +
      'model, LoRA with LoRA, and quantizing to int8, w6a8, nvfp4 or a measured mix of them. Sweeps render a merge at ' +
      'several settings as a grid of sample images, a Results page compares them and History keeps everything. It ' +
      'starts its own ComfyUI on a GPU you pick (or the CPU), so your other ComfyUI servers and their ' +
      'queues are not touched, or sends jobs to a ComfyUI that is already running.',
    category: 'ComfyUI',
    repo: SUITE_REPO,
    path: 'apps/rulz-model-merger',
    tagPrefix: 'model-merger-v',
    branch: 'main',
    install: {
      kind: 'installer',
      asset: '^RulZ-Model-Merger-Setup-[\\d.]+\\.exe$',
      uninstallName: 'RulZ Model Merger',
      shortcutName: 'RulZ Model Merger'
    },
    launch: { target: 'RulZ Model Merger.exe' },
    requirements: [{ id: 'nvidia', optional: true, note: 'To run the own ComfyUI server on a GPU and show GPU memory' }],
    folderName: 'RulZ Model Merger',
    gpuHeavy: true,
    longJob: true,
    notes: [
      'Needs Windows 10 or 11 and a ComfyUI installed on Windows with its venv (by default C:\\ai\\ComfyUI). The app does not install it. No WSL is needed.',
      'The own server keeps its output, input and user folders in the app’s own data folder and reads the models of your ComfyUI folder.',
      'Closing the app stops the server it started. Servers you started yourself are never stopped, cleared or unloaded.',
      'Installs with its own setup program (silently), and can be removed from Windows Settings too.'
    ],
    worksWith: [
      { id: 'comfyui-launcher', why: 'Starts ComfyUI servers that this app can send its jobs to.' },
      { id: 'quantization-optimizer', why: 'Runs the same measurement as a tracked job, here or on a rented vast.ai GPU.' }
    ],
    highlights: ['Checkpoint and LoRA merges', 'int8, w6a8 and nvfp4 quantizing', 'Sample-grid sweeps', 'Its own ComfyUI server'],
    keywords: ['merge', 'quantize', 'quantization', 'int8', 'w6a8', 'nvfp4', 'checkpoints']
  },
  {
    id: 'rulz-studio',
    name: 'RulZ Render',
    tagline: 'Renders pictures and clips on your ComfyUI servers without workflows',
    description:
      'Pick a recipe, write a prompt, stack LoRAs and choose how many pictures and on which card, and RulZ Render queues ' +
      'the work over your ComfyUI servers, shows live previews and files every result in a gallery that remembers ' +
      'exactly how it was made. It also edits pictures (image to image, inpaint, upscale), makes video clips, tests ' +
      'LoRAs in labelled grids, and can expand, rewrite or vary a prompt with a model in RulZ LLM Suite. It reads the ' +
      'servers you set up in RulZ ComfyUI Launcher and never starts or stops one.',
    category: 'ComfyUI',
    repo: SUITE_REPO,
    path: 'apps/rulz-studio',
    tagPrefix: 'rulz-studio-v',
    branch: 'main',
    install: {
      kind: 'installer',
      // Version 0.15.0 renamed the app: its setup file, installed-apps entry and shortcuts say RulZ Render now, while the
      // program file (launch.target below) and the data folder kept the old name so that updates keep working. The
      // older setup files stay installable from "Other versions".
      asset: '^RulZ-(?:Render|Studio)-Setup-[\\d.]+\\.exe$',
      uninstallName: 'RulZ Render',
      shortcutName: 'RulZ Render',
      formerNames: ['RulZ Studio']
    },
    launch: { target: 'RulZ Studio.exe' },
    requirements: [
      { id: 'nvidia', optional: true, note: 'The ComfyUI servers it sends work to need a graphics card; the video recipes need an RTX 50 card' }
    ],
    // Only new installs use this folder; an install made before 0.15.0 stays where it is.
    folderName: 'RulZ Render',
    receives: { file: 'resources\\rulz-receive.json', kinds: ['lora'] },
    notes: [
      'Needs one or more running ComfyUI servers (version 0.48.0 or newer) with the models of the recipe you pick. RulZ Render never starts or stops a server; use RulZ ComfyUI Launcher for that.',
      'Settings, the job list and the tests are kept in %APPDATA%\\RulZ Studio (the app was called RulZ Studio up to version 0.14.0). Pictures are kept in the library folder you choose (new libraries are called RulZ Render in your Pictures folder by default; an existing one keeps its name), each with a settings file.',
      'The prompt helper talks to RulZ LLM Suite on this PC (http://127.0.0.1:1234 by default). Start its server and share a model in its Developer tab.',
      'Installs with its own setup program (silently), and can be removed from Windows Settings too.',
      'The phone app (RulZ Render for Android) needs Tailscale on this computer and the phone (same account), and phone access turned on under Settings ▸ Phone access.'
    ],
    phoneApp: 'studio-android',
    worksWith: [
      { id: 'comfyui-launcher', why: 'Starts the ComfyUI servers that RulZ Render sends its pictures to.' },
      { id: 'llm-suite', why: 'Its local server writes the prompts for Expand, Rewrite and Variations.' },
      { id: 'rulz-video-upscaler', why: 'Makes the clips larger and sharper, one by one or every new clip by itself.' }
    ],
    highlights: ['Recipes instead of workflows', 'Batches over several servers', 'Edits, video and LoRA test grids', 'Prompt helper'],
    keywords: ['studio', 'render', 'comfy', 'recipes', 'images', 'video', 'lora test', 'gallery', 'prompt', 'ideogram', 'qwen', 'krea']
  },
  {
    id: 'workflow-to-bucket',
    name: 'RulZ Workflow to Bucket Helper',
    tagline: 'Packs a ComfyUI workflow and its models into a Hugging Face bucket',
    description:
      'Upload a ComfyUI workflow and name a bucket: it finds every model the workflow loads and every custom node ' +
      'pack it needs, looks up a Hugging Face source for each model, shows the whole plan before anything is ' +
      'written, then builds a public Hugging Face Storage Bucket laid out like a ComfyUI folder. Download that bucket ' +
      'into /workspace on a rented GPU pod and run its install script, and the workflow is ready to run there. ' +
      'Models are copied server-side on Hugging Face where they can be, or uploaded from your PC.',
    category: 'ComfyUI',
    repo: SUITE_REPO,
    path: 'apps/RulZ-Workflow-to-Bucket-Helper',
    tagPrefix: 'workflow-to-bucket-v',
    branch: 'app/workflow-to-bucket',
    install: {
      kind: 'source',
      setup: [{ label: 'Installing the Python environment', run: ['setup.bat'] }]
    },
    launch: { target: 'start-windows.bat', icon: 'assets\\icon.ico' },
    requirements: [
      { id: 'python', note: 'Python 3.10 or newer' },
      { id: 'git', optional: true, note: 'Lets the launcher update it with git pull' }
    ],
    folderName: 'RulZ Workflow to Bucket Helper',
    notes: [
      'Runs on Windows. Setup creates a Python environment in the app folder (.venv) and installs FastAPI and huggingface_hub (about 60 MB).',
      'Launch opens a console window that runs the app and opens http://localhost:7865 in your browser. Close the window to stop it.',
      'It uses the Hugging Face login of hf auth login on Windows, or a token you paste into the page, which stays in your browser.',
      'Your ComfyUI folder (C:\\ai\\ComfyUI by default) is only read, never changed. Find on the page also lists the ComfyUI folders of the RulZ ComfyUI Launcher, inside WSL. Buckets it builds are public.'
    ],
    worksWith: [
      { id: 'comfyui-launcher', why: 'Starts the ComfyUI servers whose workflows you pack into a bucket here.' },
      { id: 'hf-manager', why: 'Manages the Hugging Face buckets this app builds.' }
    ],
    highlights: ['Models and custom nodes found', 'Hugging Face sources per model', 'Dry-run plan first', 'Pod install script'],
    keywords: ['bucket', 'hugging face', 'huggingface', 'workflow', 'runpod', 'pod', 'cloud', 'custom nodes', 'comfy']
  },
  {
    id: 'file-manager',
    name: 'RulZ File Manager',
    tagline: 'Browse, search, copy, move and tidy the files on your PC',
    description:
      'A file manager for Windows 11 with the layout of File Explorer in the RulZ look: a sidebar with your folders ' +
      'and drives, back, forward and up, an address bar you can type into, and Details and Icons views with sorting. ' +
      'It opens, copies, cuts, pastes, renames, makes new folders and deletes to the Recycle Bin, shows picture ' +
      'thumbnails and searches a folder with its subfolders. Copy and paste work with File Explorer through the Windows ' +
      'clipboard. It never replaces or deletes a file without asking, and a replaced file goes to the Recycle Bin. ' +
      'This first version is a base to grow from: it does not replace File Explorer as the default on your PC, and ' +
      'it has no drag and drop, tabs or permanent delete yet.',
    category: 'Files',
    repo: SUITE_REPO,
    path: 'apps/rulz-file-manager',
    tagPrefix: 'file-manager-v',
    branch: 'main',
    install: {
      kind: 'installer',
      asset: '^RulZ-File-Manager-Setup-[\\d.]+\\.exe$',
      uninstallName: 'RulZ File Manager',
      shortcutName: 'RulZ File Manager'
    },
    launch: { target: 'RulZ File Manager.exe' },
    requirements: [],
    folderName: 'RulZ File Manager',
    notes: [
      'Runs on Windows 11. It does not change or replace File Explorer: Windows still opens folders with it unless you change that yourself.',
      'Delete moves files to the Recycle Bin. Where Windows cannot recycle (a network drive, a USB stick, a file larger than the Recycle Bin), the file stays and you are told.',
      'Replacing a file sends the old one to the Recycle Bin first. Folders are never merged or replaced: both are kept.',
      'Not in this version: drag and drop, tabs, a preview pane, permanent delete, undo and zip files.',
      'Installs with its own setup program (silently), and can be removed from Windows Settings too.'
    ],
    highlights: ['Explorer layout, RulZ look', 'Details and Icons views', 'Picture thumbnails', 'Search in a folder'],
    keywords: ['files', 'file manager', 'explorer', 'folders', 'browse', 'copy', 'move', 'rename', 'search', 'thumbnails']
  }
]

/** The environment variables of an app's launch options that are on (ids the catalog no longer has are ignored). */
export function launchEnv(app: CatalogApp, enabled: string[] | undefined): Record<string, string> {
  const env: Record<string, string> = {}
  // settings.json can be edited by hand: a string there would match by substring.
  const on = Array.isArray(enabled) ? enabled : []
  for (const option of app.launch.options ?? []) if (on.includes(option.id)) Object.assign(env, option.env)
  return env
}

/** The app's folder on GitHub. */
export function githubUrl(app: CatalogApp): string | null {
  return app.repo ? `https://github.com/${app.repo}/tree/main/${app.path}` : null
}

export function findApp(id: string): CatalogApp | undefined {
  return CATALOG.find((a) => a.id === id)
}
