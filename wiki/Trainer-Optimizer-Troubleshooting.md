# Troubleshooting

## The app

| Problem | What to do |
| --- | --- |
| The browser didn't open | Open <http://localhost:8775> yourself. If another program held port 8775, the tray app did not start and an error box named the port: free it, or start the app with `--console`, which uses the next free port and shows it in the console. |
| Nothing happens in the page | The app was quit from its tray icon (or, in a console window, the window was closed). Launch it again. To see why it stopped, right-click the tray icon and choose **Open log** (`logs\optimizer.log` in the app's folder). To get a console window back, turn on **Show console window** in the launcher or start the app with `start-windows.bat --console`. |
| Launching again just opens the running app | Launching twice opens the running copy in your browser instead of starting a second one. |
| The page only says "Invalid Host header" | The app answers only addresses for this PC: open `http://localhost:8775` (or `127.0.0.1`) instead of the PC's name or another host name. This guards against web pages that try to reach the app through a look-alike address. Listening on the network (`--host`, or `host` in the settings file) turns the check off, so only do that on a network you trust. |
| The settings are gone, and there is a `settings.json.broken-…` file | The settings file was damaged. The app kept the broken copy and started with defaults. Enter your settings again. |
| "settings.json is damaged and could not be kept aside" | The damaged file could not be renamed or copied (another program may have it open), so the app writes nothing over it. Close other programs that use it and save again. |
| "Python 3.11 or newer is needed" | Install a newer Python from <https://www.python.org/downloads/> and start again. The app's Python environment is made anew by itself. |
| "Cannot listen on …" | The address in `host` (settings file) or `--host` is no longer an address of this PC. Correct it, or start with `--host 127.0.0.1`. |
| "Dependency install failed" at the start | The first start and some updates download packages, so check the internet connection and start again. The app repairs a Python environment that lost `pip` by itself. If it still fails, delete the folder the message names (`.venv`) and start again. |
| The app is reachable from other PCs | It was started with `--host 0.0.0.0`. Restart it without that option: anyone who can reach it can read your run folders and start the AI helpers. |

## Recommend

Problems on the Recommend tab and what to do.

<details>
<summary>Show the problems and fixes</summary>

| Problem | What to do |
| --- | --- |
| "Knowledge base not found or invalid" | A file in the `knowledge` folder is missing or broken. The message names the file. Fix it or restore it, then **Settings ▸ Reload knowledge** and reload the page. See [Knowledge Base](Trainer-Optimizer-Knowledge-Base#add-or-edit-a-recipe). |
| "Enter at least one dataset folder" or "Not a folder" | Put one existing folder per line in **Dataset folders**. |
| The scan finds no images | The app reads `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp` and `.avif` images and `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi` and `.m4v` clips, in the folder and its sub-folders. Hidden folders are skipped. |
| "Press Recommend again: the model or dataset changed" | Changing the model or scanning other folders drops the old recommendation. Click **Recommend settings** again. |
| "Job name: letters, digits, _ . - only" | Remove spaces and other symbols from the job name. |
| **Detect** finds no GPU | It needs an NVIDIA card and `nvidia-smi`. Type the memory of the card you will train on. |
| "Base config architecture differs from selected model" | The base config is for another model, so its model settings were not copied. Choose a matching base config or none. |
| Many rows say **Guess** | There is little evidence for this model. See [How much evidence each model has](Trainer-Optimizer-Knowledge-Base#how-much-evidence-each-model-has). |

</details>

## Validate and queue

Problems checking or queueing a config, and what to do.

<details>
<summary>Show the problems and fixes</summary>

| Problem | What to do |
| --- | --- |
| "RulZ AI Trainer not found" | Set the trainer folder in **Settings** and click **Check**. It must contain `rulztrainer\config.py`. **Save YAML** still works without it. |
| Validate shows an error | The trainer's own check refused the config. The message is the trainer's. Change the setting it names, or the model paths in a base config. |
| **Queue locally** says queued, but nothing starts | The queue only advances while the RulZ AI Trainer WebUI is running. Click **Open RulZ AI Trainer**, or start it yourself. |
| "Could not add the run to the queue" | The message gives the reason, such as a full disk or a queue file another program holds. Your config is saved; fix the reason and queue it again. |
| There is a `_queue.json.broken-…` file in the trainer's `output` folder | The trainer's queue file was damaged. The next change to the queue kept the damaged file under that name and started a new queue. Queue the runs that were waiting again. |
| **Open RulZ AI Trainer** says the file is not found | The trainer folder has no `run_webui.bat` (or `run_webui.sh`). Start the WebUI the way you normally do. |
| "vast.ai queue refused" | The trainer's fleet turned the job down. Read the message under the buttons. |
| "vast.ai queue timed out" or "unreachable" | No fleet instance could be reached in time. Check the instances in the trainer's Fleet tab. |
| "has no vast.ai fleet tool" | The trainer is older than its fleet feature. Update it. |
| **Queue on vast.ai** says queued, but the run doesn't start | Something has to watch the queue: the trainer WebUI's **Fleet** tab, or `python scripts/vast/rulz_fleet.py daemon`. |
| It asks to upload files | The config names files or folders outside your dataset folders, such as a model file or reference photos. The instance needs them, so the app lists them and copies them only after you agree. |
| "Scan the dataset folders first" | The vast.ai queue copies your dataset folders to the instance, so they have to be filled in. |
| "dataset folders are not on this PC" (Runs tab) | The run's config points at folders that don't exist here, for example a run pulled from an instance. Nothing can be copied. |

</details>

## Runs

| Problem | What to do |
| --- | --- |
| "No runs found in these folders" | Check the trainer folder in Settings, or type the run's folder in the box on the **Runs** tab. A run folder needs a `config.yaml` and a `status.json` or `likeness.jsonl`. |
| "Could not read this run" | A file could not be read just now, for example on a drive that went to sleep. Click **Try again**. |
| "run folder(s) left out" (Linux) | The folder's name is not valid UTF-8 text, so a page cannot show it. Rename the folder. |
| A run shows no chart | The run has no likeness probes. Turn on `probe_every` and give face and body references in the trainer. |
| "Raw likeness scores" | The run has no normalised scores, so the thresholds were skipped. |
| No images under the best checkpoints | The run didn't keep probe images, or they are not in its `probes` folder. |
| "No problems detected from the numbers" | That only covers what can be measured. Look at the images and tick what you see. |
| "Nothing to propose for these symptoms" | The knowledge base has no fix for them yet. |

## Ask AI

| Problem | What to do |
| --- | --- |
| The provider says **(not installed)** | Install the tool so its command is on your `PATH`, sign in once, then restart this app. See [Ask AI](Trainer-Optimizer-Ask-AI#what-you-need). |
| "is not signed in" | Run the tool once in a terminal and sign in. |
| "reports a quota or rate limit" | Try again later or choose another provider. |
| "did not finish in time" | The ten-minute limit passed. Ask something shorter, or leave out a section. |
| "Model name … has characters a model id never uses" | Use only letters, digits and `. _ : / - [ ]` in the model field. |
| "Type a question first" | Type a question or click one of the starting questions. |

Still stuck? [Open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) with what you did and the
message you saw.
