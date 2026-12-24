# Troubleshooting

First step for almost everything: open **View ▸ Log**. It shows the exact `llama-server` command line, the server's own output and any per-image errors (`FAILED photo.jpg: …`).

- [Setup errors](#setup-errors)
- [Captioning problems](#captioning-problems)
- [Caption on vast.ai](#caption-on-vastai)
- [Files and captions](#files-and-captions)
- [App problems](#app-problems)

## Setup errors

### "llama-server.exe not found: set its path in Settings."
The app could not find llama.cpp. Put it in a `llama.cpp` folder next to `main.py`, or browse to it in **Settings ▸ Backend**. See [Installation](Training-Captioner-Installation#4-get-llamacpp-for-the-built-in-managed-backend).

### "Model (.gguf) not found" / "mmproj file not found"
The paths in Settings are wrong or the file moved. Re-browse to them.

### llama-server starts but immediately exits
The error dialog ends with the last lines of the server's output. Common causes:

| Message in the output | Fix |
| --- | --- |
| `failed to allocate` / `out of memory` / `cudaMalloc failed` | Not enough VRAM. Lower *Context per request*, *Concurrent requests*, *GPU layers*, or use a smaller quant. Close other GPU programs. Use **Split** if the model needs more than one card |
| `unknown model architecture` | Your llama.cpp is older than the model. Update llama.cpp |
| `mmproj` / `projector` mismatch errors | The mmproj file belongs to a different model. Download both from the same page |
| `address already in use` / `bind` | Another program uses the port. Change **First port** in Settings (since 1.3.0 the app checks this before starting, see below) |
| Nothing at all, exit code `0xC0000135` | A DLL is missing. Unzip the **cudart** zip into the same `llama.cpp` folder |
| CUDA errors on a new RTX 50-series card | Use a **CUDA 13** build of llama.cpp |

### "Port … is already in use by another program"
Something already holds one of the ports the servers need (*First port*, and +1, +2 … in Parallel mode). It may be a `llama-server.exe` left over from an older version of the app, or another program such as a local web server. End it in Task Manager, or change **First port** in **Settings ▸ Backend**.

### "Timed out waiting for llama-server to load the model."
Loading took over 15 minutes. Very large models on a slow disk can; otherwise check the log for what it is stuck on. If the log says *ready* never appeared although llama-server printed that it is listening, and Windows has a proxy set (Settings ▸ Network ▸ Proxy, or an `HTTP_PROXY` variable), update to 1.5.0: older versions sent the check to the proxy.

### "Add at least one endpoint URL in Settings."
You chose the External backend with an empty URL list.

## Captioning problems

### "The reply is not from an OpenAI-compatible server"
The address answered with a web page or with nothing. Check **Endpoint URLs** in **Settings ▸ Backend**: the port may be wrong, or it is the address of a web page and not of the API. The message shows how the reply began.

### "The API key in Settings ▸ Backend has a character no key has"
The key was probably copied from a page that shows it shortened (`sk-1234…5678`). Copy the whole key and paste it again.

### Empty captions / "Ran out of tokens before answering"
A thinking model spent its whole token budget reasoning, or stopped in the middle of its thinking. The image is marked red and nothing is saved, so the `.txt` never ends up holding just your prefix or the model's half-finished notes (versions before 1.3.0 could save those; look for captions that are only your prefix, or that contain `<think>`). Tick **Disable thinking** (Settings ▸ Generation), or if you want thinking, raise **Max new tokens** and set a sensible **Thinking limit**. For an external server, turn thinking off in that program.

### "Model returned an empty caption"
Usually the same cause as above, or the model refused. Try another prompt or model. Nothing is saved for that image.

### "Caption cut off at 'Max new tokens'" (warning)
The caption reached **Max new tokens** before the model finished, so it ends mid-sentence. It is saved anyway and the job counts it as a warning, not a failure. Raise **Max new tokens** in **Settings ▸ Generation** and caption those images again.

### Captions describe nothing / ignore the image / say "I can't see an image"
The model is not receiving the image:
- The **mmproj** field is empty or wrong.
- The model has no vision support. Some model families come in text-only and vision variants.
- External server: the loaded model must be the vision one, with its projector.

### `HTTP 400` or `HTTP 500` in the log
Read the message after it. Typical: the prompt plus image does not fit the context (raise *Context per request* or lower *Resize longest image side*), or the model name is wrong (external servers).

### "Could not read image"
The file is corrupt or in an unsupported format. The image is marked red and skipped; the rest continue. Since 1.3.0, very large PNG, TIFF, WebP and BMP pictures (up to about 16,000 × 16,000 pixels) load too; before, anything over about 8,000 × 8,000 failed with this message and its thumbnail stayed blank.

### Very slow captions
- Thinking is on: disable it.
- Layers are on the CPU: check `-ngl` and that the log shows the GPU being used.
- The image is huge: lower *Resize longest image side*.
- Another program is using the GPU.
- With two GPUs and a model that fits on one, use **Parallel**, not **Split**.

### Some images failed
They are marked red. Fix the cause, then select them and press **Caption Selected**.

A `FAILED photo.jpg: Could not write …\photo.txt` line means the model answered but the caption file couldn't be saved: the folder is read-only, the disk is full, or a folder named `photo.txt` is in the way. Since 1.4.0 these count in the job's *N failed* total.

### `Read timed out` in the log
The server took more than 15 minutes to answer for one image. Since 1.4.0 that image fails straight away instead of being tried three more times, which could hold it for an hour. A reply that slow usually means thinking is on or the model doesn't fit in VRAM; see *Very slow captions* above.

### "… folder(s) couldn't be read"
While adding images, a folder (or subfolder) couldn't be opened: no permission, or a network or USB drive that went away. The log names each one. The other folders are still added; fix access and add that folder again.

### "… stopped responding; the other server(s) take over its images"
In Parallel mode one llama-server stopped answering, usually because it ran out of VRAM and closed. Its images go to the other servers, so the job still finishes. Check the log for that server's last output, and lower *Context per request* or *Concurrent requests* for the next run.

### "Captioning stopped: no server responding"
Every server stopped answering, so the app stopped the job instead of failing each remaining image one by one. The remaining images keep their old state. Check the log for the servers' last output, fix the cause (often VRAM), and caption again; *Skip images that already have a caption* carries on where it stopped.

### "Captioning is using the servers: stop it first"
**Server ▸ Start Servers** is greyed out (and does nothing) while a job runs on the app's own servers, because restarting them would end the job. **Server ▸ Stop Servers** during a job asks first, then stops the job and the servers; the interrupted images go back to uncaptioned, not failed.

## Caption on vast.ai

More in [Caption on vast.ai](Training-Captioner-vast.ai). The log (**View ▸ Log**) shows each step.

### "Add a vast.ai API key first."
**Search offers** needs a key. Paste one in the window and press **Save key**, set `VAST_API_KEY`, or run `vastai set api-key`.

### "ssh and scp could not be found"
The app needs both to reach the rented instance, and checks before it rents anything. Add Windows' **OpenSSH Client** (Settings ▸ System ▸ Optional features) and restart the app.

### "vast.ai's list of instances could not be read"
The app could not check whether an instance exists, so one may still be billing. Check your internet connection and the vast.ai key, then use **Server ▸ vast.ai runs…** again, or look at the vast.ai console.

### "No offer holds this model on GPU right now."
No rentable machine has enough VRAM for the model with these settings. Try fewer **Parallel requests**, a smaller **Context per request**, or the next smaller model.

### "ssh to the instance never worked"
Your SSH key is probably not added to your vast.ai account. Add it there, and make sure Windows' OpenSSH (`ssh` and `scp`) is installed.

### Only some captions came back, or the app was closed during a run
Use **Server ▸ vast.ai runs…** to download the rest, destroy the instance, or leave it for later. See [Recovery](Training-Captioner-vast.ai#recovery).

### "Only N of M layers fit on the GPU(s)"
The run stops instead of running slowly on the CPU. Pick a smaller model or fewer parallel requests and try again.

## Files and captions

### "Files share a caption file"
Two or more files (images or clips) have the same name with different extensions, such as `photo.png` and `photo.jpg`. They both use `photo.txt`, so captioning or editing one overwrites the other's caption, and a trainer can't tell which image it belongs to. Rename or remove one image of each pair; the full list is in **View ▸ Log**.

### "Could not write … .txt"
The folder is read-only or protected, the file is read-only (*The caption file is read-only*), or the file is open in another program. Check permissions and try again. Dataset folders on cloud-synced or network drives sometimes lock files. Since 1.5.0 the old caption is left as it was when saving fails.

### "Kept photo.txt: it changed on disk while photo.png was being captioned"
Another program (or the other image of a pair sharing one caption file) wrote the caption file after it was read. The file is kept and the card shows what is in it; the model's caption is in the log line if you want it.

### "Couldn't read … .txt, so it is left alone" / "… so it wasn't replaced"
The caption file is there but can't be read: another program has it locked, or you have no permission to read it. Its card is red. Close the other program (or fix the permission), then remove the image and add it again to load the caption.

### Files called `settings.bad-….json` or `prompts.bad-….json` appeared
Since 1.5.0, a settings or prompts file that can't be used (not valid JSON, a value of the wrong type, an entry that isn't a prompt) is copied or moved aside under that name, and the app uses the defaults (or the prompts that were fine). Open the `.bad` file to recover what you need, then delete it. They are in `%APPDATA%\RulzCaptioner` (or your `RULZ_CAPTIONER_DIR`). Before 1.5.0 a broken prompts file was replaced by the built-in prompts, and a wrongly typed setting stopped the app from starting.

### "Settings not saved" / "Prompts not saved"
`settings.json` or `prompts.json` couldn't be saved. Either:

- it couldn't be read when the app started (another program, such as a backup tool or a virus scanner, had it locked), so the app doesn't write over it: it may hold settings or prompts worth keeping, or
- another program has it open now, or the disk is full.

Your change lasts until you close the app. Close the other program or free some space, restart the app, then make the change again.

### My edit did not save
Edits are saved when you **click out of the box** (or press `Tab`). Closing the app saves an open box too, and asks first when that fails (since 2.8.4). `Esc` while editing throws the change away.

### Captions loaded with strange characters
Captions are written as UTF-8. Files that aren't UTF-8 are read as Windows-1252 (the usual Windows encoding for Western languages), so captions from older Windows tools load correctly, and Notepad's "Unicode" (UTF-16) files are read too (since 1.5.0). Other encodings (for example a Chinese or Japanese Windows code page) can still show odd characters; re-save those files as UTF-8.

### I captioned the wrong images
**Caption Selected** always overwrites. Since 1.6.0 **Edit ▸ Undo** (`Ctrl+Z`) takes back the whole captioning run as one step, as long as the app stays open (it keeps the last 30 steps and forgets them when the app closes or the list is cleared). Since 2.9.0 **Captions ▸ Restore points…** brings the old captions back later too, also after the app was closed (see [Restore points and run review](Training-Captioner-Using-the-Grid#restore-points-and-run-review-290)). Points are kept for 30 days and always the last 10, so keep a backup of your `.txt` files if you need them for longer.

## App problems

### `run.bat` closes immediately or says setup failed
Python 3.10+ must be installed and on `PATH`. Open a terminal and run `python --version`. Then run the manual steps in [Installation](Training-Captioner-Installation#2-run-it) to see the error.

If the window never appears after a first run that was interrupted, run `run.bat` again: since 2.8.4 it installs the packages that are missing. With an older version, delete the `.venv` folder first.

### Window is blank or the theme looks wrong
Toggle **View ▸ Light mode**. If that does not help, delete `%APPDATA%\RulzCaptioner\settings.json` to reset settings.

### The app was closed or crashed and the GPU is still full
Since 1.3.0 the servers close with the app, even after a crash. If the log says *couldn't tie llama-server to the app*, or you use an older version, `llama-server.exe` can keep running in the background. End it in Task Manager (Details tab), or run:

```
taskkill /F /IM llama-server.exe
```

## Still stuck?

Open an [issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) and include:

- your GPU(s) and the model/quant you use
- the first 30 lines of **View ▸ Log** (it contains the command line and any error)
- the steps that led to the problem
