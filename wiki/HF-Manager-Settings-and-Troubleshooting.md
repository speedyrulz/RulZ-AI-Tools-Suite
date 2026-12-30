# Settings and Troubleshooting

## Settings

Click **Settings** at the top for your Hugging Face token and the app's other settings.

> **Keep "Listen on" at "This computer only".** "Whole network" lets anyone on your network use the app, and with it your
> token.

<details>
<summary>The Hugging Face access token</summary>

| Button | What it does |
| --- | --- |
| **Save & test** | Saves the token you pasted and tests it. With the box empty it keeps the saved token and tests that |
| **Test current token** | Tests the token in use |
| **Import from "hf auth login" / HF_TOKEN** | Saves that token in the app. Shown when such a token is found |
| **Remove saved token** | Asks first, then deletes the saved token |

The card shows where the token in use comes from, who you're signed in as, the token's permission and your organizations.
Once saved, the token itself is never shown again: the box shows `Saved: hf_...abcd`. Paste a new one to replace it.

</details>

<details>
<summary>All other settings</summary>

| Setting | What it does |
| --- | --- |
| Download folder | Where **To my download folder** saves (default `Downloads\HuggingFace`), with buttons to pick it and to open it. Files go in `<folder>\<type>s\<owner>\<name>\…`. It must be a full path, such as `D:\models` (since 1.15.6) |
| Look | Dark or Light (same as the sun / moon button) |
| Show hidden files | Names starting with `.`; on by default |
| Show when repo files were last updated | On by default; the dates appear a moment after the list, a few seconds for a big folder |
| Windows notification when a transfer finishes or fails | On by default; needs the tray icon (since 1.16.0) |
| Keep this PC awake while files transfer | On by default; Windows only, and the screen may still turn off (since 1.16.0) |
| Rows per page | In the file list: 50, 100 (default), 250 or 0 for all |
| Port | 8765; 1024 to 65535. Click **Save**; applies the next time you start the app |
| Listen on | Who can reach the app. An address set in the settings file is shown too (since 1.15.6). Click **Save**; applies the next time you start the app |

- The app version and the settings file's location are below the Server settings.
- **Upload token for vast.ai** (optional, since 1.17.0): a second token that goes to the instance when you
  [save files from it](HF-Manager-Sending-to-vast.ai#save-files-from-the-instance), in place of your normal one. Make a
  *fine-grained* token on huggingface.co that can write only to the place you save to.
- The vast.ai API key, your ssh key file and the attached instance are not here but on the **vast.ai** page (see
  [Sending to vast.ai](HF-Manager-Sending-to-vast.ai)). They are saved in the same settings file.

</details>

## Where things are kept

| What | Where |
| --- | --- |
| Settings and token (Windows) | `%APPDATA%\RulZ-HF-Manager\settings.json` |
| Settings and token (WSL / Linux) | `~/.config/rulz-hf-manager/settings.json`, readable only by you |
| Unfinished transfers, for **Retry** (since 1.20.0) | `transfers.json` next to the settings file. It holds repo names, file names and folders, never a token |
| ssh known-hosts files for vast.ai instances | `ssh` folder next to the settings file, one file per instance |
| The program (launcher install) | `%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Huggingface Manager` |

To keep the settings somewhere else, set the environment variable `RULZ_HF_CONFIG_DIR` to a folder before starting the
app. Windows and WSL keep separate settings, so add the token once in each. Downloads into the download folder include a
small `.cache\huggingface` folder that lets the next download skip unchanged files.

## Troubleshooting

What the common error messages mean and what to do about them.

<details>
<summary>Show the problems and fixes</summary>

| Problem | What to do |
| --- | --- |
| "Your token was rejected (401)" | The token was deleted or mistyped. Make a new one and **Save & test**. |
| "Permission denied (403)" | The token is read-only, or has no access to that organization. Use a **Write** token. |
| Signed in, but it stopped working after a few weeks | You were using the temporary login from `hf auth login`. Save a regular access token in Settings. |
| "This repository is gated" | Accept the repo's terms on huggingface.co first. |
| "Repository not found, or your token cannot access it" | Check the `owner/name`. For a private repo, the token must belong to an account that can see it. |
| "… is too large to preview" | Previews stop at 5 MB. Download the file instead. |
| "Rate limited by the Hub (429)" | Wait a minute and try again. |
| A private repo isn't in My Hub | Check **Namespace** (your account or the organization), and that the token can see it. |
| A vast.ai problem | See [Sending to vast.ai ▸ Troubleshooting](HF-Manager-Sending-to-vast.ai#troubleshooting). |
| "This address is not allowed" | The app answers only to this computer's own names: open it as <http://localhost:8765> or <http://127.0.0.1:8765>. To use another name (a hosts-file alias, a reverse proxy, `tailscale serve`), start it with the environment variable `RULZ_HF_ALLOWED_HOSTS=name1,name2` (`*` turns the check off). With **Listen on: Whole network** there is no check. |
| The token and settings are gone, and there is a `settings.json.broken-…` (or `settings.json.unread-…`) file | The settings file was damaged (or couldn't be read when the app started, for example while a virus scanner held it), so the app started with defaults and kept the old file under that name. Copy what you need back, or paste the token again. |
| The browser didn't open | Open <http://localhost:8765> yourself. Starting the app again while it runs opens the running copy, on whichever of the next 30 ports it is (since 1.8.2). |
| "Port 8765 is in use by another program" | The tray app does not start on a taken port. Free it, or start the app with `--console`, which moves to the next free port and shows it in the console ("Port 8765 is busy, using … instead"). |
| "Cannot listen on …: it is not an address of this computer" | The address in **Settings ▸ Server** or after `--host` belongs to no network card of this PC, for example because the router gave the PC a new one. Start once with `--host 127.0.0.1` and choose **This computer only** in Settings. |
| "Could not reach the Hugging Face Hub" | You are offline, or a firewall or proxy blocks huggingface.co. Check your connection, then try again. |
| "Could not save the settings" | The settings file (see above) cannot be written: the disk is full, or the file is read-only or held by another program. Your change was not saved. |
| A listing, the history or the repo details stop with a "timed out" message | The Hub did not answer for 30 seconds (since 1.8.2; with the library's retries a listing can take up to about 3.5 minutes before it gives up). Check your connection and <https://status.huggingface.co>, then try again. Uploads and commits are never cut off this way. |
| "N of M files were not downloaded (first: …)" | Some files did not arrive or arrived with the wrong size. Download again; files that arrived complete are skipped. |
| "Nothing was downloaded: N of M files have names Windows cannot store" | A file name ends in a dot or a space, or contains `< > : " \| ? *`. Tick the other files and download those, or download the repo under WSL. |
| The log says it is installing the libraries again at start | Since 1.8.2 each start checks the installed versions against `requirements.txt` and installs the right ones when an installed version is outside the bounds (for example an old NiceGUI). This happens once. |
| "Not enough free space" | The download needs more room than the drive has. Free some space or pick another download folder in Settings, then try again. **Download anyway** starts it all the same. |
| No Windows notifications | They need the tray icon: not with `--console` or **Show console window**, and not under WSL or Linux. Successes under 30 seconds give none. Check that **Do not disturb** is off and that Windows Settings ▸ System ▸ Notifications allows them. |
| Nothing happens in the page | The app was quit from its tray icon (or, in a console window, the window was closed). Launch it again. |
| You want to see what the app did | Right-click the tray icon and choose **Open log** (the file is `logs\hf-manager.log` in the app's folder). For a live view, turn on **Show console window** in the launcher, or start the app with `start-windows.bat --console`. |
| A huge upload through the browser is slow or fails | Use **Upload ▸ Files or folders from this computer**: it reads from disk instead. |
| Under WSL, a Windows path isn't found | Paste it as is (`C:\Users\…`): it's converted to `/mnt/c/…` automatically. |

Still stuck? [Open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) with what you did and the
message you got.

</details>
