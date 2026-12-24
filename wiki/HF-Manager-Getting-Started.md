# Getting Started

## Install with the launcher (recommended)

1. Open the **RulZ AI Tools Suite** launcher and click **RulZ Huggingface Manager** (under **Models**).
2. Click **Install**. The launcher installs Python first if it's missing, then makes a Python environment in the
   app's folder and installs the packages the app needs (about 110 MB).
3. Click **Launch**. The app starts with an icon in the system tray (notification area) and opens in your browser at
   <http://localhost:8765>. Right-click the icon and choose **Quit** to stop it. First-run setup still shows a console.

> RulZ Huggingface Manager is in launcher version **1.10.0** and later. If you don't see it, update the launcher
> first (see [Settings and Launcher Updates](Settings-and-Launcher-Updates)).

<details>
<summary>Updates, the install folder and starting it twice</summary>

**Updates** show up as an **Update** button on the app's card. With Git installed the launcher updates it with
`git pull`; without Git it downloads the new version.

The app is installed in `%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Huggingface Manager` unless you changed the
launcher's install folder. Your settings and token are kept elsewhere, so updating or reinstalling keeps them.

Launching it a second time while it's running just opens the running app in your browser again.

</details>

## Without the launcher

Get the app's folder from the [source code](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Huggingface-Manager)
and double-click **`start-windows.bat`**. The first run makes a Python environment (`.venv`) and installs what the
app needs; after that it starts straight away. You need Python 3.11 or newer from
<https://www.python.org/downloads/> (tick **Add python.exe to PATH** when you install it).

Options go after the file name, for example `start-windows.bat --port 9000`:

| Option | What it does |
| --- | --- |
| `--port 9000` | Use another port (the default comes from **Settings ▸ Server**, normally 8765) |
| `--no-browser` | Start without opening the browser |
| `--host 0.0.0.0` | Listen on your whole network. Not recommended: anyone who can reach it can use your token |
| `--version` | Print the version and exit |

<details>
<summary>Console window, a taken port, and a start that repairs itself</summary>

- **Console window:** to run the app in one as before, turn on **Show console window** on its page in the launcher, or
  start it with `start-windows.bat --console`. Closing that console window stops the app.
- **The port is taken by another program:** the app started from the tray icon does not start and says so in an error
  box that names the port. With `--console` it takes the next free port instead and the console says which.
- **`--host` with one network address of this PC** (since 1.15.6): the app runs in the console window, because the tray
  icon could not reach it there. An address that is not one of this PC's gives "Cannot listen on …".
- **A Python environment that no longer works** (its Python was removed or is too old, or its setup was cut short) is
  made again at the next start (since 1.15.6). Without internet the app starts with the packages it has, as long as they
  work.

</details>

### WSL / Ubuntu

In the app's folder run `./start-linux.sh`. It keeps its own Python environment (`.venv-linux`), so the same folder
works from Windows and from WSL, and under WSL it opens your Windows browser. If Ubuntu says the `venv` module is
missing: `sudo apt update && sudo apt install -y python3 python3-venv`.

## First start

The first time the app opens it asks you to **choose your look**: Dark (black and red, the default) or Light (white
and red). Click one to preview it, then **Continue**. You can switch any time with the **sun / moon button** at the
top right, or under **Settings ▸ Appearance & behaviour**.

![Choose your look](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/hf-manager/screenshots/05-choose-your-look.png)

## Add your Hugging Face token

Without a token you can only browse public repos. My Hub then shows a welcome box with an **Add my token** button,
and the top right shows **Add token**; both open Settings. To see your own private repos and change anything:

1. Create a token at <https://huggingface.co/settings/tokens>. Choose **Write** (or a fine-grained token with write
   permission on your repos). A **Read** token can browse and download, but uploads, moves, renames and deletes fail.
2. In the app click **Settings**, paste the token and click **Save & test**. It shows who you are signed in as,
   the token's name and its permission.

3. Check the **Download folder** under Settings (the default is `Downloads\HuggingFace`).

<details>
<summary>If you already signed in with hf auth login</summary>

- The app uses that login (or `HF_TOKEN`) automatically. **Import from "hf auth login" / HF_TOKEN** (only shown when such
  a token is found) saves it in the app.
- Logins made through the browser with recent `hf` versions are *temporary* and expire after a few weeks; Settings shows
  the date. For something that keeps working, save a regular access token.

</details>

## Find your way around

- **My Hub** (the start page) lists everything in your account: see [My Hub](HF-Manager-My-Hub).
- Click a repo or bucket to open its files: see [Working with Files](HF-Manager-Working-with-Files).
- The box at the top (**Open repo / bucket / URL…**) opens anything directly: type `user/name`, paste a
  huggingface.co link, or an `hf://` path, and press Enter.
- The **Activity** button (next to the sun / moon) shows running and finished uploads, downloads and moves.
- Once you're signed in, your picture at the far right opens a menu with your token's name, **Settings** and
  **Open my profile on huggingface.co**.
