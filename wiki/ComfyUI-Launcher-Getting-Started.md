# Getting Started

## Install with the launcher (recommended)

1. Open the **RulZ AI Tools Suite** launcher and click **RulZ ComfyUI Launcher** (under **ComfyUI**).
2. Click **Install**, then **Launch**.

> RulZ ComfyUI Launcher is in launcher version **1.20.0** and later. If you don't see it, update the launcher first
> (see [Settings and Launcher Updates](Settings-and-Launcher-Updates)).

**Updates** show up as an **Update** button on the app's card. Exit the ComfyUI Launcher before you update it: exiting
also stops the servers it started, except the ones in WSL set to [keep running](ComfyUI-Launcher-Keep-Running).

## Without the launcher

1. Download `RulZ-ComfyUI-Launcher-v<version>-win64.zip` from the
   [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) (look for a release named *RulZ ComfyUI Launcher*).
2. Unzip it anywhere and double-click **`RulZ ComfyUI Launcher.exe`**. Keep the folder together.

## If you used it before it was in the suite

Your configurations stay: both copies keep them in `%APPDATA%\RulZ ComfyUI Launcher`. Only one copy runs at a time.

## Your first server

1. Choose **Runs in**: **WSL** if ComfyUI is installed inside a WSL distro, **Windows** if it is installed on Windows
   itself (a folder with a `venv` or `.venv`, or the portable build).
   - WSL: set **WSL distro**, **ComfyUI folder** (the Linux path of the folder that holds `main.py`) and **Python**.
   - Windows: set **ComfyUI folder** (a Windows path such as `C:\ComfyUI`, or **Browse**; for the portable build, the
     `ComfyUI` folder inside `ComfyUI_windows_portable`). Leave **Python** empty and the launcher finds it; the
     **Found:** line shows what it found.
2. Choose the **GPUs** and the **Port**.
3. Optional: tick **Open the browser when the server is ready**, and **Open the RulZFlow page instead of ComfyUI's**.
4. Click **Start**. The **Log** tab shows what ComfyUI prints.

![The log of a configuration](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/comfyui-launcher/screenshots/02-log.png)

Next: [Configurations](ComfyUI-Launcher-Configurations) explains every setting.
