# Getting Started

## What you need

Windows 10 or 11. Nothing else: the app uses .NET Framework 4.8, which is built into Windows 10 (version 1903 and later) and Windows 11, and it's built with the C# compiler that ships with Windows.

## Install with the launcher (recommended)

1. Open the **RulZ AI Tools Suite** launcher and click **RulZ Image Tournament** (under **Images**).
2. Click **Install**. It's one small program, so this takes a few seconds.
3. Click **Launch**.

**Updates** show up as an **Update** button on the app's card. The app is installed in `%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Tournament` unless you changed the launcher's install folder.

## Without the launcher

1. Download `RulZ-Image-Tournament-v<version>-win64.zip` from the [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) (look for a release named *RulZ Image Tournament*).
2. Unzip it anywhere and double-click **`RulZ Image Tournament.exe`**. It's a single file.

You can also drag images or folders onto the `.exe` to start a tournament with them.

## Run it from the source

1. Download or clone the [suite repository](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) (green **Code** button, then **Download ZIP**, and unzip it), and open its `apps\RulZ-Image-Tournament` folder.
2. Double-click **`launch.bat`**. The first time, it builds the app, which takes a few seconds. After that it starts right away.

You can also drop images or folders onto `launch.bat` to start a tournament with them.

### Install it from the source (optional)

Double-click **`install.bat`** in the same folder. It doesn't need admin rights. It:

- builds the app and copies it to `%LOCALAPPDATA%\Programs\RulZ Image Tournament`
- adds Start Menu and Desktop shortcuts
- adds a **Send to** shortcut, so you can right-click images or a folder and choose *Send to → RulZ Image Tournament*. If the app is already open, the images join its tournament instead of opening a second window.

Run `install.bat` again to update the installed copy later. To remove everything, run `uninstall.bat` from the same folder. It asks before deleting your settings, and it never touches your images or Losers folders.

## First launch

The first time the app starts, it asks you to **choose your look**, Dark or Light. Closing that window without choosing keeps Dark. In that window `←` picks Dark, `→` picks Light and `Esc` closes it. You can change it any time with the **Light mode** checkbox at the right end of the toolbar.

![The first-run Choose your look window](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulZ-Image-Tournament/docs/screenshots/05-choose-your-look.png)

## Your first tournament

1. **Add images.** Use **Add Images…** to pick files, **Add Folder…** to pick a folder, or drag files and folders into the window.
2. **Decide what happens to losers.** The **Loser** dropdown defaults to *Move to Losers folder*. See [Options and Settings](Image-Tournament-Options-and-Settings) for the other choices.
3. **Pick.** Two images appear. Click **Keep Left** or **Keep Right**, or press `←` / `→`. The other image is dealt with, and the next pair appears.
4. **Look closer when it's a tough call.** Zoom with the mouse wheel, drag to pan, or switch to split view with `V`. See [Comparing Images](Image-Tournament-Comparing-Images).
5. **Finish.** When one image is left, it's shown as the **Champion**. Use **Show in Explorer** to find it, or **New Tournament** to start over.

Made a wrong pick? Press `Ctrl+Z` to undo. If you picked with the default *Move to Losers folder*, the image is moved back for you.

If you close the app partway through, it offers to resume the next time you start it.
