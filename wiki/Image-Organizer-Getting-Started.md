# Getting Started

## Requirements
- 64-bit Windows 10 or 11
- About 500 MB of free disk space for the app and a few hundred MB more for thumbnails of a large library
- Nothing else to install. Python is not needed.

## Install with the launcher (recommended)
1. Open the **RulZ AI Tools Suite** launcher and click **RulZ Image Organizer** (under **Images**).
2. Click **Install**, then **Launch**.

Updates show up as an **Update** button on the app's card. The app is installed in `%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Organizer` unless you changed the launcher's install folder.

## Install without the launcher
1. Open the [RulZ Image Organizer releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases?q=image-organizer) and download **RulZ-Image-Organizer-...-win64.zip** from the newest one. (The release marked *Latest* on GitHub is the launcher.)
2. Unzip it anywhere (Documents, a USB drive, ...). Keep the whole `RulZ Image Organizer` folder together.
3. Run **RulZ Image Organizer.exe**. You can pin it to the Start menu or taskbar.

> **Windows SmartScreen** may say "Windows protected your PC" because the app isn't code-signed. Click **More info**, then **Run anyway**.

The first time it starts, RulZ asks how it should look.

![Choose your look](images/image-organizer/choose-your-look.png)

Pick **Dark** or **Light** and click **Continue**. You can change it any time, see [[Appearance|Image-Organizer-Appearance]].

## Add your photos
1. Open **Library** in the sidebar.
2. Click **Add folder...** and choose the folder that holds your photos. Subfolders are included automatically.
3. RulZ starts scanning at once. Photos appear on the **Photos** page as they are found, and people appear on **People** as their faces are grouped.

![Library page](images/image-organizer/library-dark.jpg)

The first scan of a big library takes a while, roughly 5 to 10 photos per second depending on your PC. You can keep using the app meanwhile, or click **Pause**.

## Name your first person
1. Open **People**. Each circle is a group of faces that look like the same person.
2. Click a circle, then click the name (or **Rename**) and type a name.
3. Now you can search for that person on **Photos**.

Next: [[People and Corrections|Image-Organizer-People-and-Corrections]] and [[Search and Filters|Image-Organizer-Search-and-Filters]].

## Back up your names
Once you have named people, open **Library**, and in the **Backup** card click **Choose folder...**, then **Back up now**. Your photos are not in the backup, so keep a copy of them too. See [[Backup and Restore|Image-Organizer-Backup-and-Restore]].

## Upgrading
With the launcher, click **Update** on the app's card. Without it, unzip the new version over the old folder (or next to it). Your library, names and corrections live separately in `%LOCALAPPDATA%\RulZ Image Organizer`, so they carry over. After an upgrade the next scan may add new information (for example poses) to photos it already knows; that runs once in the background and never changes your people groups.

## Keyboard shortcuts

| Keys | Action |
| --- | --- |
| `Ctrl+1` / `Ctrl+2` / `Ctrl+3` / `Ctrl+4` / `Ctrl+5` | Photos / People / Albums / Places / Library |
| `F5` | Scan now |
| `F11` | Full screen and back |
| `Ctrl+Shift+L` | Switch dark / light |
| `Ctrl` + mouse wheel | Zoom the photo grid |
| `Ctrl+A`, `Esc` | Select all, clear selection |
| `Esc` or `Alt+Left` | Go back from a person, an album, a place, Unsorted faces or Duplicates (`Esc` clears a selection first) |
| `Shift` + click | Select a range |
| In a grid: arrow keys, `Home` / `End`, `Page Up` / `Page Down` | Move between photos or people |
| In a grid: `Enter`, `Space`, `Shift` + arrows | Open, select or unselect, extend the selection |
| In a grid: `Menu` key or `Shift+F10` | Open the right-click menu |
| In the viewer: `←` / `→` (also `Page Up` / `Page Down`; `Space` goes forward) | Previous / next photo |
| In the viewer, on a photo: mouse wheel, `+` / `-`, `0` | Zoom in and out, fit the photo |
| In the viewer, on a photo: double click, drag when zoomed in | Zoom in there or fit, move around |
| In the viewer: `F`, `I` | Show or hide face boxes, show or hide the info panel |
| In the viewer: `H` | Mark or unmark the photo as a favourite |
| In the viewer, on a video: `Space`, `,` / `.`, `M` | Play or pause, 5 seconds back / forward, mute |
| In the viewer: `Esc` | Close the viewer (or cancel **Tag a face**) |
| In the slideshow: `Space`, `←` / `→` | Pause or play, previous or next |
| In the slideshow: `H`, `M` | Favourite, mute videos |
| In the slideshow: `Esc` or `F11` | Close it |
