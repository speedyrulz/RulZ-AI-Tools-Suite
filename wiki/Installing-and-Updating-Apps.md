# Installing and Updating Apps

Everything you do with an app happens in the launcher: find it, install it, start it, keep it up to date and remove
it. Each section below starts with the short version; click **More details** for the rest.

## Browsing

The home page lists your installed apps first, then the others by category. Click an app for its own page with
screenshots and its full guide.

<details>
<summary>More details</summary>

The categories are **Training**, **Datasets**, **Models**, **Images**, **Video**, **LLM**, **ComfyUI** and **Files**.
Each card shows a screenshot, a one-line description, the version and the status: installed, update available, or running.
An app that a launcher update added to the catalog shows **New** until you open its page or install it.

- **Start here:** until you install your first app, a panel under the banner shows three ways into the suite: **Train a
  LoRA** (collect images, clean them up, caption them, then train), **Chat with a local model** (run a model on your own
  PC, then let it build apps for you) and **Work with ComfyUI** (start your ComfyUI servers, then merge and compare
  models).

  Each one is a row of apps in the order you would use them; click an app to open its page. The panel shows on the
  **All** filter while the search box is empty, and it is gone once an app is installed.
- **Filter** with the buttons above the list: **All**, one category, **Installed**, or **Updates** (shown while an
  installed app has a newer release). Each button shows how many apps it lists. The row stays on one line: in a
  narrow window the categories that do not fit are in the **More** button's menu, and while one of them is picked
  that button is red and shows its name.
- **Cards, tiles or list:** the three buttons at the right end of that row switch between cards, small tiles and a
  compact list with one row per app. The launcher remembers the choice.
- **Tiles** show only the app's icon and name, so many more apps fit on one screen: 16 installed apps fit without
  scrolling at the launcher's standard window size. A status appears under the name only when there is something to say:
  **Working**, **Running**, **Update**, **Files missing**, **Setup incomplete**, **Closed early**, **Not installed**,
  **New**, or the progress of an install or update.

  One click on a tile starts an installed app; for an app that is not installed or not ready to start, it opens the
  app's page. Point at a tile (or move to it with Tab) for its **...** button. Its menu has **Open page** and, depending
  on the app's state, **Open in browser** and **Stop…** (while it runs), **Update**, **Finish setup**, **Locate…**,
  **Open install folder**, **Uninstall…** (or **Remove from launcher…**), **Install** or **Cancel**.
- **Search** by just typing: on the home page the first letter or digit you type lands in the search box in the top
  bar (Ctrl+K, Ctrl+F or `/` put the cursor in it too). Every word you type has to appear in the app's name,
  description, category, highlights or search words (short names and other words for what the app does, such as
  `hf` or `lora`); apps whose name matches come first. Esc clears it.
- **Launch from the keyboard:** while you search, the top result has a red outline and shows **Enter Launch** or
  **Enter Open**. Up / Down move the outline. Enter launches that app, or opens its page when it is not installed or
  not ready to start. A second Enter (or a second click on **Launch**) within 3 seconds of a start does nothing, so
  the app is not started twice.
- **Your own order:** drag an installed app to a new place in the **Installed** section (or on the **Installed**
  filter), in any of the three views, or select it and press Alt+Left / Alt+Right. The order is remembered.
  **Reset order**, next to the Installed heading, goes back to the standard order.
- **Sort the installed apps** with the menu next to the Installed heading: **My order** (your own order, and the
  one the launcher starts with), **Recently used** (the app you started last comes first) or **Name**. Dragging and
  **Reset order** are offered in **My order** only, and the other two never change your own order. **Previous** /
  **Next** on an app's page follow the order that is shown.
- **Recently used** counts the starts made through the launcher. A start from a desktop or Start menu shortcut is
  not counted. So that nothing moves under the pointer, the order does not change at the moment you start an app. It
  is brought up to date when you come back to the home page from an app's page, change the filter, the sort or the
  search, close Settings, or switch to another window. **Clear launch history** in
  [Settings](Settings-and-Launcher-Updates#settings) empties it; your own order stays.
- **Phone apps:** four buttons at the right of the banner show the QR codes that download them:
  [Coding Agent for Android](Coding-Agent-Android-App), [Writer for Android](Writer-Android-App),
  [Render for Android](Render-Android-App) and [ComfyUI Remote for Android](ComfyUI-Android-Remote).

![The home page before anything is installed, with the Start here panel](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/home-start-here.png)

![The home page as tiles](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/home-tiles.png)

![The home page as a list](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/home-list.png)

</details>

## An app's page

Click a card or row for the app's page: its highlights, a screenshot gallery, the full README, version details,
requirements and shortcuts.

<details>
<summary>More details</summary>

- **Screenshots:** click one for full size; the arrow keys browse.
- **A bar at the top** stays in view while you scroll. It has **All apps** (also Esc, Alt+Left or the mouse's Back
  button), arrows to the previous and next app, and, once the page's header has scrolled away, the app's name with
  its **Launch**, **Update** or **Install** button. Click the name to jump back to the top.
- **On this page**, in the right column, lists the README's sections and marks the one you are reading. Click a
  section to jump to it, or **Top** to go back up.
- **Works with**, in the right column, lists the other apps this one is used together with. Each row has one line on
  what that app does here and shows its state: **Installed**, **Not installed**, **Files missing** or **Setup
  incomplete**. Click a row to open that app's page.

  An app this one cannot work without comes first and is marked **Needed**: RulZ Coding Agent needs RulZ LLM Suite,
  which runs the model server it talks to. The mark is amber until that app is installed and ready to start. An app that
  is not used together with another one (RulZ Image Grid, for example) has no such box.
- **Phone app:** the pages of RulZ LLM Suite, RulZ Coding Agent, RulZ Render and RulZ ComfyUI Launcher have a box with
  the QR code of their Android app.
- Coming back to the home page puts you where you left it: same filter, same place in the list.

![An app's page](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/app-page.png)

![The Works with box on RulZ Coding Agent's page, with RulZ LLM Suite marked as needed](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/app-works-with.png)

</details>

## Installing

Press **Install**, pick a folder (or keep the default) and the shortcuts you want. The launcher downloads the app,
installs anything it needs first, and shows the progress on the page.

<details>
<summary>More details</summary>

**Install** asks:

- **Where to put the app.** The default is `%LOCALAPPDATA%\Programs\RulZ AI Tools\<app>` (change the parent folder in
  [Settings](Settings-and-Launcher-Updates)). A folder you pick has to be empty, or not exist yet; a file or a whole
  drive (such as `D:\`) isn't accepted. A path pasted from Explorer's *Copy as path*, with quotes or a trailing `\`, is
  fine.

  It also can't overlap another app's folder (the same folder, one inside it, or one around it): one app's update or
  uninstall would take the other with it. A path with a `%name%` pair in it, or a folder ending in `.rulz-new` or
  `.rulz-old` (the launcher's own working folders), isn't accepted either.
- **Free space.** A box under the folder says when a drive **may** or **will probably** run out of space. It looks at the
  drive you picked and at the one with Windows' temp folder, where downloads go first. For apps installed from source it
  warns under 20 GB, and more strongly under 5 GB. For the others it goes by the size of the download. You can install
  all the same. A network folder or a drive that does not answer reads *Free space not known*.
- **Shortcuts.** Desktop and Start Menu (the Start Menu ones go in a *RulZ AI Tools Suite* folder).
- **Optional parts**, for apps that have them.
- **Requirements**, with what is found and what is missing (see [Prerequisites](Prerequisites)), and **Launch when
  finished**, which is on by default and starts the app once the install is done.

![The install dialog](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/install-dialog.png)

When the app needs another app that is not installed yet, the dialog starts with an amber line that says so, for
example *RulZ Coding Agent needs RulZ LLM Suite, which is not installed yet. Installing RulZ Coding Agent does not
install it.* The button under it, **Open the page of RulZ LLM Suite**, closes the dialog and opens that page. You
can also install first and get the other app afterwards: the launcher never installs a second app by itself.

Progress, download speed and the setup log show on the card and the app's page; the **×** next to the progress bar
cancels. Missing [prerequisites](Prerequisites) are installed first.

If a download receives nothing for 60 seconds, it stops with *nothing arrived for 60 seconds*. Check the connection
and install again: the download carries on from where it stopped. Leftover downloads in the launcher's temp folder
are cleared at startup and every 6 hours while the launcher runs (unfinished ones after 7 days, so they can still be
resumed).

The Desktop and Start Menu shortcut switches on an app's page are locked while that app is installing or updating.

Apps install in one of three ways:

| Kind | What happens |
| --- | --- |
| Portable zip | The latest release's zip is downloaded and unpacked |
| Setup program | The latest release's installer runs silently |
| From source | The app's source is downloaded (with `git clone` when Git is installed), then its own setup (for example a Python venv) runs |

Some apps download more during setup: [RulZ Image Crawler](Image-Crawler-Installation), for example, fetches its
9.7 GB AI model. If such a download is interrupted, **Repair** (in the ⋯ menu) picks it up where it stopped.

If an app installed from source stops during its setup, its card shows **Finish setup**. That runs the setup again
and then adds what the install still owed: the shortcuts and optional parts (such as llama.cpp) you picked.

Others set up their optional extras from inside the app instead: [RulZ Image Preparer](Image-Preparer-Getting-Started#setting-up-best-quality-ai-mode)
installs its AI parts only the first time you pick its AI mode (about 3 GB) or open
[Auto crop](Image-Preparer-Auto-Crop#setting-it-up) (1.7 GB more).

</details>

## Launching

**Launch** starts the installed app. Some apps have switches on their page that change how **Launch** starts them.

<details>
<summary>More details</summary>

If *Close the launcher when an app is opened* is on in Settings, the launcher closes afterwards (it stays open while
something is installing, settings are restored or leftovers are cleaned up).

**Launch options** are switches under the app's name on its page. RulZ AI Trainer has *Tailscale remote access*,
which also serves its WebUI to your own Tailscale devices (see
[Cloud and remote](RulzTrainer-Cloud-and-remote#from-your-phone-or-another-computer-tailscale)), the same as its
`run_webui_tailscale.bat`. A switch is remembered and applies the next time you press **Launch**; desktop and Start
Menu shortcuts start the app without it. Switching it off doesn't clear a `RULZ_TAILSCALE=1` you set in Windows
yourself.

**Show console window** is on the pages of RulZ AI Trainer, RulZ Music Trainer, RulZ LLM Trainer, RulZ AI Trainer
Optimizer, RulZ Model Library, RulZ Huggingface Manager and RulZ Image Crawler. These run with a tray icon and no console
window unless you turn it on. Closing the console window stops the app.

</details>

### When an app closes right after starting

If an app you started from the launcher ends with an error within 60 seconds, its card says **Closed early** and its page
says after how many seconds, and with which exit code.

- **Check** looks at that app's files, its setup and the free space, as the Maintenance page does.
- **Repair** runs the setup of an app installed from source again. Portable and setup apps have **Reinstall latest**
  instead, which installs the newest release; an app you hold at a version does not have it.
- **Dismiss** takes the notice away. A new start, an update or **Stop** does too.
- When the launcher's window is hidden or covered, a Windows notification says it. A click opens the app's page.

<details>
<summary>More details</summary>

- It works for starts from the launcher, its tray menu and the quick-launch box, while the launcher runs. With **Close the
  launcher when an app is opened** on and the tray off, the launcher is gone before it can see it.
- The browser apps that run with a tray icon show their own message when they can't start.
- An app that ends on its own within a minute with an error code, or that you end in Task Manager, is named too.

</details>

### Running apps and Stop

A green **Running** mark shows which apps are open. **Stop** closes one after asking.
While one of the browser apps below works on something, the mark says what, for example **Working: A training run**, and
Windows does not go to sleep by itself (see [Settings](Settings-and-Launcher-Updates)).

<details>
<summary>More details</summary>

- **Browser apps with a tray icon** (RulZ AI Trainer, Music Trainer, LLM Trainer, Trainer Optimizer, Model Library,
  Huggingface Manager and Image Crawler) are asked to quit through that icon. If a job runs, the app asks you first. The
  launcher waits up to a minute, then offers **Check again**.
- **Open in browser** opens such an app's page again while it runs.
- **RulZ Workflow to Bucket Helper** also opens in your browser but has no tray icon: close its console window.
- **Other apps** are asked to close, as with their window's close button. **Force stop** is offered after 10 seconds for an
  app with its own .exe that the launcher installed.
- Apps started through Python or a batch file have no **Force stop**: close them yourself if they stay open.

</details>

### From the taskbar

Pin the launcher to the taskbar, then right-click its icon. **Recently used** lists up to 5 apps you started last
and **My apps** the next 7 in your own order (the order you drag the installed apps into on the home page). Picking
one starts that app the same way **Launch** does.

<details>
<summary>More details</summary>

- If the launcher is closed, it starts the app without showing a window and closes again. If it is open, it starts
  the app and stays as it is.
- If the app can't start (it was uninstalled, its setup didn't finish, its files are missing or it is being
  updated), the launcher opens on that app's page and says why.
- Starts from this list count as **Recently used**, like starts from the launcher; starts from desktop and Start
  Menu shortcuts don't.
- To take an app off the list, right-click it there and choose *Remove from this list*. It stays off until you clear
  the launch history in Settings.
- The list is only on the launcher's own icon, so keep the launcher pinned: with *Close the launcher when an app is
  opened* on, there is no open window to right-click.

</details>

## Updating

When an app has a newer version, its card shows **Update**. **Update all** in the top bar updates every app that has
one, except those you [hold](#other-versions-and-hold).

To see what an update brings before you take it, pick the **Updates** chip on the home page. Each app with an update
gets a row: the version you have and the new one, when it came out and how big the download is, and one line from the
notes of each release in between (newest first, up to five, then *and N more releases*).

**Full notes** opens the newest release on GitHub. Apps installed from source have **New commits** instead, which opens
GitHub's list of the changes since your copy. Their row has no lines from the notes when the only news is changes made
after the newest release, or when the launcher can't tell which release your copy came from.

<details>
<summary>More details</summary>

The launcher checks GitHub for newer versions when it starts (if that setting is on) and when you click
**Check for updates** (the circular arrow in the top bar). Answers are cached for 30 minutes so opening the launcher
often doesn't use up GitHub's request limit; the button asks GitHub again, unless the last check that went through
finished less than a minute ago, when its answers are reused.

An app shows **Update** when it has a newer release (or newer commits, for apps installed from source). Apps
installed from source update with `git pull` when Git is installed; without Git, the launcher downloads the latest
source as a zip instead. If that stops while the files are being replaced, the launcher says that only some were
replaced: update again before you use the app. A portable or setup-program app's update replaces or empties its folder, so it stops while
another app is installed inside that folder: uninstall or move that one first.

</details>

### When the app is open

**Update** on an app that is running asks first, then closes it, updates it and opens it again.

<details>
<summary>More details</summary>

- **It is only asked to close, never forced.** A browser app (RulZ AI Trainer, Music Trainer and others) is asked to quit
  through its tray icon. An app with its own window is asked as if you closed that window, and you tick **I saved my work**
  first. Anything such an app is doing, an export for example, is stopped.
- **The launcher leaves the app open and says why** when a job runs in it or it can't say, when it is open twice, when
  another program runs from its folder, or when the update can't work: files you changed, no answer from GitHub, or a
  missing requirement. Close the app yourself then, and click **Update**.
- The app stays closed while the update is downloaded and installed. Closing RulZ AI Trainer or Music Trainer also pauses
  their Fleet: rented machines keep billing.
- **If the update fails or you cancel it**, the app is opened again, unless its files were already being changed. A message
  says how it ended, and stays until you close it if something went wrong.
- If the launcher itself ends in between, it says so at its next start.
- **Update all** can do this too, for apps with a tray icon: see [Update all](#update-all).

</details>

### Update all

When at least one installed app has an update, the top bar shows **Update all (N)**. One click updates them all, one
after the other. If an app with an update is open, it asks you first.

<details>
<summary>More details</summary>

- **One at a time.** Several setup programs running at once tend to get in each other's way, so each update
  finishes before the next starts. The button shows *Updating…* until the last one is done.
- **Short of space?** One message per drive says so before the first update; the updates still run. A single **Update**
  and **Other versions** say it too.
- **A failure doesn't stop the rest.** If an app's update fails, you see its error and the launcher moves on to the
  next app. Each app is tried once per click.
- **Cancelling stops the queue.** Cancelling the update in progress (the **×** on its card) also skips the apps still
  waiting.
- At the end, a message says how many apps were updated, for example *Updated 2 of 3 apps* if one failed.

**When an app with an update is open**, a window lists what will happen to each app before anything starts:

- **Updated now:** apps that are not running.
- **Closed, updated and opened again:** open apps with a tray icon. Untick the ones to leave alone. RulZ AI Trainer and
  Music Trainer start unticked, because closing them pauses their Fleet while rented machines keep billing.
- **Left alone**, each with the reason: an app with a job running, for example. An app with its own window is always left
  alone here, because the launcher can't tell whether something in it is unsaved. Use **Update** on that app instead.

Your answer is good for 60 minutes, so that a long update before an app doesn't use it up. (For **Stop** and a single
**Update** it is two minutes.) It doesn't close anything by itself: when an app's turn comes, the launcher looks again,
and leaves the app open if a job runs in it by then, or if it was started again or changed since you answered. No app is
ever forced to close.

One message at the end names every app that was not updated or not opened again, and why. It stays until you close it if
something went wrong. If RulZ AI Trainer or Music Trainer is left closed, you are also told at once.

Apps that still show **Finish setup** aren't included; finish their setup first. **Held** apps are left out too (see
below).

</details>

### Other versions and Hold

Go back to an older release of an app, or keep the version you have. Settings saved by a newer version may not load in an
older one.

<details>
<summary>More details</summary>

- **Other versions…**, on the **Version** card of an app the launcher installed, lists its 10 newest releases. **Install
  this version** puts one in place of yours.
- Installing any release but the newest **holds** the app. **Hold at this version** holds the one you have.
- A held app is left out of the **Updates** chip, the tray count and **Update all** until you press **Release hold**.
- Apps installed from source can go back to a release that has a source tag.

</details>

## The ⋯ menu

Each app's page has a **⋯** menu with the less common actions: open the install folder, repair, check for updates,
view on GitHub, the install log and uninstall.

<details>
<summary>More details</summary>

What it shows depends on whether the app is installed:

- **Open install folder** (installed apps)
- **Repair (run setup again)** for apps installed from source, or **Reinstall** for the others (apps the launcher
  installed itself)
- **Locate an existing install…** (apps that aren't installed): registers a copy you already have (for example a dev
  checkout) by picking its program file. If a located app's program file later goes missing (a drive that isn't
  connected, say), its button changes to **Locate…** so you can point it at the file again
- **Check for updates**: asks GitHub again for this app's latest version
- **View on GitHub**
- **Show last install log**
- **Uninstall…** for apps the launcher installed, or **Remove from launcher…** for installs it found or that you
  located

</details>

## Uninstalling

**Uninstall** moves the app's folder to the Recycle Bin and removes its shortcuts. Installs you located yourself are
only forgotten: their files are never touched.

<details>
<summary>More details</summary>

Apps with a setup program run their own uninstaller first. If the files can't be removed (for example because the
app is still open), the app and its shortcuts stay as they were. A folder Windows won't move to the Recycle Bin (one
on a network drive, say) can be deleted by hand; **Uninstall** then only removes the shortcuts and forgets the app.
Uninstall also stops while another app is installed inside the folder: uninstall or move that one first.

Installs the launcher found, or that you located, show **Remove from launcher…** instead: they are only forgotten,
and their files are never touched.

</details>
