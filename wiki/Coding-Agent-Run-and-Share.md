# Run and Share

## Run my app

**Run my app** starts the project and shows its output in a panel. In a narrow window its button in the top bar shows only its icon.

<details>
<summary>More details</summary>

![Run my app panel](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-coding-agent/docs/screenshots/run-my-app.png)

**Run my app** starts the project and shows its output in a panel:
- Node projects run `npm start` or `npm run dev` (with `npm install` first if the packages aren't installed yet).
- Python projects run `main.py` (or `app.py`, `gui.py` or `run.py`), with the project's `.venv` if it has one.
- Websites open `index.html` (or `public/index.html` or `src/index.html`) in the [preview window](#preview-window) (since 0.39.0; in your web browser before).

Web servers get a **Preview** and an **Open in browser** button. **Stop my app** in the top bar (or **Stop app** in the panel) closes it.

If the app can't tell how to run the project, the panel says so and offers **Ask the AI to work it out**, which has the agent find the command and remembers it, or **I know the command**, where you type a PowerShell command and click **Save and run**. **Show details** in the panel shows the command in use, and **Reset how to run** forgets a saved one.

Since 0.19.0 the start command is checked like the agent's own commands.

- One the agent would refuse is never started or saved, whoever wrote it, and the panel asks for the right one.
- One the AI worked out is also turned down when it hides what it runs, and a page it names must be an `.html` file in the project.
- When a saved command carries a risk the agent would normally ask about (such as installing something for the whole PC), the notice that saves it names that risk.

</details>

## Preview window

*New in 0.39.0.* Your web pages open in a window of RulZ Coding Agent itself. **Open in browser** in the panel opens the same page in your web browser.

<details>
<summary>More details</summary>

- A plain page (an `.html` file) opens in the preview when you press **Run my app**. For an app with a server, press **Preview** once it has started; it doesn't open by itself.
- The panel lists what is wrong with the page: errors in its code, and files of your project that did not load. **Fix this** hands them to the agent, together with what the server printed.
- When a task changed files, a page of your project is loaded again so you see the new version. For an app with a server, press F5 in the preview.
- The page can't read files outside your project folder, or files that may hold keys or passwords. Links to other sites open in your web browser.
- A page that reads its own `.json`, `.csv` or `.txt` file is refused, and the panel says why: the same page also fails when you double-click it in Windows. Ask the agent to put the data in a script, or to add a small server.
- What the page saves (such as a to-do list) is kept per project, apart from your web browser.
- The preview closes with **Stop app**, **Undo**, **Run again**, **Fix this**, **Share my app**, **Check my app**, a batch run, and when you close or switch the project.
- If the preview can't be opened safely, the page opens in your web browser and the panel says so.
- It is a window on this computer. **Run my app** on the phone opens a page in the computer's web browser.

</details>

## Point and change

*New in 0.42.0.* Show the agent which part of your page you mean, instead of describing it. Press **Point** in the panel, click the part in the [preview window](#preview-window), type what to change ("make this bigger"), and send.

<details>
<summary>More details</summary>

- The part appears above the message box with its name and a small picture. Up to 4 parts can go with one message. Remove one with its x.
- **Esc** or **Cancel** calls it off. It stops by itself after two minutes, or when the page is loaded again.
- Your click only picks the part. The button or link under it does nothing, also when you double-click. On a touch screen a double tap may still press it.
- It works with **Build**, **Just ask** and **Plan first**, and when you answer the agent's question. While the agent works, a **Build** request with a part goes into the queue.
- The model gets the part's text, HTML and place in the page, and the picture if it can see pictures. **text only** on a part means it went without its picture.
- What is in the page's fields isn't sent. With a filled-in field or a changed drop-down in or right next to it, a part goes without a picture. So do embedded pages from other sites (a map, a video), and a part that moves at that moment. What the page itself shows as plain text, such as "Hello Ann", is sent.
- Addresses of links and pictures inside the part are sent as they are in the page, except for what a form put into the page's own address: only the field names are sent.
- It works on the computer only, not on the phone.

</details>

## A picture of your app on the phone

*New in 0.37.0.* The phone app can show you a picture of your web app, as a phone (390 x 844) or a computer (1280 x 800) would show it. Press **Run my app** first, then **See my app** on the phone's **App** tab. This needs the [Android app](Coding-Agent-Android-App) 0.26.0 or later.

<details>
<summary>More details</summary>

- The computer opens the page in a hidden window and sends a picture of the first screen. It is a fresh visit: you aren't signed in, and nothing you did in your own browser is there.
- The page is the first local address your app prints (the one **Open in browser** uses), or the web page **Run my app** opened, in the preview window too. An app with its own window has no page to show.
- It works while the agent is busy with a task. When the agent is checking a page itself, or starts to, the phone says so: try again in a moment. It doesn't work during a [Coding practice](Coding-Agent-Coding-Practice) run.
- A plain HTML page can only show files from inside the project, and none with a sensitive name such as `.env` or `secret.png` (the same names as in [Browse from the phone](Coding-Agent-Phone-Access#browse-from-the-phone)). Such a picture is missing on the phone, even though your own browser shows it. Background scripts (web workers) of a plain HTML page don't run there either. A running app's page shows whatever the app itself serves. A plain HTML page in a network folder can't be shown.
- The narrow picture is a narrow window, not a real phone: the page doesn't know about touch.

</details>

## Fix this

When the running app stops with an error, or prints one while it runs, **Fix this** appears in the panel. It stops the app and hands the error to the agent to find and fix. Since 0.39.0 it also appears for problems of the page in the [preview window](#preview-window). It's greyed out while a task is running.

## Check my app

*New in 0.28.0.* **Check my app** makes the agent run your app, try it out and tell you in plain words what works and what is broken. It changes no files: the agent isn't even given the tools that write or delete files, nor (since 0.37.3) your tool servers. Edit its request to say what it should look at, and it stays a check.

<details>
<summary>More details</summary>

- For websites it opens the pages and tries the main features: add something, click, fill in a form, reload to see what was saved.
- For desktop apps made with Electron it [tries them out in their window](#trying-out-desktop-apps) (since 0.41.0).
- For other apps with their own window (tkinter and the like) it starts them and reads their output for errors. It can't click buttons in those windows.
- Commands ask first, as usual.
- When it finds problems, the conversation shows **Fix these**. That starts a normal task that fixes them.
- If something did change while it ran (a command can do that), a warning names the files, and **Undo last task** puts them back. Changes in folders the restore point skips (such as `dist/`, caches and very large files) are not seen or undone. Without Git for Windows (a copy restore point), changes made by commands are not seen at all, and the check says so.
- Commands it started in the background are stopped when it ends.

</details>

## Trying out pages

*New in 0.28.0.* The agent's page check can now try a page out, not only look at it. It can click, type, pick an option, press a key, wait and reload, then read the page again. It does this in a hidden, sandboxed window, and the page can't send anything to the internet while it does.

<details>
<summary>More details</summary>

- One check can have up to 20 steps. The agent names buttons and fields by the labels the report lists.
- The report says what each step did, stops at the first step that fails (a hidden, disabled or covered button), lists errors after each step, and shows which text appeared or went away.
- Pop-ups (`alert`, `confirm`, `prompt`) are answered without showing anything, and since 0.34.0 so are printing and file pickers: the report says they were opened. Links and windows that would leave the app are reported, not followed.
- A page may send data only to its own server or other servers on this computer. Requests that send data to the internet (fetch, forms, beacons, WebSockets) are blocked. Pictures, styles and scripts from the web still load. Files on a network address (`file://server/…`) don't (since 0.35.0).
- A whole check, steps included, takes at most 60 seconds.
- At the **careful** level the agent asks before clicking and typing in the page (see [Approvals and Safety](Coding-Agent-Approvals-and-Safety#saved-checks)). Afterwards the task's changed files are checked again, because a local server may save what a click sends it.

</details>

### Page screenshots

*New in 0.29.0.* When the model can see images, the page check can also take a screenshot. The option is not offered to a model that can't see images.

- The picture is taken after the page's steps, scaled to at most 1,280 pixels, and given to the model together with the step results.
- Only the newest screenshot of a task goes to the model. Older ones are deleted from disk and become text.
- **Check my app** and saved checks take no screenshots.
- See also [Pictures](Coding-Agent-Projects-and-Tasks#pictures) for pictures you attach yourself.

## Trying out desktop apps

*New in 0.41.0.* The agent can now also try out desktop apps made with Electron. Your app opens on the screen, the agent clicks and types in it, reads what happens, and closes it again. Leave that window alone while it does.

<details>
<summary>More details</summary>

- It asks you every time, whatever your approval level, and there is no **Allow for this task**. The question lists every step. See [Approvals and Safety](Coding-Agent-Approvals-and-Safety).
- The app starts with an empty data folder, so your own saved data in it isn't touched. That does not protect everything: an app that saves in Documents or sends things online does so for real. The question names such places when it finds them in the code, but it can miss some.
- It takes at most two minutes. **Stop** closes the app sooner.
- An app that has to be built is built first. That is a step of its own, which may ask first too.
- If the app's files are in use by the copy you opened with **Run my app**, the agent asks you to close that one first. **Run my app** waits while the agent tries the app out.
- Files the app writes into your project belong to the task, so **Undo last task** removes them (this needs Git for Windows).
- It doesn't work for Python windows, Tauri, .NET or Flutter apps, or for Electron Forge apps that need a build. [Saved checks](#saved-checks) don't cover desktop apps.
- It isn't available where nobody can answer: batch runs, coding practice, reverse engineering, **Just ask** and **Plan first**.

</details>

## Saved checks

*New in 0.28.0.* Once the agent gets a feature of a web app working, it can save a short check for it. After later tasks, the app runs these checks again by itself, so a feature that worked keeps working.

<details>
<summary>More details</summary>

- A check is a page (a local address or an HTML file in the project), a few steps (type, click, ...) and texts that must then be on the page, with no errors. It is saved only if it passes right away.
- After every later coding task that changes files, the app runs the project's checks, one at a time, at most one minute for each and two minutes for all of them together (waiting for your answer to a question doesn't count).
  - It then posts one notice, such as "3 of 4 saved checks still work.", with a line for each broken check and for each one that could not run (the app could not start, or time ran out).
- **Fix these** starts a task that fixes the broken checks.
- **This changed on purpose** retires the checks that failed because you asked for that change.
- **Checks** in the top bar lists the checks with their last result. There you can use **Run now**, **Run all now** and **Delete**. Not while a task is running, and not from the phone.
- For pages of a server, the app uses **Run my app** when it is running (and leaves it running). Otherwise it starts the app with the Run my app command and stops it again afterwards.
- **Undo** of a task also undoes the checks that task saved or retired.
- A project keeps at most 20 checks. They are kept in the app's data, not in the project.

</details>

## Share my app

**Share my app** packages the project into one file you can give to other people:

| Project | Result |
| --- | --- |
| Electron app | a single portable `.exe` (electron-builder) |
| Python app | a single `.exe` (PyInstaller, one file) |
| Website | a `.zip` |

Click **Package it** to confirm. A running app is stopped first. The file goes in the project's `dist` folder, and the first time the agent may need to download packaging tools. When it's done, the conversation names the file and shows a **Show in folder** button. Packaging runs commands, so it asks first at your approval level, as usual.

## Save to GitHub

*New in 0.31.0. Never run against real GitHub yet.* **Save to GitHub** in the top bar backs the open project up to a **private** repository under your own GitHub account. The app does every step itself; the AI model is not involved.

**What you need:**

- [Git for Windows](https://git-scm.com), version 2.32 or newer.
- The [GitHub CLI](https://cli.github.com), signed in once. Open a terminal and run `gh auth login`.

The app finds both on the computer's PATH, never in the project folder. It runs Git without any of your own Git settings.

**Before you rely on the check:** it looks for common kinds of keys, so it can't find every secret. Look over what you save. A secret that was already saved to GitHub stays in the repository's history when you take it out later: change that password or key.

**How it goes:**

- The first save asks for a repository name (the project folder's name, tidied up) and makes a new private repository. If you already have a repository with that name, pick another: the app only saves into a repository it made itself.
- Every save first shows what will be sent: the repository (marked Private), how many files and how big, what is left out, and the description of the save. Nothing is sent until you press **Save to GitHub** there. Afterwards the conversation shows a link to the repository.
- It saves one project folder, following the project's own `.gitignore` files. A `.git` folder you already have in the project is never read or changed.

<details>
<summary>More details</summary>

**Always left out:**

- `node_modules`, `.env` files, Python environments and cache folders
- key and certificate files (`*.pem`, `*.key`, `*.pfx` and similar) and password vaults
- `.npmrc`, `.netrc`, `.ssh`, `.aws` and `.gnupg` folders, and Terraform state
- `.github/workflows` (workflows would run on GitHub on your Actions minutes)
- **Databases are never saved** (`*.db`, `*.sqlite`, `*.sqlite3`), because they often hold people's data and sign-ins
- folders that are Git projects of their own; these are named

If a `.gitignore` lets one of these back in, the save stops instead of sending it.

**The password and key check:** every file that would be sent is read first (files over 50 MB are never sent). The check looks for:

- private keys
- common service keys (AWS, GitHub, OpenAI, Anthropic, Slack, Google, Stripe, Hugging Face and others; GitLab tokens since 0.35.0)
- Slack and Discord webhook addresses (since 0.35.0)
- web addresses with a password in them
- long random values given to names like `password`, `secret`, `token` or `api_key`, and since 0.35.0 `secret_key`, `private_key`, `encryption_key` and `db_pass`

Django's own generated key (`django-insecure-…`), which every new Django project has, does not stop the save.

If it finds one, the save stops and names the file and line, showing only the first 4 characters. Then either take the secret out, or press **Leave this file out**. That list is kept in the app's own data, not in your project, and holds at most 500 files and folders (leave out a whole folder instead). **Put back** brings a file back.

The save also stops for folder and file links, a file that changes while it is being checked, and binary files the check can't read. Pictures, PDFs, archives, fonts, sound and video are sent after being checked.

**What makes it stop, for your safety:**

- The repository is no longer private, was renamed or moved, or is not yours.
- GitHub has changes the app didn't make. It never overwrites them.
- The folder is a whole drive, your user folder, a folder that holds the app's own data, something inside Windows or Program Files, or has more than 20,000 files.

The app never makes a repository public and never forces a push. If the app's data folder is lost (a new PC), the next save carries on from what is on GitHub.

**Known limits of the check:**

- Short plain passwords (`hunter2`, `password = summer2024`) and long passwords made only of letters (`password = correcthorsebatterystaple`) look like ordinary words and are not found.
- Keys written in these ways are not found: `define('DB_PASSWORD', '…')`, an `Authorization: Bearer …` header, and `<add key="…" value="…">` in XML config files.
- A hard link (a second name for a file somewhere else on the disk) can't be told apart from an ordinary file.

**Computer only.** The phone can't start a save or see its dialog. While a save is going, nothing else (a task, the queue, a practice run, Undo, a check) runs. See also [Approvals and Safety](Coding-Agent-Approvals-and-Safety#save-to-github-and-coding-practice).

</details>
