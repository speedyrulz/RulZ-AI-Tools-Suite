# Phone Access

With [RulZ Coding Agent for Android](Coding-Agent-Android-App), you can watch and control your projects from your phone: give it tasks, answer approvals, follow the steps and changed files, run your app, undo, switch models and change [Model Settings](Coding-Agent-Model-Settings). Everything still runs on the computer. This page covers the computer's side; the phone app itself is described on [Android App](Coding-Agent-Android-App).

![Settings with Let my phone connect on: the pairing QR code, address and port](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/coding-agent/screenshots/07-phone-access.png)

## Setup

Install the phone app from the launcher's QR code, turn on **Let my phone connect** on the computer, and pair the phone by scanning the code Settings shows. Both need Tailscale.

<details>
<summary>Show the steps</summary>

0. Install the app on the phone:
   - On the RulZ AI Tools Suite launcher's home page (1.11.0 or later) press **Coding Agent for Android**, or open the **Phone app** card on the RulZ Coding Agent page there.
   - Scan the QR code with the phone's camera and open the link to download the APK.
   - Open the APK to install it (allow installing from that source when Android asks).
   - The code always points at the newest release. See [Install the app](Coding-Agent-Android-App#install-the-app) for the other ways to get it.
1. Install [Tailscale](https://tailscale.com) on the computer and the phone, signed in to the same account.
2. In **Settings → Phone access**, turn on **Let my phone connect**. The first time, Windows may ask whether RulZ Coding Agent may use your networks. Allow it, or the phone can't connect.
3. In the app, tap **Add computer**, then **Scan QR code**, and point the camera at the code. Or scan it with the phone's camera app, tap the link and tap **Connect**. No camera? Tap **No camera? Type it in instead** and type the address, port and pairing code shown next to the QR code (the eye button shows the code). See [Pair with the computer](Coding-Agent-Android-App#pair-with-the-computer).

If Tailscale isn't connected on the computer, Settings says so instead of showing the QR code, and keeps checking until it is.

Settings lists the phones connected now, by the name each phone gives itself. This window follows what the phone opens, closes or undoes, and settings changed on the phone show here at once (since 0.35.0).

</details>

## On the phone

What the phone app can do (projects, the chat with its thinking box, steps, changed files, approvals, running your app, notifications, model settings, reverse engineering and, since 0.31.0, a read-only [Coding practice](Coding-Agent-Coding-Practice#on-the-phone) sheet) is described on [Android App](Coding-Agent-Android-App), with the RulZ Coding Agent version each feature needs on the computer.

## Browse from the phone

*New in 0.30.0.* The Android app's **Browse** tab (phone app 0.21.0) lists the open project's files and shows a file's text. It can't change anything.

A paired phone can still start tasks, and the agent can read files and run commands, so the pairing code is still the key to this computer.

<details>
<summary>More details</summary>

- Only projects opened or created in this window at least once can be browsed. Projects already in the recent list before 0.30.0 count. A folder opened only from the phone says to open it here once.
- Never browsable: a whole drive, your user folder or a folder above it, its Desktop, Documents, Downloads, Pictures, Music, Videos, OneDrive and AppData folders (also inside OneDrive), and folders such as `.ssh`, `.aws` or `.gnupg` in it.
- Inside a project, sensitive names are listed with a lock and never shown:
  - `.env` and `.env.*`, `*.pem`, `*.key`, `*.pfx`, `*.p12`, `id_*`, `.ssh`, `.aws`, `.gnupg`, `.git`, `.npmrc`, `.netrc`, and names with secret, credential, token or password.
  - Since 0.35.0 also key stores and vaults (`*.jks`, `*.keystore`, `*.p8`, `*.ppk`, `*.kdbx`), Terraform files (`*.tfvars`, state files), service account files and sign-in files such as `.envrc` and `.pypirc`.
  - Installed and generated folders such as `node_modules` aren't opened.
- Files over 1 MB, or that aren't text, aren't shown. A folder shows at most 2000 entries.
- Since 0.30.0 the phone's view of a task's changes ([Files](Coding-Agent-Android-App#working-on-a-project)) also only shows files that task changed, and never sensitive names.
- These limits apply to browsing only.

</details>

## Security

Only your own devices can reach the app (it listens on your Tailscale address only), and every connection needs the pairing code.

<details>
<summary>More details</summary>

- The app listens only on this computer's Tailscale address (port 7420), so only your own devices can reach it.
- Each connection needs the pairing code. After 10 wrong codes, that device is locked out for 10 minutes. Since 0.19.0 codes tried side by side, over several connections at once, count too.
- Since 0.19.0 web pages from other sites can't connect (only the phone app and programs without a web page), and one device can't hold more than 8 connections waiting for the code, so it can't keep your phone out.
- The phone app (since 0.6.0) doesn't try again by itself after a wrong code, since every try counts towards that limit: press **Try again** on its banner once the code is right. Its data, including the pairing code, is left out of Android backups.
- **Make a new code** disconnects every phone using the old one.
- The phone can do what this window does, except change phone access, the RulZ LLM Suite address and API key, or open dialogs, the browser or Explorer on the computer (a few other things are also [only on the computer](Coding-Agent-Android-App#only-on-the-computer)). Before 0.18.2 the computer still accepted an address sent from the phone (the Android app never offered it), so update if you use phone access.

</details>
