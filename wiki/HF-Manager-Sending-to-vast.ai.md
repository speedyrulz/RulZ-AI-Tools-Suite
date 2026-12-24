# Sending models to vast.ai

Since version 1.2.0 the Huggingface Manager sends models, single files and whole repos from Hugging Face straight
to a vast.ai instance you rented. You pick what to send and where it goes; **the instance downloads the files
itself**, at its own datacenter speed. Nothing passes through your computer, and the transfer keeps going on the
instance if you close the app or your internet drops.

## 1. Attach your instance

Open **vast.ai** in the top bar, give the app your vast.ai API key (or let it find the one you already set), and attach one of your instances.

> Your **ssh key must be in your vast.ai account** (*Keys*) **before** you rent the instance; for an instance rented
> earlier, add the key to that instance on vast.ai.

<details>
<summary>More details</summary>

![The vast.ai page: an attached instance, the instance list and the command prompt](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/hf-manager/screenshots/06-vast.png)

**With a vast.ai API key** (the easy way)

1. If you once ran `vastai set api-key <key>` (or set the `VAST_API_KEY` environment variable), the app already finds that
   key. Otherwise open **vast.ai API key and ssh key**, paste a key from
   [cloud.vast.ai/manage-keys](https://cloud.vast.ai/manage-keys/) and click **Save**.
2. Your instances appear in a list; click **Attach** on a running one. The app tries the instance's direct ssh port first,
   then vast's ssh proxy.

A saved key is never shown again: the box shows its first and last characters; the key-off button next to **Save**
forgets it.

**Without an API key**

Open **Connect with an ssh command instead**, paste the command from the instance's *Connect* button on vast.ai
(`ssh -p 12345 root@ssh4.vast.ai -L 8080:localhost:8080`) and click **Connect**. This also works for any other Linux
machine you reach with ssh, if it has Python 3.10 or newer.

**Your ssh key file**

If you use a key that is not one of ssh's defaults (`~/.ssh/id_ed25519`, `~/.ssh/id_rsa`), enter its file under **ssh
private key file**.

**Afterwards**

The attached instance stays attached until you click **Detach**, also after a restart of the app. **Test** checks it
answers and shows its GPU and free disk space; **Browse files** looks around its folders. If another tab attached a
different instance meanwhile, **Detach** refuses instead of detaching that one (since 1.15.0).

</details>

## 2. Pick what to send

Tick repos on My Hub, files in a repo, or type any public repo.

<details>
<summary>More details</summary>

Any of these, from your own account, an organization's, or anyone else's public repos:

| Where | How |
| --- | --- |
| **My Hub** | Tick repos in the table (type another username under *Namespace* to see theirs), then **To vast.ai**. Each row's **⋮** menu has *Send to vast.ai* too. Sends whole repos. |
| **A repo's files** | Tick files and folders, then **To vast.ai**. With nothing ticked it sends the folder you are in, or the whole repo at the top. |
| **vast.ai page, paste box** | Paste one per line: `user/model`, a huggingface.co link to a repo, a folder (`.../tree/main/vae`) or a single file (`.../blob/main/model.safetensors`), `datasets/user/name`, or an `hf://` path. Click **Add**. |
| **vast.ai page, search** | Search models or datasets by name; **+** adds the whole repo, the folder button opens it so you can pick single files. |

**To vast.ai ▸ Add to the vast.ai transfer list** collects things from several repos; the **Transfer list** on the
vast.ai page sends them all in one go.

</details>

## 3. Choose where and how

Pick the folder on the instance; the dialog shows the size and the free space there.

<details>
<summary>More details</summary>

The **Send to vast.ai** dialog shows how many files and how many GB you are about to send, the free space at the
destination, and whether your Hugging Face token goes along (see [Good to know](#good-to-know)). It sends to the
instance named at its top: if another tab attaches a different instance while the dialog is open, **Send** refuses
and nothing is sent.

**Where on the instance**: type a path, click **Browse...** to pick a folder on the instance (it shows file sizes
and when each item last changed; **New folder** names one that is created when the files arrive), or click a
suggestion. The app suggests the instance's ComfyUI model
folders (`checkpoints`, `diffusion_models`, `loras`, `text_encoders`, `vae`...), RulZ AI Trainer's `models` folder,
`/workspace`, your home folder and the last places you sent to.

**How**:

| Layout | Result for `vae/diffusion_pytorch_model.safetensors` sent to `/workspace/models` |
| --- | --- |
| Keep the repo's folders | `/workspace/models/vae/diffusion_pytorch_model.safetensors` |
| Files only, no folders | `/workspace/models/diffusion_pytorch_model.safetensors`. Best for ComfyUI model folders; chosen for you when you click one. When two files would get the same name the dialog says so and **Send** stays off until you pick another layout. |
| In a new folder named after the repo | `/workspace/models/<repo name>/vae/diffusion_pytorch_model.safetensors` |
| Into the Hugging Face cache | The `hub` folder inside the folder in the box (the app fills in the instance's `HF_HOME`, e.g. `/workspace/.hf_home`; a folder already named `hub` is used as it is), where `from_pretrained()` and RulZ AI Trainer find the model without downloading it again. Not for buckets. |

When you tick a folder, its name is kept (sending `transformer/` keeps `transformer/...`); a single file arrives
on its own.

**Only some files** (optional): *Only files matching* `*.safetensors, *.json` and *Skip files matching*
`*.bin, *.pt, onnx/*`. Patterns match the file name or its path in the repo; letter case does not matter. Handy for
repos that ship the same weights in several formats.

**Where each file goes** (optional, since version 1.25.0): give single files a folder of their own, for example to fill
ComfyUI's whole `models` folder in one go.

1. Set the folder at the top to the base folder, such as `/workspace/ComfyUI/models`.
2. Open **Where each file goes** and tick files.
3. Click **Put ticked files in...** and choose `vae`, `loras`, `text_encoders`... or type another folder, such as
   `loras/flux`, and click **Put**.

The table shows where every file will land; a pin marks the places you chose. A file keeps its name. **Reset ticked** and
**Reset all** go back to what the layout says. All files stay below the one base folder. **Save as kit** keeps the places;
the transfer list does not. The Hugging Face cache has its own places, so it is not possible with that layout.

Click **Send**.

</details>

## 4. Watch it

Each transfer shows its progress on the vast.ai page while the instance downloads it.

<details>
<summary>More details</summary>

![Transfers on the instance: one running, one done](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/hf-manager/screenshots/07-vast-transfers.png)

The transfer shows in the **Activity** panel with a progress bar, size and speed, and under **Transfers on the
instance** on the vast.ai page. There:

- **Cancel** stops it. Files that already arrived stay.
- **Retry** starts it again after an error, a cancel or a stop; files already there are skipped. It sends your token
  only if the transfer's last start did.
- **Retry with token** appears on a failed transfer that ran without your token (for example when the app could not
  check whether a repo is private). It starts the transfer again with the token.
- **Follow** shows a running transfer in the Activity panel again.
- **After a restart of the app** (since version 1.25.0), it takes up the transfers it was following by itself, as long as
  the same instance is attached. You see how they ended, and still get the Windows notification. When the instance cannot
  be reached, the app tries for about ten minutes. Then the card says so, without calling the transfer failed; opening
  the vast.ai page later catches up.
- The bin button removes a finished transfer from the list (and its leftover half-downloaded files); the files that
  arrived stay.
- A transfer whose instance was stopped or restarted shows as **stopped**; **Retry** carries on from the files that
  arrived.

These buttons act on the instance whose transfers the page shows. If another tab attaches a different instance, the
page keeps showing the first one and says "Another tab attached ...: reload the page to see its transfers"; the
command prompt, **Copy ssh command** and **Open terminal** refuse until you reload the page or press **Test**.

Sending the same thing again only fetches what is missing: a file already at the destination with the same size
**and** the same checksum (the Hub's sha256, or its git id) is skipped. A file of the same size with other content is
downloaded again, and the transfer line counts every existing file it overwrote as **replaced**. Bucket files have
no checksum the instance can check, so they are compared by size only.

</details>

## Setup kits

Do you send the same models to every new rental? Save them once as a kit, and send the kit to the next instance.

<details>
<summary>More details</summary>

Since version 1.18.0.

1. Fill in the **Send to vast.ai** dialog as usual: what to send, the folder, the layout and the filters.
2. Click **Save as kit** and give it a name. You do not have to send anything.
3. On a new instance, click **Send** on the kit's card under **Setup kits** on the vast.ai page. The dialog opens filled in,
   with the sizes and the free space; nothing goes until you click **Send** there. You can still change everything.

Good to know:

- A kit sends the **newest files** of its repos, not those of the day you saved it. A repo you picked at a fixed commit
  stays at that commit, and the card says so.
- **Something is not there any more** (deleted, renamed, or no access): the dialog names it, and **Send** stays off until you
  click **Go on with the rest** or **Cancel**. When the Hub just cannot be reached, it offers **Try again**.
- **Into the Hugging Face cache**: the kit uses the `HF_HOME` of each instance, unless you typed a folder of your own.
- **Places for single files** are kept too. When such a file is no longer on the Hub, the dialog says so and never uses its
  place for another file. Versions 1.18.0 to 1.24.0 cannot open a kit with places, but leave it alone.
- To change a kit, click **Send** on its card, change the dialog, and **Save as kit** under the same name. The app asks
  first, and names what the kit would lose. The pencil renames a kit, the bin deletes it. Neither touches your files.
- Kits are in the app's settings file on your computer. They hold no token and no instance. An older version of the app
  removes them from that file when it saves its settings.

</details>

## Save files from the instance

Before you end a rental, save what you made there (checkpoints, LoRAs, images) to a model, dataset or bucket of yours.

<details>
<summary>More details</summary>

Since version 1.17.0. **The instance uploads the files itself**; nothing passes through your computer, and it keeps
going when you close the app.

1. Click **Save files** on the attached instance (or **Pick files to save...** under *Save from the instance*). Tick files
   and folders, then **Next**.
2. Look at **Left out, NOT saved**: what will not go, and why.
3. Choose where: one of your models, datasets or buckets, a pasted link, or **New private bucket...**. Add a folder if you like.
4. Click **Save**, and wait until the card says that all files are on the Hub and match the instance.

**Before you end the rental, read the card.** The app never ends an instance, and does not tell you that it is safe to.

- **"Saved"** means that each file was compared with its copy on Hugging Face, at the time the card names.
- **"NOT saved"** lists what was left out, and files that were made or finished in the ticked folders after the list was
  made (a training that still runs). Start a new save for those. Next to files you ticked one by one the app does not look:
  tick the folder if new files may come.
- **Never uploaded:** keys, logins and system files (`.ssh`, `.env`, saved tokens...), and text files with a Hugging Face
  token or a private key in them, such as a notebook. The search reads the first 8 MB of a text file and does not look
  inside images or models, so do not count on it alone.
- **Links** to files are followed; linked folders are left out. Hidden files go only when you tick them.
- **Files of the same name** on the Hub: the same content is skipped, other content is refused unless you tick **Replace**.
  A bucket keeps no earlier version, so do not save the same names into it from two places at once.
- **Public places** need an extra tick each time. When the place turns public during the save, the save stops.
- **Cancel** stops it; what was already saved stays. **Retry** carries on, and asks again where needed.
- Up to 20,000 files at a time.

**Your token** goes to the instance for this, in memory only, never in a file there. Whoever controls that machine could
still use it while the save runs. Set an **upload token** that can write only to that place under **Settings**: it then
goes instead of your normal one.

</details>

## Command prompt

Run a command on the attached instance and watch its output, for example to check the GPU.

> **Leaving the vast.ai page or closing the app stops the command.** Start anything long (a training, a big download) with
> `nohup ... &` or in a terminal.

<details>
<summary>More details</summary>

Since version 1.3.0 the vast.ai page has a **Command prompt** card for the attached instance. Type a command, press
**Enter** (or **Run**), and its output streams into the box: check the GPU with `nvidia-smi`, the space with
`df -h /workspace`, what arrived with `ls -la`, or what is installed with `pip list`. The small buttons under the
input run those for you.

- Commands run in bash on the instance with its `/venv/main` Python on PATH, so `python` and `pip` are the same ones
  ComfyUI and vast.ai's templates use.
- The folder carries over: after `cd /workspace/ComfyUI` the next command runs there (the prompt shows where you
  are). Variables set with `export` do not carry over; put them on the same line (`export X=1; my-command`).
- **↑ / ↓** bring back earlier commands. `clear` empties the box.
- Progress bars (pip, downloads, tqdm) show as one live line under the box instead of hundreds of lines.
- While a command runs, **Enter** types your answer into it, for a question like `Proceed (y/n)?`.
- **Stop** presses Ctrl+C on the instance and closes the connection, so nothing is left running.
- **Open terminal** opens a real ssh window on your computer, logged in to the instance. vast.ai runs that session
  in `tmux`, so it keeps going when you close the window (press Ctrl+B then D to leave it running).
- **Copy ssh command** copies the line to paste into a terminal of your own.

Full-screen programs (`nano`, `htop`, `vim`) need **Open terminal**: the command prompt shows plain text only.

</details>

## Good to know

Private and gated repos work; your Hugging Face token goes to the instance only for those, and is never written to disk there.

<details>
<summary>More details</summary>

- **Private and gated repos** work: the app hands your Hugging Face token to the transfer over ssh, but only when a
  repo or bucket in the transfer is private or gated (since 1.8.3; before, it always went).
  - A transfer of public repos runs without it.
  - When the app cannot check a repo, the token does not go: the dialog says so, and **Retry with token** is there if the
    transfer then fails.
  - The token lives only in the environment of the transfer process on the instance, never on a command line and never in
    a file there.
  - For a gated model (Flux, Llama...) accept its terms on huggingface.co with the same account first.
- **The first transfer** on a new instance takes some seconds longer: it installs `huggingface_hub` into
  `~/.rulz-hf` on the instance (about 30 MB). The instance's own Python environments, ComfyUI's included, are not
  touched.
- **Speed:** a vast.ai instance typically pulls from Hugging Face at hundreds of MB/s to over 2 GB/s, much faster
  than uploading from home. Some hosts charge for download traffic: the rate is in the instance's details on vast.ai.
- **Disk space:** the dialog warns when the files don't fit. vast.ai disks cannot grow after renting. If the disk
  fills up anyway, the transfer stops with "The instance's disk is full: N of M files done. Free space, then Retry."
  No half-copied file is left in place of a finished one.
- Leftovers of a cancelled or failed transfer sit in a hidden `.rulz-hf-partial-...` folder inside the destination
  until you Retry or remove the transfer from the list.

</details>

## Troubleshooting

Fixes for the common problems: an ssh key the instance doesn't know, an instance that can't be reached, a refused API key, and more.

<details>
<summary>More details</summary>

| Problem | What to do |
| --- | --- |
| "refused your ssh key" | Add your public key (`~/.ssh/id_ed25519.pub` or `id_rsa.pub`) under *Keys* on cloud.vast.ai. An instance rented before that needs the key added to the instance itself (its key button on vast.ai). |
| "Could not connect" | The instance may still be starting, or stopped. Click refresh, then **Attach** again: it looks up the instance's current address. If the proxy route fails, the direct one often works (and the other way round). |
| "answered with a different host key than last time" | vast.ai gave the address to a new rental, or the instance was rebuilt. See [below](#a-changed-host-key). |
| "vast.ai refused the API key" | Make a new key at cloud.vast.ai/manage-keys and paste it under *vast.ai API key and ssh key*. |
| "… has a character that cannot be in a key" (vast.ai API key) | The key was pasted with a line break, a quote or a hidden character. Copy it again; the message names where the key came from. |
| "This machine has Python 3.x. Transfers need Python 3.10 or newer" | Use an instance or template with a newer Python. |
| "vast.ai answered 410 Gone" when listing instances | Versions before 1.8.3 used a list vast.ai has retired. Update the app. |
| "the list may be incomplete" or "changed while it was read" | vast.ai's instance list came back partial or changed while the app read it. Click refresh; the app does not show a list that could hide an instance. |
| "The instance's disk is full" | Delete files on the instance (the command prompt: `df -h /workspace`, then `rm`), then **Retry**. |
| "No ssh program found" | Windows: *Settings ▸ System ▸ Optional features ▸ OpenSSH Client*. Ubuntu: `sudo apt install openssh-client`. |
| A file failed with 401, 403 or "gated" | Check your token under **Settings**, and accept the model's terms on huggingface.co. Then **Retry**, or **Retry with token** when the transfer ran without your token. |
| "Could not install huggingface_hub on the instance" | The instance has no internet access to PyPI, or no `pip`. Try another instance or template. |

### A changed host key

Since 1.8.4 the app stops when an instance answers with another host key than last time, instead of switching to the
instance's other route: nothing is sent, and following a transfer stops too (the transfer keeps running on the instance).

> If you don't know why the key changed, **don't forget the key**: check the instance on vast.ai first.

If it is your instance and you know why:

1. Press **Test** on the attached instance, then **Forget this host's key** (or **Forget key and connect** while
   attaching) and confirm. The app connects again.
2. **Follow** a running transfer again.

If the message is about another route than the attached one, or another instance, it says so: Detach, then Attach that
instance again. That connects on a route that works, or offers **Forget key and connect** for the route whose key changed.

</details>
