---
id: google-drive
title: Google Drive
group: vast.ai
families:
- all
settings: []
replaces: []
dropped: []
summary: Save what Fleet copies from a rented machine to Google Drive, keep datasets, LoRAs and caches there for the next rental, and set up the Google project it needs.
---
[Fleet](topic:fleet) can save what it copies from an instance to **This PC**, to **Google Drive**, or to **Both**. Files for Drive go straight from the rented machine to Drive. They do not pass through this PC. This PC stays the default.

It also works the other way: a rented machine can download datasets, LoRAs and saved caches from your Drive, so this PC does not upload them each time.

The rented machine never gets your sign-in. For each file it saves it gets an address that can write that one new file and nothing else.

## Set it up in Google

You need your own Google project. It takes a few minutes, once.

1. In the Google Cloud console, make a project.
2. Enable the **Google Drive API** for it.
3. Open **Google Auth Platform**, press **Get started** and choose **External**.
4. Under **Audience**, press **Publish app**, or add yourself under **Test users**.
5. Under **Clients**, press **Create client**, pick **Desktop app**, then press **Download JSON**.

Publishing asks for a home page and a privacy policy link. With a test user instead, the sign-in ends after 7 days and has to be made again.

## Connect

Open GPUs, then **Automation**. Under **Automatic downloads**, find **Google Drive** and press **Set up Google Drive**. Give the client ID and secret, or the JSON file you downloaded, and press **Connect**. Google's page opens in a new tab: allow it there, and tick the box for Google Drive if Google shows one.

Connecting is only possible from a browser on this PC. The app can see only the files it made in your Drive. The client ID, secret and sign-in are kept in your user folder on this PC and are never shown again.

## Choose where each kind goes

Beside each rule, **Save to** says where that kind goes. Sample images, training maps, the best LoRA, every LoRA and training states can go to Drive. Logs and probe images always stay on this PC, because the run pages and reports read them here.

The same choice is in the download dialog, once only those kinds are ticked.

Files go into the folder **RulZ AI Trainer** in My Drive, one folder per instance and run.

**Training state on Google Drive only:** a lost run cannot be continued on another machine from it. That matters most on interruptible rentals. Pick **Both** to keep a copy on this PC.

## Datasets, LoRAs and caches for an instance

**A dataset.** Open it under Datasets and press **Save to Google Drive**. The app makes a zip of the folder, with a password if you give one, and uploads it. When the folder has changed, press **Save again**. **Zip to Google Drive** on the Datasets page takes a .zip you already have. A run that uses the dataset is sent as usual with Send to vast.ai, and the instance downloads the zip itself. If the folder has changed since the last save, the folder on this PC is uploaded instead.

**The prepared cache.** Turn on **Keep the prepared cache in Google Drive** on the dataset's page. After the run the instance uploads the prepared data (face analysis, latents, text features), and the next instance downloads it instead of computing it again. Pictures that changed are computed anew.

**A LoRA to continue from.** On the Train page, under Adapter > Start and resume, press **From Google Drive**. It lists the LoRAs that Fleet saved to Drive and the ones you uploaded. A run on this PC cannot use a LoRA in Drive: press **Download to this PC** first.

**A LoRA for test images.** Choose an instance under Run on. The LoRAs in Drive are then in the list.

**What is there.** GPUs, then Automation, lists everything under **In Google Drive**. There you can upload a LoRA, download one, remove files and check that Google still has them. The list has only files that this app saved, not other files in your Drive.

## The temporary link

To let the instance download a file, the app makes a temporary copy of it in the folder **Lent** and shares that copy by link. **Anyone who has the link can download the copy** until it is deleted. The app deletes it when the download ends. Your own file is never shared.

- **Give a dataset a password** if its pictures are private. The link then gives a zip that cannot be opened without it, though its file names can still be read. The instance gets the password, because it has to open the zip. LoRAs have no password.
- **Keep this PC on during the download.** If it goes off, the copy stays shared until the app runs again and can reach Google. You can delete what is in **Lent** yourself.
- The copy needs room in your Drive while it is there.

## When Drive cannot take a file

If Drive is full, the sign-in ended, or Google cannot be reached, Fleet waits and tries again. It does not send the files to this PC instead without saying so.

Before an instance is destroyed by itself, Fleet checks that the files are on Drive. If one is not there, it is copied to this PC and an event says so. If that fails, or Google cannot be asked for an hour, the instance is stopped, not destroyed.

## Disconnect

**Disconnect** deletes any temporary copies first, then ends the sign-in. If one cannot be deleted, you are told and asked. If download rules still name Drive, you are asked to set them to This PC first. Files already in Drive stay there. Removing a run in RulZ AI Trainer does not remove its files in Drive.
