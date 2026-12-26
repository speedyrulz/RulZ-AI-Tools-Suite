---
id: google-drive
title: Fleet downloads to Google Drive
group: vast.ai
families:
- all
settings: []
replaces: []
dropped: []
summary: Send what Fleet copies from a rented machine to Google Drive, to this PC, or to both, and set up the Google project it needs.
---
[Fleet](topic:fleet) can save what it copies from an instance to **This PC**, to **Google Drive**, or to **Both**. Files for Drive go straight from the rented machine to Drive. They do not pass through this PC. This PC stays the default.

The rented machine never gets your sign-in. For each file it gets an address that can write that one new file and nothing else.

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

## When Drive cannot take a file

If Drive is full, the sign-in ended, or Google cannot be reached, Fleet waits and tries again. It does not send the files to this PC instead without saying so.

Before an instance is destroyed by itself, Fleet checks that the files are on Drive. If one is not there, it is copied to this PC and an event says so. If that fails, or Google cannot be asked for an hour, the instance is stopped, not destroyed.

## Disconnect

**Disconnect** ends the sign-in. If download rules still name Drive, you are asked to set them to This PC first. Files already in Drive stay there. Removing a run in RulZ AI Trainer does not remove its files in Drive.
