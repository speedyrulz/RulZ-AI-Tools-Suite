# RulZ AI Trainer and Google Drive: privacy policy

Last changed: December 26, 2026

RulZ AI Trainer is a free, open source program that runs on your own computer. It can save the results of your training runs to your Google Drive, if you connect it.

## What it can access

- It asks Google for one permission: `drive.file`. With it, the program can see, make, change and delete only the files and folders it made itself. It cannot see anything else in your Drive.
- It does not ask for your name, email address, contacts or any other Google data.

## What it does with that access

- It makes a folder called **RulZ AI Trainer** in your Drive and uploads the training files you choose to it, such as LoRAs, sample images and training states.
- It asks Google for the name, folder, size and checksum of those files, to check that they arrived whole. It asks how much space is left when Google reports that your Drive is full.
- When a newer version of a file or training state has arrived, it deletes the older one it uploaded before.

## Where your data goes

- Files go straight from the machine that trains to your Google Drive. That machine may be one you rent. For each file it gets a temporary upload address that can write that one file. It never gets your Google sign-in.
- Your sign-in is kept in a file in your user folder on your own computer. It is sent only to Google.
- The makers of RulZ AI Trainer run no server for this and receive none of your data. Nothing is sold, shared, or used for advertising or to train AI models by them.

## Ending the access

- Press **Disconnect** in RulZ AI Trainer (GPUs > Automation), or remove the access at [myaccount.google.com/connections](https://myaccount.google.com/connections).
- Disconnecting deletes the sign-in from your computer. Files already in your Drive stay there until you delete them.

## Questions

Open an issue at [github.com/speedyrulz/RulZ-AI-Tools-Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues). Issues are public, so do not post personal details there.
