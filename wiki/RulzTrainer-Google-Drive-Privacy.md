# RulZ AI Trainer and Google Drive: privacy policy

Last changed: December 26, 2026

RulZ AI Trainer is a free, open source program that runs on your own computer. If you connect it, it can save the results of your training runs to your Google Drive, and keep datasets and LoRAs there that a rented machine downloads for a run.

## What it can access

- It asks Google for one permission: `drive.file`. With it, the program can see, make, change and delete only the files and folders it made itself. It cannot see anything else in your Drive.
- It does not ask for your name, email address or contacts.
- It asks Google for the ID number of the signed-in account, and keeps it on your computer. That is only to notice when you sign in with another account.

## What it does with that access

- It makes a folder called **RulZ AI Trainer** in your Drive and uploads the files you choose to it: LoRAs, sample images, training states, datasets as zip files, and the prepared data (cache) of a dataset.
- It asks Google for the name, folder, size and checksum of those files, to check that they arrived whole. It asks how much space is left in your Drive.
- When a newer version of a file or training state has arrived, it deletes the older one it uploaded before.
- It deletes a dataset, cache or LoRA from your Drive when you remove it in the program and choose that.

## When a rented machine downloads from your Drive

A rented machine never gets your Google sign-in, so it needs another way to fetch a file. The program does this for each file:

1. It makes a temporary copy of that one file in your Drive, in the folder **Lent**.
2. It shares the copy by link and gives the link to the rented machine. Google then gives that copy to **anyone who has the link**. The link is long and random and is not listed anywhere, but the rented machine and its owner could see it and use it.
3. It deletes the copy as soon as the download ends. The link then stops working. Your own file is never shared.

If your computer is off or offline when the download ends, the copy stays shared until the program runs again and can reach Google. You can also delete everything in the folder **Lent** yourself at any time.

Give a dataset zip a password when its pictures are private. Someone who gets the link then cannot open the pictures and captions, but can still read the file names in the zip. The rented machine does get the password, because it has to open the zip.

## Where your data goes

- Files go straight from the machine that trains to your Google Drive. That machine may be one you rent. For each file it gets a temporary upload address that can write that one file. It never gets your Google sign-in.
- Datasets, LoRAs and caches go from your Drive to the machine you rent, through the temporary copy described above.
- Your sign-in is kept in a file in your user folder on your own computer. It is sent only to Google.
- The makers of RulZ AI Trainer run no server for this and receive none of your data. Nothing is sold, shared, or used for advertising or to train AI models by them.

## Ending the access

- Press **Disconnect** in RulZ AI Trainer (GPUs > Automation), or remove the access at [myaccount.google.com/connections](https://myaccount.google.com/connections).
- Disconnecting first deletes the temporary copies that are still shared, then deletes the sign-in from your computer. If a copy cannot be deleted, the program tells you and asks before it goes on.
- Files already in your Drive stay there until you delete them.

## Questions

Open an issue at [github.com/speedyrulz/RulZ-AI-Tools-Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues). Issues are public, so do not post personal details there.
