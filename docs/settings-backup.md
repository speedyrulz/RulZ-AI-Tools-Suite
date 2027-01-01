# Back up and restore settings

The rules of the launcher's settings backup (Maintenance page). The shapes are in `src/shared/settingsBackup.ts`, the
fields in `src/shared/settingsSpec.ts`, the work in `src/main/settingsBackup.ts`.

## What a backup holds

1. **Only fields named in the table.** A value travels when the table names its field and the value passes the field's
   check. The same check runs when saving and when restoring. Anything else in an app's file is neither saved nor changed.
2. **Never a key.** Keys, tokens, passwords, webhook addresses, SSH paths and remote connections are not in the table.
   Besides that, a text or map key that looks like a key is left out, and so is any text that contains the current value of a
   secret field of any app in the table (of 8 characters or more: a shorter one would match ordinary words).
3. **Never a command**: no commands, extra arguments or environment values, and no list of programs an app runs.
4. **Never state**: no models, outputs, chats, libraries, histories, drafts, queues, jobs or rentals.
5. Two values never travel though their field does or could: the Image Tournament's "Delete permanently", and the Model Library's holding time.
6. **The list of installed apps** (`installs`): for each app with an install record its id, version and version label,
   whether the launcher installed it, whether it is held, its optional parts and whether it has a Desktop and a Start
   menu shortcut.
   - Never its folder, program, arguments, dates or shortcut files. Only apps, parts, versions and labels of a known
     form are written, and the same check runs when reading. A backup can hold only this list.
   - An older launcher ignores it; for a file with only the list it says that nothing can be restored.

## Installing the listed apps

1. A row is an app of the list that the launcher knows and that is not installed here. It is ticked, except one that was
   found or added by hand (`managed` false): its owner may keep it somewhere else. An id the launcher does not know is
   named and never installed. An app that is being installed, or was installed meanwhile, is not installed again.
2. An app goes into this PC's default folder. The file never names a place, a command or a web address: only app ids,
   versions, optional parts of the catalog and the two shortcut switches are taken from it. Missing requirements are
   installed where winget can; the app is not started afterwards.
3. Installing uses the calls of the install dialog, of Other versions and of Hold. One app at a time; a failure does not
   stop the rest, Cancel does. An app that others of the list need goes first. The queue goes on with the dialog closed
   and ends when the launcher is quit. It and Update all never run at the same time.
4. A held app is installed at the newest version, then at the saved one, then held. Before anything is installed the
   launcher looks the saved version up (read-only). A source install saved after a release ("v1.2.0 + 3 commits") gets
   that release.
   - A release that is gone is replaced by the nearest older one, which is named. When there is none, or the list can't
     be read, the row is not ticked; ticked, the newest is installed and not held.
   - When the switch to the saved version fails, the app stays at the newest and is not held.
5. One question about free space covers the whole batch. It only warns.
6. The end names every app that was not installed, or not at its saved version, with the reason. Opening the same file
   again shows what is left.

## Restoring

1. A field is either restored with its app (`auto`) or shown with its current and new value and only restored when ticked
   (`confirm`). `confirm` is for what belongs to one PC (ports, graphics cards, program folders), for addresses outside this PC, and
   for switches that make an app act by itself, open it to other devices, or ask less.
2. Writing goes only to places the table knows for an installed app. A backup file never names a place.
3. The app must be closed, no install may run, and the launcher does not start the app meanwhile.
4. The values are merged into the live file. Everything else in it stays as it is, to the byte where the format allows it and with every number as
   it was written. Before the new text is used it is read back and compared: it must differ from the old one in exactly the planned fields.
5. A live file that is damaged, unreadable, a link, or in recovery is left alone. A file that does not exist yet is only created where the table says that is safe.
6. Entries are matched by what they are (an address, a folder), not by random ids. Nothing is ever deleted. An entry that would be incomplete is left out whole.
7. What the owner ticks is shown whole, and a tick counts only while both values are the ones that were shown.
8. No text with control characters is written. Addresses are written in the form the launcher parsed, not as the backup spelled them.
9. A restore is of a preview with a confirm id of its own, which works once and for 10 minutes.
   - Installing the listed apps can take longer, so the file that was read is kept while its preview is open and gives a
     new preview, with a new id. An old id never becomes valid again.
   - A Restore that finds its list run out restores nothing: the new one is shown and has to be chosen again. Neither
     Restore nor Undo is offered while the listed apps are being installed.
10. An app that has not made its settings yet is left alone; the launcher offers to start it, to be closed and checked again.

## Undo

The last restore can be undone, also after the launcher was restarted. Each field that still has the restored value gets
its earlier value back; one that was changed since is kept and named. An entry the restore added is taken out only while nothing
in it was changed or added. An app whose settings folder was moved since is left alone. The record stays in the launcher's data folder.
A backup can't be saved in a folder that holds an app's settings or the launcher's own.
