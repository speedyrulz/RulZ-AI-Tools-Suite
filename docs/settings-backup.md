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
6. **The list of installed apps** (`installs`): for each app with an install record its id, version and version label, whether
   the launcher installed it, whether it is held, its optional parts and whether it has a Desktop and a Start menu shortcut.
   Never its folder, program, arguments, dates or shortcut files. Only apps, parts, versions and labels of a known form are
   written, and the same check runs when reading. Nothing is installed from the list yet. A backup can hold only this list.
   An older launcher ignores it; for a file with only the list it says that nothing can be restored.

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

## Undo

The last restore can be undone, also after the launcher was restarted. Each field that still has the restored value gets
its earlier value back; one that was changed since is kept and named. An entry the restore added is taken out only while nothing
in it was changed or added. An app whose settings folder was moved since is left alone. The record stays in the launcher's data folder.
A backup can't be saved in a folder that holds an app's settings or the launcher's own.
