# RulZ File Manager: keys and file safety

Part of the [RulZ File Manager](File-Manager) guide.

## Keys

The keys are the ones File Explorer uses.

| Key | What it does |
| --- | --- |
| Enter | Open the selected file or folder |
| F2 | Rename |
| Delete | Move the selection to the Recycle Bin |
| Ctrl+C, Ctrl+X, Ctrl+V | Copy, cut, paste |
| Ctrl+Shift+N | New folder |
| Ctrl+N | New window |
| Ctrl+A | Select everything |
| Ctrl+L or Alt+D | Type a path in the address bar |
| Ctrl+F | Search in this folder |
| F5 | Refresh |
| Alt+Left, Alt+Right, Alt+Up | Back, forward, up one folder |
| Backspace | Back |
| Arrows, Home, End, Page Up, Page Down | Move the selection |
| Typing letters | Jump to the item that starts with them |
| Shift+click, Ctrl+click | Select a range, or add one item |
| Esc | Cancel what is open: the search, the address field, a question, the message about a folder that could not be opened |
| Mouse back and forward buttons | Back and forward |

Right-click opens a menu for the selection, or for the folder when nothing is selected.

## How your files are kept safe

These rules come before speed and before convenience.

- **Delete goes to the Recycle Bin**, so you can bring it back. If Windows cannot recycle something (a network drive or a
  USB stick, for example), the file stays where it is and you are told. Nothing in the app deletes a file for good.
- **Too big for the Recycle Bin? Then it stays.** Windows can delete a file for good, without a word, when it is larger than
  the drive's Recycle Bin. RulZ File Manager checks the drive's limit first, and says so instead of deleting. To delete such
  a file, use File Explorer, or raise the limit in the Recycle Bin's properties.
- **Nothing is replaced without a question.** If a file with the same name is already there, you choose: keep both (the new
  one gets a name like "Name (2)"), replace it, or skip it. The app also asks when several of the files you paste have the
  same name. Renaming a file only to change its capitals is allowed.
- **A replaced file can be brought back.** The new file is copied completely first, then the old one goes to the Recycle
  Bin, and only then does the new one take its name. If the old one cannot be recycled, it stays and the new copy is
  removed.
- **Folders are never merged or replaced.** If a folder's name is taken, both are kept ("Name (2)").
- **Moving to another drive copies first.** The copy is checked (same size, and the original has not changed in the
  meantime) before the original is removed. Folders are removed only when they are empty.
- **Shortcuts to folders (links and junctions) are never followed** when copying, moving or searching. A copy leaves them
  out and tells you, and they stay where they were. Links cannot be deleted in this version.
- **A folder cannot be put inside itself**, or inside a folder in it. Drive roots such as `C:\` cannot be renamed, moved
  or deleted.
- **Cancel** stops between files, or inside a big file. A half-finished copy is removed; the files that were finished
  stay.
- **Git pull never merges.** It pulls the whole repo the folder is in, and only when your branch can simply move forward. If you
  and the server both have new commits, or a file you changed would be overwritten, it stops and changes none of your files.
  As in a terminal, a repo's own settings and hooks can start programs during a pull: do not pull in a repo folder that you
  got from someone you do not trust, such as one from a zip file.
- **One problem does not stop the rest.** At the end you get a list of what did not work, with the file and a plain
  reason.
- **The place is checked again when the work starts**, not only when you were asked.
- **One job runs at a time.** Others wait. Closing the last window while a job runs asks first.

Copying a file into its own folder makes "Name - Copy", then "Name - Copy (2)".
