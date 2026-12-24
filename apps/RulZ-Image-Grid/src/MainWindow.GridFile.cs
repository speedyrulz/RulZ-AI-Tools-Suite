using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using Microsoft.Win32;

namespace RulZImageGrid
{
    // Grid files: saving and opening a grid, asking before changes are lost, and finding images that were moved.
    public partial class MainWindow
    {
        const string AppName = "RulZ Image Grid", GridFilter = "Image grids (*" + GridFile.Extension + ")|*" + GridFile.Extension;
        const string NotFound = "File not found", ShapeChanged = "Its shape changed", NetworkImage = "Network image, not opened"; // on the tiles

        GridDocument document; // the grid on screen: its file, and what is in that
        int saves;             // the ones running or waiting for the one before them
        Task<bool> lastSave = Task.FromResult(true); // false: it failed
        readonly List<GridState[]> saving = new List<GridState[]>(); // the grid of each of those saves
        bool asking;           // the question about unsaved changes is open

        // What a test answers by itself: Windows' file dialogs, and the question whether to save.
        internal static Func<MainWindow, string, string> PickSaveFile = AskSaveFile;
        internal static Func<MainWindow, string> PickOpenFile = AskOpenFile;
        internal static Action<GridState, string> WriteGrid = GridFile.Write; // for a test, as slow as a network drive can be
        internal static Func<Window, string> PickFolder = owner => FolderPicker.AskOne(owner, "Pick the folder the missing images are in now");
        internal static Func<MainWindow, string, string, MessageBoxResult> AskSave = (w, title, text) =>
            Dialogs.Show(w, title, text, MessageBoxButton.YesNoCancel, MessageBoxImage.Question, "Save", noText: "Don't save");

        bool Unsaved => document.Unsaved(history.Current);

        /// <summary>The grid on screen is another one from here on, without a file. Call it when the cells and settings are right, before Record.</summary>
        void NewDocument()
        {
            document = new GridDocument(document);
            document.Start = Snapshot();
        }

        /// <summary>The file's name in the title bar, with a star while it has changes that aren't saved.</summary>
        void UpdateTitle() => Title = document.Path == null ? AppName : $"{Path.GetFileName(document.Path)}{(Unsaved ? "*" : "")} - {AppName}";

        // ───────────────────────── saving ─────────────────────────

        /// <summary>There is something to put in a file.</summary>
        bool CanSaveGrid => cells.Count > 0 || document.Path != null || Unsaved;

        internal async void SaveGrid() => await SaveCurrent();

        internal async void SaveGridAs() => await SaveToNewFile();

        /// <summary>Saves the grid to its file, or asks for one; false when that was cancelled or failed.</summary>
        Task<bool> SaveCurrent() => document.Path == null ? SaveToNewFile() : SaveTo(document.Path);

        async Task<bool> SaveToNewFile()
        {
            if (!CanSaveGrid)
            {
                statusText.Text = "There is nothing to save yet: add some images first.";
                return false;
            }
            string path = PickSaveFile(this, document.Path);
            if (path == null || closed) return false;
            if (!GridFile.Is(path)) // never over an image or another program's file
            {
                Dialogs.Show(this, "Choose another name", $"A grid file ends in {GridFile.Extension}, so it can't be saved as \"{Path.GetFileName(path)}\".",
                    MessageBoxButton.OK, MessageBoxImage.Warning);
                return false;
            }
            return await SaveTo(Path.GetFullPath(path));
        }

        /// <summary>
        /// Writes the grid as it is now, in the background and after any save that is still running. Changes made meanwhile are
        /// not in the file, and still count as unsaved when it is done.
        /// </summary>
        async Task<bool> SaveTo(string path)
        {
            history.EndBurst(); // typing that goes on is another undo step, so an undo comes back to what is in the file
            var grid = new[] { history.Current }; // UseCopies can put another in its place while this waits for a save before it
            saving.Add(grid);
            var saved = document;
            var before = lastSave;
            var done = new TaskCompletionSource<bool>();
            lastSave = done.Task;
            saves++;
            bool ok = false;
            try
            {
                string error = null;
                try
                {
                    await before;
                    if (!closed) statusText.Text = "Saving the grid…";
                    var now = grid[0];
                    var copies = await Task.Run(() =>
                    {
                        // Pasted pictures go along with the file: the copies first, so the file never names one that isn't there.
                        var made = PastedPictures.CopyFor(now, path);
                        WriteGrid(made.Of(now), path);
                        return made;
                    });
                    UseCopies(copies);
                    saved.Path = path;
                    saved.Saved = grid[0];
                    ok = true;
                }
                catch (Exception ex) when (!(ex is OutOfMemoryException)) { error = ex.Message; }
                if (closed) return ok;
                UpdateTitle();
                statusText.Text = ok ? $"Saved the grid to {path}" : "The grid was not saved.";
                if (!ok) Dialogs.Show(this, "Couldn't save the grid", "Couldn't save the grid:\n\n" + error, MessageBoxButton.OK, MessageBoxImage.Error);
                return ok;
            }
            finally
            {
                // After the message: what waits for this save, such as closing the window, must not take that away.
                saves--;
                saving.Remove(grid);
                done.SetResult(ok);
            }
        }

        static string AskSaveFile(MainWindow owner, string current)
        {
            // The dialog starts in the folder it showed last, not in the images' own: that can be on a network share.
            var dlg = new SaveFileDialog
            {
                Title = "Save grid",
                Filter = GridFilter,
                FileName = current == null ? AppName : Path.GetFileNameWithoutExtension(current),
                DefaultExt = GridFile.Extension,
                AddExtension = true,
                OverwritePrompt = true,
            };
            if (current != null) dlg.InitialDirectory = Path.GetDirectoryName(current);
            return dlg.ShowDialog(owner) == true ? dlg.FileName : null;
        }

        // ───────────────────────── before changes are lost ─────────────────────────

        /// <summary>Asks whether to save. Yes: save, No: don't, Cancel: leave everything as it is.</summary>
        /// <param name="first">What is about to happen, when that isn't clear by itself.</param>
        MessageBoxResult AskToSave(bool closing, string first = null)
        {
            if (asking) return MessageBoxResult.Cancel; // the question is open already
            asking = true;
            try
            {
                if (WindowState == WindowState.Minimized) WindowState = WindowState.Normal; // or the question is minimized with it
                string lost = closing ? "Without saving, {0} are lost." : "Without saving, {0} are gone once you close the app; until then, Undo brings them back.";
                if (first != null) first += " ";
                return document.Path != null
                    ? AskSave(this, "Save the changes?", $"{first}\"{Path.GetFileName(document.Path)}\" has changes that aren't saved. {string.Format(lost, "they")}\n\nSave the changes?")
                    : AskSave(this, "Save this grid?", $"{first}This grid isn't saved yet. {string.Format(lost, S.Detail == null ? "its texts, labels and gaps" : "its texts, labels, gaps and marked detail")}\n\nSave this grid?");
            }
            finally { asking = false; }
        }

        /// <summary>Asks before the grid is replaced, when that loses something; false to leave it.</summary>
        async Task<bool> SettleChanges(string first = null)
        {
            while (true)
            {
                while (saves > 0) await lastSave;
                if (closed) return false;
                if (!Unsaved) return true;
                var answer = AskToSave(false, first);
                if (answer == MessageBoxResult.No) return true;
                if (answer != MessageBoxResult.Yes || !await SaveCurrent()) return false;
                // Once more: the grid can have been changed while it was being saved.
            }
        }

        /// <summary>
        /// Asks again just before the grid is replaced if it was changed after <see cref="SettleChanges"/>: the window can be
        /// used while images are looked for and read. Also waits for a save, and leaves the grid while the question is open.
        /// </summary>
        /// <param name="settled">The grid as it was when that ended.</param>
        async Task<bool> SettleSince(GridState settled)
        {
            while (asking || saves > 0 || history.Current != settled)
            {
                settled = history.Current;
                if (!await SettleChanges()) return false;
            }
            return true;
        }

        void Window_Closing(object sender, CancelEventArgs e)
        {
            if (e.Cancel) return;
            if (asking)
            {
                e.Cancel = true;
                return;
            }
            if (saves == 0)
            {
                if (!Unsaved) return;
                var answer = AskToSave(true);
                if (answer == MessageBoxResult.No) return;
                e.Cancel = true;
                if (answer != MessageBoxResult.Yes) return;
            }
            else e.Cancel = true; // the window stays until the file is written
            // A window can't be closed again while it is closing, so the rest comes after this event.
            bool save = saves == 0;
            Dispatcher.BeginInvoke(new Action(async () =>
            {
                if (save && !await SaveCurrent()) return;
                if (!await lastSave) return; // it failed, and said so: the window stays
                // Closing asks again if the grid was changed meanwhile.
                if (!closed) _ = Dispatcher.BeginInvoke(new Action(() => { if (!closed) Close(); }));
            }));
        }

        void App_SessionEnding(object sender, SessionEndingCancelEventArgs e) => e.Cancel = HoldsSessionEnd();

        /// <summary>
        /// Windows is shutting down or signing out. With something to lose, the answer is "not yet", straight away: Windows
        /// then says that this app is holding it up, and lets the user go back to the question or shut down anyway.
        /// </summary>
        bool HoldsSessionEnd()
        {
            if (closed || (!asking && saves == 0 && !Unsaved)) return false;
            // Not over another dialog that is open: the window can't close under it.
            if (!asking && !System.Windows.Interop.ComponentDispatcher.IsThreadModal)
                Dispatcher.BeginInvoke(new Action(() => { if (!closed) Close(); }));
            return true;
        }

        // ───────────────────────── opening ─────────────────────────

        static string AskOpenFile(MainWindow owner)
        {
            var dlg = new OpenFileDialog { Title = "Open grid", Filter = GridFilter + "|All files|*.*" };
            return dlg.ShowDialog(owner) == true ? dlg.FileName : null;
        }

        internal void BrowseForGrid()
        {
            string path = PickOpenFile(this);
            if (path != null) OpenGrid(path);
        }

        /// <summary>
        /// What was dropped, picked or given on the command line: one grid file by itself is opened. Among other files a grid
        /// file is left out, as every file that isn't an image is, because opening it would replace the grid.
        /// </summary>
        internal async void OpenOrAdd(string[] paths, int insertAt = -1) => await OpenOrAddNow(paths, insertAt);

        /// <summary>The same; ends when the images are on the grid. A grid file is still being opened then.</summary>
        async Task OpenOrAddNow(string[] paths, int insertAt = -1)
        {
            int grids = paths.Count(GridFile.Is);
            if (grids == 1 && paths.Length == 1) OpenGrid(paths[0]);
            else if (grids > 0 && grids == paths.Length)
            {
                statusText.Text = "No grid was opened.";
                // After the drop has ended: File Explorer waits for that.
                _ = Dispatcher.BeginInvoke(new Action(() =>
                {
                    if (!closed) Dialogs.Show(this, "One grid at a time", "The window shows one grid. Drop or pick a single grid file.", MessageBoxButton.OK, MessageBoxImage.Information);
                }));
            }
            else await AddFilesNow(paths, insertAt);
        }

        /// <summary>
        /// Opens a grid file in place of the grid, as one undo step. Until all of it is known to be good, and the user has had
        /// the chance to save, the grid stays as it is.
        /// </summary>
        internal async void OpenGrid(string path)
        {
            int generation = loadGeneration; // Clear All stops this, as it does every load
            bool Stopped() => closed || generation != Volatile.Read(ref loadGeneration);
            LoadingStarted();
            try
            {
                statusText.Text = "Opening the grid…";
                path = Path.GetFullPath(path); // now: a file dialog changes the folder it is relative to
                var file = await Task.Run(() => GridFile.Read(path));
                if (Stopped()) return;
                bool again = saves > 0 || Unsaved; // it can be the very file that is saved to now
                if (!await SettleChanges())
                {
                    if (!Stopped()) statusText.Text = "The grid wasn't opened.";
                    return;
                }
                if (Stopped()) return;
                var settled = history.Current;
                if (again) file = await Task.Run(() => GridFile.Read(path));
                if (Stopped()) return;
                var images = new SavedImages(file, path);
                generation = ++loadGeneration; // images still loading for the old grid stay out of this one

                statusText.Text = "Looking for the images…";
                await Task.Run(() => images.Look(Stopped));
                if (Stopped()) return;
                var shares = images.Shares;
                if (shares.Count > 0)
                {
                    if (shares.Count > MostShares)
                    {
                        images.RefuseShares();
                        Dialogs.Show(this, "Network images aren't opened",
                            $"This grid's images are said to be on {shares.Count:N0} different network shares. That is more than the app asks about, so none of them is looked at. Those images are shown as missing.",
                            MessageBoxButton.OK, MessageBoxImage.Warning);
                    }
                    else if (AskNetwork(shares)) await Task.Run(() => images.LookOnShares(Stopped));
                    else images.RefuseShares();
                    if (Stopped()) return;
                }
                await images.ReadSizes(Stopped);
                if (Stopped()) return;
                var now = history.Current;
                if (!await SettleSince(settled))
                {
                    if (!Stopped()) statusText.Text = "The grid wasn't opened.";
                    return;
                }
                if (Stopped()) return;
                if (now != settled && !Unsaved && string.Equals(document.Path, path, StringComparison.OrdinalIgnoreCase))
                {
                    OpenGrid(path); // the changes were saved to this very file, after it was read
                    return;
                }
                ShowOpened(file.Settings, images, path);
            }
            catch (Exception ex) when (ex is GridFileException || ex is ArgumentException || ex is NotSupportedException || ex is IOException || ex is System.Security.SecurityException)
            {
                if (Stopped()) return;
                statusText.Text = "The grid wasn't opened.";
                Dialogs.Show(this, "Couldn't open the grid", $"Couldn't open \"{path}\".\n\n{ex.Message}", MessageBoxButton.OK, MessageBoxImage.Warning);
            }
            finally { LoadingEnded(); }
        }

        const int MostShares = 15; // every one has to be seen before a yes, so no more than fit in a message

        /// <summary>
        /// A share's name as it can be shown: marks that turn the writing direction around, line breaks and rows of spaces
        /// could make it look like another, or push the rest out of sight.
        /// </summary>
        internal static string PlainShare(string share)
        {
            var plain = new StringBuilder();
            char last = '\0';
            foreach (char c in share)
            {
                var kind = char.GetUnicodeCategory(c);
                bool odd = kind == UnicodeCategory.Format || kind == UnicodeCategory.Control || kind == UnicodeCategory.LineSeparator || kind == UnicodeCategory.ParagraphSeparator
                    || (kind == UnicodeCategory.SpaceSeparator && (c != ' ' || last == ' '));
                plain.Append(odd ? '?' : c);
                last = c;
            }
            return plain.Length > 340 ? plain.ToString(0, 340) + "…" : plain.ToString(); // longer than a real server and share can be
        }

        /// <summary>
        /// Lists the network shares that a grid file's images are on. Windows can send the user's sign-in details to a server
        /// just by looking for a file there, so with a file from someone else that is the user's choice.
        /// </summary>
        bool AskNetwork(List<string> shares)
        {
            return Dialogs.Show(this, "Look for images on the network?",
                "Some of this grid's images are on the network, in:\n\n" + string.Join("\n", shares.Select(PlainShare)) +
                "\n\nLooking there can send your Windows sign-in details to that computer. Say yes only if you know it. Otherwise those images are shown as missing." +
                "\n\nLook for them there?",
                MessageBoxButton.YesNo, MessageBoxImage.Warning, "Look there", danger: true, noText: "Don't look", noFirst: true) == MessageBoxResult.Yes;
        }

        void ShowOpened(GridSettings settingsInFile, SavedImages images, string path)
        {
            RememberLayout(); // what the options are now is what the next start gets, whatever is in the file
            var usual = new GridSettings();
            LayoutOptions.Read(settings, usual);

            var (opened, notFound) = images.Cells();
            cells.Clear();
            cells.AddRange(opened);
            S = settingsInFile.Clone();
            if (S.KeepPlaces || cells.All(c => c.IsEmpty)) Tidy(); // a file made by hand can end in half a row
            selected = -1;
            autoFit = true;
            foreach (int id in notFound) unreadable[id] = NotFound;
            document = new GridDocument { Path = path, FromFile = S.Clone(), Usual = usual };
            document.Start = document.Saved = Snapshot(); // before it is recorded, which shows the title
            Record("opening a grid");
            ShowSettings();
            Rebuild();

            int missing = cells.Count(IsMissing);
            statusText.Text = $"Opened {Path.GetFileName(path)} with {FolderWindow.Count(ImageCount, "image")}." + (missing == 0 ? ""
                : $" {missing:N0} {(missing == 1 ? "is" : "are")} missing: Grid > Find missing images… looks in another folder.");
        }

        // ───────────────────────── missing images ─────────────────────────

        /// <summary>The image was looked for and isn't there, or it is on a share that may not be looked at.</summary>
        bool IsMissing(Cell c) => !c.IsEmpty && (c.Image.Refused || (unreadable.TryGetValue(c.Id, out string why) && why == NotFound));

        internal async void FindMissingImages()
        {
            if (!cells.Any(IsMissing)) return;
            string folder;
            try { folder = PickFolder(this); }
            catch (Exception ex) when (ex is COMException || ex is InvalidCastException)
            {
                Dialogs.Show(this, "The folder dialog didn't open", "Windows' folder dialog couldn't be used:\n\n" + ex.Message, MessageBoxButton.OK, MessageBoxImage.Warning);
                return;
            }
            if (folder == null || closed) return;
            var missing = cells.Where(IsMissing).ToList();
            var inUse = new HashSet<string>(cells.Where(c => !c.IsEmpty && !IsMissing(c)).Select(c => c.Image.Path), StringComparer.OrdinalIgnoreCase);
            int generation = loadGeneration;
            bool Stopped() => closed || generation != Volatile.Read(ref loadGeneration);
            LoadingStarted();
            try
            {
                statusText.Text = $"Looking for {FolderWindow.Count(missing.Count, "missing image")} in {folder}…";
                MissingImages result;
                try { result = await Renderer.RunSta(() => MissingImages.Search(folder, missing.Select(c => c.Image), Stopped, inUse)); }
                catch (Exception ex) when (ex is IOException || ex is ArgumentException || ex is NotSupportedException || ex is System.Security.SecurityException)
                {
                    if (!Stopped()) statusText.Text = "That folder can't be searched: " + ex.Message;
                    return;
                }
                if (Stopped()) return;

                int found = 0, sel = selected;
                foreach (var cell in missing)
                {
                    int i = IndexOf(cell.Id); // the grid may have changed meanwhile
                    if (i < 0 || cells[i].Image != cell.Image || !result.Found.TryGetValue(cell.Image, out var image)) continue;
                    // Another cell, not the same with another image: an undo must not show this picture for the missing one.
                    cells[i] = Cell.New(image, cells[i].Text);
                    found++;
                }
                if (found > 0)
                {
                    selected = sel;
                    Record("finding missing images");
                    Rebuild();
                }
                int left = cells.Count(IsMissing);
                var why = new List<string>();
                if (left > 0 && result.InDoubt > 0) why.Add($"for {result.InDoubt:N0} it isn't clear which file is the right one: pick a folder closer to {(result.InDoubt == 1 ? "it" : "them")}");
                if (left > 0 && result.OtherShape > 0) why.Add($"{result.OtherShape:N0} {(result.OtherShape == 1 ? "has" : "have")} another shape now");
                if (left > 0 && result.StoppedEarly) why.Add($"only the first {MissingImages.MostFolders:N0} folders were searched");
                statusText.Text = $"Found {FolderWindow.Count(found, "missing image")}, {(left == 0 ? "and none is" : $"{left:N0} {(left == 1 ? "is" : "are")} still")} missing" +
                    (why.Count == 0 ? "." : " (" + string.Join("; ", why) + ").");
            }
            finally { LoadingEnded(); }
        }
    }
}
