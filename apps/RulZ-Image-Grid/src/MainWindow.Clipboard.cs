using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;

namespace RulZImageGrid
{
    // Copy and paste: files and pictures from the clipboard, the finished grid onto it, and the folder the pasted pictures are in.
    public partial class MainWindow
    {
        Task lastPaste = Task.CompletedTask; // ends when what it brought is on the grid
        bool copying;
        bool copyAsked; // again, while a copy was running
        CancellationTokenSource copyCancel;
        bool clearingPasted; // the pasted pictures are being looked through, or the question about them is open

        /// <summary>The keys typed now are for a box, which has a copy and paste of its own.</summary>
        static bool TypingInBox => IsTextEditor(Keyboard.FocusedElement);

        internal static bool IsTextEditor(IInputElement focused) => focused is TextBoxBase || focused is PasswordBox;

        // ───────────────────────── paste ─────────────────────────

        /// <summary>
        /// Adds what is on the clipboard at the end of the grid: copied files as if they were dropped, and a copied picture
        /// from the file that it is saved in first. Pastes that follow each other quickly arrive in their order.
        /// </summary>
        internal async void Paste()
        {
            if (dragIndex >= 0) return; // not while a tile is held down
            int generation = loadGeneration; // Clear All stops this, as it does every load
            bool Stopped() => closed || generation != Volatile.Read(ref loadGeneration);
            var before = lastPaste;
            var done = new TaskCompletionSource<bool>();
            lastPaste = done.Task;
            LoadingStarted();
            try
            {
                statusText.Text = "Pasting…";
                string[] files = null;
                string unusable = null, notSaved = null;
                try
                {
                    // Read now, not after the paste before this one: by then the clipboard can hold something else.
                    (files, notSaved) = await Renderer.RunSta(() => TakePasted(Stopped));
                }
                catch (ClipboardException ex) { unusable = ex.Message; }
                await before;
                if (Stopped()) return;
                if (unusable != null) statusText.Text = "Nothing was pasted: " + unusable;
                else if (notSaved != null)
                {
                    statusText.Text = "Nothing was pasted.";
                    Dialogs.Show(this, "Couldn't paste the picture", "Couldn't save the picture that was pasted:\n\n" + notSaved, MessageBoxButton.OK, MessageBoxImage.Error);
                }
                else if (files == null) statusText.Text = "There is no image or file on the clipboard to paste.";
                else await OpenOrAddNow(files);
            }
            finally
            {
                LoadingEnded();
                done.SetResult(true);
            }
        }

        /// <summary>The files to add: the copied ones, or the one that the copied picture is in now; or why that couldn't be saved.</summary>
        static (string[] files, string notSaved) TakePasted(Func<bool> stop)
        {
            try
            {
                var found = ClipboardImages.Take(stop);
                if (found.Files != null || found.Picture == null || stop()) return (found.Files, null);
                try { return (new[] { PastedPictures.Save(found.Picture) }, null); }
                catch (OutOfMemoryException ex) { throw new ClipboardException("there isn't enough memory for the picture on the clipboard.", ex); }
                catch (Exception ex) { return (null, ex.Message); } // a full disk, or a folder that can't be written to
            }
            catch (Exception ex) when (!(ex is ClipboardException)) { throw new ClipboardException("what is on the clipboard can't be read.", ex); }
            finally
            {
                _ = Task.Run(() => { GC.Collect(); GC.WaitForPendingFinalizers(); }); // a picture's memory goes only this way, and it can be a lot
            }
        }

        // ───────────────────────── copy ─────────────────────────

        /// <summary>Puts the finished grid on the clipboard as one image, as it is now. The window can be used meanwhile.</summary>
        internal async void CopyGrid()
        {
            if (dragIndex >= 0) return;
            if (copying)
            {
                copyAsked = true;
                return;
            }
            if (cells.Count == 0)
            {
                statusText.Text = "There is nothing to copy yet: add some images first.";
                return;
            }
            var s = S.ForExport(cells.Count);
            var items = ItemsToDraw();
            var cts = copyCancel = new CancellationTokenSource();
            copying = true;
            copyAsked = false;
            try
            {
                statusText.Text = "Copying the grid…";
                var missing = await Task.Run(() => ExportWindow.CantBeFound(items));
                if (closed) return;
                if (missing.Count > 0)
                {
                    statusText.Text = "The grid was not copied.";
                    ExportWindow.ShowCantBeFound(this, missing, "copied");
                    return;
                }
                var (width, height) = await ClipboardImages.CopyGrid(s, items, 1, null, cts.Token);
                if (closed) return;
                var full = GridLayout.Compute(s, items);
                double fullWidth = Math.Max(1, Math.Round(full.Width)), fullHeight = Math.Max(1, Math.Round(full.Height));
                statusText.Text = width == fullWidth && height == fullHeight ? $"Copied the grid as a {width:N0} × {height:N0} px image."
                    : $"Copied the grid, scaled down to {width:N0} × {height:N0} px: a copy has at most {ClipboardImages.MaxCopyPixels / 1_000_000:N0} megapixels, and the full size is {fullWidth:N0} × {fullHeight:N0} px.";
                if (copyAsked) statusText.Text += " It is the grid as it was when that copy started: press Ctrl+C again for the grid as it is now.";
            }
            catch (OperationCanceledException) when (cts.IsCancellationRequested) { } // the window was closed
            catch (ClipboardException ex) { if (!closed) statusText.Text = "The grid was not copied: " + ex.Message; }
            catch (Exception ex)
            {
                if (closed) return;
                statusText.Text = "The grid was not copied.";
                Dialogs.Show(this, "Couldn't copy the grid", "Couldn't copy the grid:\n\n" + ex.Message, MessageBoxButton.OK, MessageBoxImage.Error);
            }
            finally { copying = false; }
        }

        // ───────────────────────── pasted pictures ─────────────────────────

        /// <summary>
        /// The grid was saved with copies of its pasted pictures: from here on the window uses those too, in every step that
        /// undo and redo can bring back. That is no change to the grid, so there is no step for it and nothing is unsaved.
        /// </summary>
        void UseCopies(PictureCopies copies)
        {
            if (copies.None) return;
            bool renamed = false;
            for (int i = 0; i < cells.Count; i++)
            {
                var now = copies.Of(cells[i]);
                renamed |= now.Caption != cells[i].Caption;
                cells[i] = now; // with the same id, so its preview stays
            }
            history.Replace(copies.Of);
            // What a grid is compared with to find out whether it was changed has to change along.
            foreach (var d in history.States.Select(g => g.Document).Concat(new[] { document }).Distinct())
            {
                d.Start = copies.Of(d.Start);
                d.Saved = copies.Of(d.Saved);
            }
            foreach (var grid in saving) grid[0] = copies.Of(grid[0]);
            if (renamed && !closed) Rebuild(); // the copy got another name, which is shown under it
        }

        /// <summary>Something runs that may still need a pasted picture.</summary>
        bool NeedsPasted => loading > 0 || saves > 0 || copying || previewsLoading.Count > 0;

        /// <summary>The images on the grid, and those that undo and redo can bring back.</summary>
        HashSet<ImageRecord> ImagesInUse() => new HashSet<ImageRecord>(
            cells.Concat(history.States.SelectMany(g => g.Cells)).Where(c => !c.IsEmpty).Select(c => c.Image));

        /// <summary>Deletes the pasted pictures that this window doesn't use, after a question.</summary>
        internal async void ClearPastedPictures()
        {
            if (clearingPasted) return;
            clearingPasted = true;
            try
            {
                const string Wait = "The pasted pictures were left alone: wait until the images are loaded, saved or copied, and try again.";
                // Where the used ones are is asked in the background, as it can be on a slow drive.
                async Task<(List<FileInfo> free, List<FileInfo> used)?> Look()
                {
                    while (!closed && !NeedsPasted)
                    {
                        var inUse = ImagesInUse();
                        var sorted = await Task.Run(() => PastedPictures.Sort(inUse));
                        if (!closed && !NeedsPasted && ImagesInUse().SetEquals(inUse)) return sorted;
                    }
                    if (!closed) statusText.Text = Wait;
                    return null;
                }

                if (!(await Look() is var (free, used))) return;
                string Pictures(int n) => FolderWindow.Count(n, "pasted picture");
                if (free.Count == 0)
                {
                    statusText.Text = used.Count == 0 ? "There are no pasted pictures to clear."
                        : $"There is nothing to clear: the grid, or an undo, uses {(used.Count == 1 ? "the only pasted picture" : $"all {used.Count:N0} pasted pictures")}.";
                    return;
                }
                string text = $"There {(free.Count + used.Count == 1 ? "is" : "are")} {Pictures(free.Count + used.Count)}, {Size(free.Concat(used))} in all." +
                    (used.Count == 0 ? "" : $" {used.Count:N0} {(used.Count == 1 ? "is" : "are")} kept, because the grid or an undo uses {(used.Count == 1 ? "it" : "them")}. {(free.Count == 1 ? "The other one takes" : "The others take")} {Size(free)}.") +
                    "\n\nA grid that isn't saved to a file may still need them, also one in another window of this app. A saved grid uses copies, so it doesn't need them." +
                    $"\n\nDelete {FolderWindow.Count(free.Count, "picture")}? This can't be undone.";
                if (Dialogs.Show(this, "Delete the pasted pictures?", text, MessageBoxButton.YesNo, MessageBoxImage.Warning, "Delete", danger: true, noText: "Keep them", noFirst: true) != MessageBoxResult.Yes)
                {
                    if (!closed) statusText.Text = "The pasted pictures were left alone.";
                    return;
                }
                // Once more: something can have come back to use while the question was open. Nothing else runs between this and the deleting.
                var asked = new HashSet<string>(free.Select(f => f.FullName), StringComparer.OrdinalIgnoreCase);
                if (!(await Look() is var (freeNow, usedNow))) return;
                int deleted = 0, failed = 0;
                long bytes = 0;
                foreach (var file in freeNow.Where(f => asked.Contains(f.FullName)))
                {
                    long size = file.Length;
                    if (PastedPictures.Delete(file))
                    {
                        deleted++;
                        bytes += size;
                    }
                    else failed++;
                }
                statusText.Text = $"Deleted {Pictures(deleted)} ({Size(bytes)})." +
                    (usedNow.Count == 0 ? "" : $" {usedNow.Count:N0} in use {(usedNow.Count == 1 ? "was" : "were")} kept.") +
                    (failed == 0 ? "" : $" {failed:N0} couldn't be deleted.");
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException)
            {
                if (!closed) statusText.Text = "The pasted pictures can't be looked through: " + ex.Message;
            }
            finally { clearingPasted = false; }
        }

        static string Size(IEnumerable<FileInfo> files) => Size(files.Sum(f => f.Length));

        static string Size(long bytes) => bytes < 1 << 20 ? $"{Math.Ceiling(bytes / 1024.0):N0} KB" : $"{bytes / 1048576.0:N1} MB";
    }
}
