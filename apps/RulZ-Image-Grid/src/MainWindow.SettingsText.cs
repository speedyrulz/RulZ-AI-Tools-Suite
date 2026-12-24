using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Interop;

namespace RulZImageGrid
{
    // Arrange > Text from generation settings: reads how the images were made, and writes it under them.
    public partial class MainWindow
    {
        const string GridChanged = "The grid changed meanwhile. Try again.";

        /// <summary>The <see cref="loadGeneration"/> whose images are being read; -1 when none are. After Clear All a new reading needn't wait for the old one.</summary>
        int readingSettings = -1;

        internal async void TextFromSettings()
        {
            if (ImageCount == 0 || readingSettings == loadGeneration) return;
            int generation = readingSettings = loadGeneration;
            bool Stopped() => closed || generation != Volatile.Read(ref loadGeneration);
            try
            {
                var atOpen = cells.ToArray();
                var found = new GenerationSettings[atOpen.Length];
                LoadingStarted();
                try
                {
                    statusText.Text = "Reading the settings…";
                    await ImageLoader.OnWorkers(atOpen.Length, i =>
                    {
                        // One on a share the user said no to isn't looked at, and the file beside it is on that share too.
                        if (!atOpen[i].IsEmpty && !atOpen[i].Image.Refused) found[i] = GenerationSettings.Of(atOpen[i].Image.Path);
                    }, Stopped);
                }
                finally { LoadingEnded(); }
                if (Stopped()) return; // closed or cleared: what was done instead has its own message
                // Another window was opened meanwhile: this one comes after it, not on top of it.
                while (ComponentDispatcher.IsThreadModal)
                {
                    await Task.Delay(200);
                    if (Stopped()) return;
                }
                if (!cells.SequenceEqual(atOpen))
                {
                    statusText.Text = GridChanged;
                    return;
                }
                if (found.All(g => g == null))
                {
                    statusText.Text = "None of these images has settings that can be read.";
                    return;
                }
                statusText.Text = "Choose which settings to show.";
                int columns = S.Columns;
                bool ok = SettingsTextWindow.Ask(this, new SettingsPlan(atOpen.Select(c => !c.IsEmpty), found, columns), selected, out var chosen);
                if (Stopped()) return;
                if (!ok) statusText.Text = "The texts were not changed.";
                // Images that were still loading may have arrived while the window was open: the labels are for the old places.
                else if (!cells.SequenceEqual(atOpen) || S.Columns != columns) statusText.Text = GridChanged;
                else ApplySettingsText(chosen);
            }
            finally { if (readingSettings == generation) readingSettings = -1; }
        }

        /// <summary>Puts the chosen texts and labels on the grid, as one undo step.</summary>
        void ApplySettingsText(SettingsResult chosen)
        {
            var now = cells.Select((c, i) => chosen.Texts[i] == null ? c : c.WithText(OwnText(c.Image, chosen.Texts[i]))).ToList();
            int texts = chosen.Texts.Count(t => t != null);
            var colLabels = WithLabels(S.ColLabels, chosen.ColLabels);
            var rowLabels = WithLabels(S.RowLabels, chosen.RowLabels);
            var before = Snapshot();
            cells.Clear();
            cells.AddRange(now);
            S.ColLabels = colLabels;
            S.RowLabels = rowLabels;
            // What was just asked for has to be seen.
            if (texts > 0) S.ShowCaptions = true;
            if (chosen.ColLabels != null) S.ShowColLabels = true;
            if (chosen.RowLabels != null) S.ShowRowLabels = true;
            if (chosen.ColLabels != null || chosen.RowLabels != null)
            {
                S.KeepPlaces = true; // else removing or moving an image would put others under a label that isn't theirs
                Tidy();
            }
            if (Snapshot().SameAs(before))
            {
                statusText.Text = "The grid shows these settings already.";
                return;
            }
            Record("text from settings");
            ShowSettings();
            Rebuild();
            string labels = chosen.ColLabels != null && chosen.RowLabels != null ? "in the column and row labels"
                : chosen.ColLabels != null ? "in the column labels" : chosen.RowLabels != null ? "in the row labels" : null;
            string under = texts > 0 ? "under " + FolderWindow.Count(texts, "image") : null;
            int kept = ImageCount - texts;
            statusText.Text = $"Put the settings {string.Join(" and ", new[] { under, labels }.Where(t => t != null))}."
                + (kept == 0 ? "" : $" {FolderWindow.Count(kept, "image")} kept {(kept == 1 ? "its" : "their")} text.");
        }

        /// <summary>The labels with the new ones put in; the others, also those past the grid's end, stay.</summary>
        static List<string> WithLabels(List<string> labels, string[] changed)
        {
            var list = new List<string>(labels);
            for (int i = 0; i < (changed?.Length ?? 0); i++)
            {
                if (changed[i] == null) continue;
                while (list.Count <= i) list.Add("");
                list[i] = changed[i];
            }
            return list;
        }
    }
}
