using System;
using System.Collections.Generic;
using System.Linq;

namespace RulZImageGrid
{
    /// <summary>What applying the settings that were read would do to a grid.</summary>
    sealed class SettingsResult
    {
        /// <summary>The new text for each slot; null where the text stays as it is.</summary>
        public string[] Texts;
        /// <summary>The new label for each column and row; null where it stays. The whole list is null when no label changes.</summary>
        public string[] ColLabels, RowLabels;
    }

    /// <summary>The settings that were read of a grid's images, in their slots: which there are, which differ, and which can be labels.</summary>
    sealed class SettingsPlan
    {
        public const string Between = " · ";

        readonly bool[] filled;
        readonly GenerationSettings[] slots; // null: an empty slot, or an image without any
        readonly int columns, rows;

        /// <param name="filled">For each slot, whether there is an image in it.</param>
        /// <param name="slots">For each slot, the settings of its image; null for none.</param>
        public SettingsPlan(IEnumerable<bool> filled, IEnumerable<GenerationSettings> slots, int columns)
        {
            this.filled = filled.ToArray();
            this.slots = slots.ToArray();
            this.columns = Math.Max(1, columns);
            rows = (this.slots.Length + this.columns - 1) / this.columns;
        }

        public int Images => filled.Count(f => f);
        public int WithSettings => slots.Count(s => s != null);

        /// <summary>How many images have this setting.</summary>
        public int Count(Setting s) => slots.Count(g => g?[s] != null);

        /// <summary>The ones to start with: those that differ between the images or, when none does, all there are.</summary>
        public List<Setting> Start()
        {
            var differ = GenerationSettings.All.Where(s => slots.Select(g => g?[s]).Where(v => v != null).Distinct().Skip(1).Any()).ToList();
            return differ.Count > 0 ? differ : GenerationSettings.All.Where(s => Count(s) > 0).ToList();
        }

        /// <summary>
        /// The settings that can be labels: the same, and known, for every image of a column, and not the same in all
        /// columns. The rows get what the columns don't. Empty slots say nothing.
        /// </summary>
        public (List<Setting> columns, List<Setting> rows) Labels(IEnumerable<Setting> ticked)
        {
            var across = new List<Setting>();
            var down = new List<Setting>();
            foreach (var s in ticked.OrderBy(s => s))
                if (OnePer(s, i => i % columns)) across.Add(s);
                else if (OnePer(s, i => i / columns)) down.Add(s);
            return (across, down);
        }

        bool OnePer(Setting s, Func<int, int> group)
        {
            var values = new Dictionary<int, string>();
            for (int i = 0; i < slots.Length; i++)
            {
                if (!filled[i]) continue;
                string value = slots[i]?[s];
                if (value == null) return false;
                if (!values.TryGetValue(group(i), out string other)) values[group(i)] = value;
                else if (other != value) return false;
            }
            return values.Values.Distinct().Skip(1).Any();
        }

        /// <summary>The slot whose text is the example: the selected one, or else the first, that has settings.</summary>
        public int Example(int selected) =>
            selected >= 0 && selected < slots.Length && slots[selected] != null ? selected : Array.FindIndex(slots, s => s != null);

        /// <param name="labels">Settings that can be labels become labels, and are left out of the texts.</param>
        public SettingsResult Apply(ICollection<Setting> ticked, bool labels)
        {
            var (across, down) = labels ? Labels(ticked) : (new List<Setting>(), new List<Setting>());
            var inText = GenerationSettings.All.Where(s => ticked.Contains(s) && !across.Contains(s) && !down.Contains(s)).ToList();
            var result = new SettingsResult { Texts = new string[slots.Length] };
            if (across.Count > 0) result.ColLabels = new string[columns];
            if (down.Count > 0) result.RowLabels = new string[rows];
            for (int i = 0; i < slots.Length; i++)
            {
                var g = slots[i];
                if (g == null) continue;
                // Nothing left to write (all of it is in the labels) is no reason to take away the text that is there.
                string text = string.Join(Between, inText.Where(s => g[s] != null).Select(s => GenerationSettings.InText(s, g[s])));
                if (text.Length > 0) result.Texts[i] = text;
                if (across.Count > 0) result.ColLabels[i % columns] = string.Join(Between, across.Select(s => GenerationSettings.InLabel(s, g[s])));
                if (down.Count > 0) result.RowLabels[i / columns] = string.Join(Between, down.Select(s => GenerationSettings.InLabel(s, g[s])));
            }
            return result;
        }
    }
}
