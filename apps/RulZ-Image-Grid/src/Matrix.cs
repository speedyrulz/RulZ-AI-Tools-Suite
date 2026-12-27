using System;
using System.Collections.Generic;
using System.Linq;

namespace RulZImageGrid
{
    /// <summary>One row (or column) of a grid to be: its name, and its items with the key each is lined up by.</summary>
    public sealed class MatrixGroup<T> where T : class
    {
        internal struct Entry { public string Key, Variant; public T Item; }

        public readonly string Name;
        internal readonly List<Entry> Entries = new List<Entry>();

        public MatrixGroup(string name) { Name = name; }

        /// <param name="key">What the item is lined up by; upper and lower case are the same.</param>
        /// <param name="variant">Tells two items of a group with the same key apart (a file's extension). It counts only for a key that some group has twice.</param>
        public MatrixGroup<T> Add(string key, T item, string variant = "")
        {
            Entries.Add(new Entry { Key = key, Variant = variant, Item = item });
            return this;
        }
    }

    /// <summary>Items in their slots, row by row, with the labels of both sides.</summary>
    public sealed class MatrixGrid<T> where T : class
    {
        public int Columns, Rows;
        public T[] Slots;                         // Columns x Rows of them; null is an empty slot. No array at all when TooBig
        public List<string> ColLabels, RowLabels; // no lines at all on a side that has no names
        public int Across;                        // how many keys (or positions) the groups are lined up by
        public long EmptySlots;
        public long SlotCount => (long)Columns * Rows;
        /// <summary>More columns than a grid can have: the other direction may fit.</summary>
        public bool TooWide => Columns > Limits.Columns;
        /// <summary>More slots than a grid file can hold. The other direction takes as many.</summary>
        public bool TooBig => SlotCount > NameParts.MostSlots;
    }

    /// <summary>
    /// Lines up groups of items in a grid: each group is a row or a column, and items with the same key share the other
    /// side. An item that a group doesn't have leaves an empty slot. Knows nothing of files or windows.
    /// </summary>
    public static class Matrix
    {
        /// <param name="byKey">True lines items up by their key; false by their place in the group's natural key order.</param>
        public static MatrixGrid<T> Arrange<T>(IList<MatrixGroup<T>> groups, bool groupsAreRows, bool byKey) where T : class
        {
            var labels = new List<string>();
            var placed = new List<(int group, int line, T item)>();
            int across = 0;
            if (byKey)
            {
                var lines = Lines(groups);
                across = lines.Count;
                for (int n = 0; n < lines.Count; n++)
                {
                    labels.Add(lines[n].Label);
                    foreach (var (group, item) in lines[n].Items) placed.Add((group, n, item));
                }
            }
            else
                for (int g = 0; g < groups.Count; g++)
                {
                    int n = 0;
                    foreach (var e in groups[g].Entries.OrderBy(e => e.Key, KeyOrder).ThenBy(e => e.Variant, KeyOrder)) placed.Add((g, n++, e.Item));
                    across = Math.Max(across, n);
                }

            var names = groups.Select(g => g.Name).ToList();
            var grid = new MatrixGrid<T>
            {
                Columns = groupsAreRows ? across : groups.Count,
                Rows = groupsAreRows ? groups.Count : across,
                ColLabels = groupsAreRows ? labels : names,
                RowLabels = groupsAreRows ? names : labels,
                Across = across,
                EmptySlots = (long)groups.Count * across - placed.Count,
            };
            if (grid.TooBig) return grid; // it can't be used, and its slots could take a lot of memory
            grid.Slots = new T[grid.SlotCount];
            foreach (var (group, line, item) in placed)
                grid.Slots[groupsAreRows ? group * across + line : line * groups.Count + group] = item;
            return grid;
        }

        /// <summary>True when at least half of all keys are found in two groups or more, so lining up by key makes sense.</summary>
        public static bool KeysMatch<T>(IList<MatrixGroup<T>> groups) where T : class
        {
            var lines = Lines(groups);
            return lines.Count > 0 && lines.Count(l => l.Items.Count > 1) * 2 >= lines.Count;
        }

        sealed class Line<T>
        {
            public string Key, Variant, Label;
            public int Number; // the same key and variant again in one group
            public readonly List<(int group, T item)> Items = new List<(int, T)>();
        }

        /// <summary>The distinct keys in natural order, each with the items that have it: at most one per group.</summary>
        static List<Line<T>> Lines<T>(IList<MatrixGroup<T>> groups) where T : class
        {
            var same = StringComparer.OrdinalIgnoreCase;
            // Keys that a group has twice are told apart by their variant, in every group.
            var twice = new HashSet<string>(groups.SelectMany(g => g.Entries.GroupBy(e => e.Key, same).Where(k => k.Count() > 1).Select(k => k.Key)), same);
            var lines = new Dictionary<string, Line<T>>(same);
            for (int g = 0; g < groups.Count; g++)
            {
                var seen = new Dictionary<string, int>(same);
                foreach (var e in groups[g].Entries)
                {
                    string variant = twice.Contains(e.Key) ? e.Variant : "", id = e.Key + "\0" + variant;
                    seen.TryGetValue(id, out int number);
                    seen[id] = number + 1;
                    id += "\0" + number;
                    if (!lines.TryGetValue(id, out var line))
                        lines[id] = line = new Line<T> { Key = e.Key, Variant = variant, Label = e.Key + variant, Number = number };
                    line.Items.Add((g, e.Item));
                }
            }
            return lines.Values.OrderBy(l => l.Key, KeyOrder).ThenBy(l => l.Variant, KeyOrder).ThenBy(l => l.Number).ToList();
        }

        static readonly NaturalComparer Natural = new NaturalComparer();

        /// <summary>Natural order, and never "equal" for keys that differ.</summary>
        static readonly IComparer<string> KeyOrder = Comparer<string>.Create((a, b) =>
        {
            int order = Natural.Compare(a, b);
            return order != 0 ? order : StringComparer.OrdinalIgnoreCase.Compare(a, b);
        });
    }
}
