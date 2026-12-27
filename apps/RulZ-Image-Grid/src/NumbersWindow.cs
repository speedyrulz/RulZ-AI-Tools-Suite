using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;

namespace RulZImageGrid
{
    /// <summary>
    /// Asks which part of the file names goes across and which go down, with the same drawing of the slots as From folders.
    /// </summary>
    sealed class NumbersWindow : Window
    {
        /// <summary>One per part, then "Nothing (one column)".</summary>
        internal readonly List<RadioButton> acrossRadios = new List<RadioButton>();
        /// <summary>One per part; the one of the part that goes across is hidden.</summary>
        internal readonly List<CheckBox> downChecks = new List<CheckBox>();
        internal readonly TextBlock summary, warning;
        internal readonly Button okButton;
        readonly FolderPreview preview = new FolderPreview { Width = 400, Height = 240 };
        readonly NameParts parts;
        int across;

        /// <summary>The arrangement for the choices made now.</summary>
        internal NameArrangement Chosen { get; private set; }

        /// <summary>Shows the window; false when it was cancelled.</summary>
        public static bool Ask(Window owner, NameParts parts, out NameArrangement chosen)
        {
            var w = new NumbersWindow(owner, parts);
            bool ok = w.ShowDialog() == true;
            chosen = ok ? w.Chosen : null;
            return ok;
        }

        NumbersWindow(Window owner, NameParts parts)
        {
            this.parts = parts;
            across = parts.StartAcross;

            Theme.Attach(this);
            Owner = owner;
            Title = "By numbers in the names";
            SizeToContent = SizeToContent.WidthAndHeight;
            ResizeMode = ResizeMode.NoResize;
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            ShowInTaskbar = false;
            ShowActivated = owner.ShowActivated; // opened without taking the focus when the app was
            MaxHeight = Theme.RoomFor(owner).Height;
            bool newLook = Theme.NewLook;
            var gap = new Thickness(0, newLook ? 0 : 4, 0, newLook ? 0 : 4);

            var choices = new StackPanel { Width = newLook ? 290 : 240, Margin = new Thickness(0, 0, 24, 0) };
            choices.Children.Add(Ui.Section("Across"));
            var columns = new StackPanel(); // radio buttons in one panel switch each other off
            foreach (var name in parts.Parts.Select(p => p.Name).Concat(new[] { "Nothing (one column)" }))
            {
                var r = new RadioButton { Content = name, Margin = gap };
                acrossRadios.Add(r);
                columns.Children.Add(r);
            }
            choices.Children.Add(columns);
            choices.Children.Add(Ui.Section("Down"));
            foreach (var part in parts.Parts)
            {
                var c = new CheckBox { Content = part.Name, Margin = gap, IsChecked = true };
                downChecks.Add(c);
                choices.Children.Add(c);
            }

            var result = new StackPanel { Width = 400 };
            result.Children.Add(Ui.Section("Result"));
            AutomationProperties.SetName(preview, "Preview of the grid");
            result.Children.Add(Ui.Res(new Border { CornerRadius = new CornerRadius(6), Child = preview, ClipToBounds = true }, Border.BackgroundProperty, "Workspace"));
            summary = new TextBlock { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 10, 0, 0) };
            result.Children.Add(summary);
            warning = new TextBlock { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0), FontSize = Ui.SmallText, MinHeight = newLook ? 57 : 48 }; // room for its longest text, so the window keeps its size
            result.Children.Add(warning);

            var body = new StackPanel { Orientation = Orientation.Horizontal };
            // With many parts, or on a low screen, the choices scroll: the result and the buttons stay in view.
            body.Children.Add(new ScrollViewer { Content = choices, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Focusable = false });
            body.Children.Add(result);

            var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0) };
            okButton = Ui.Button("OK", (s, e) => DialogResult = true, true);
            okButton.IsDefault = true;
            var cancel = Ui.Button("Cancel", (s, e) => DialogResult = false);
            cancel.IsCancel = true;
            cancel.Margin = new Thickness(0);
            buttons.Children.Add(okButton);
            buttons.Children.Add(cancel);

            var root = new DockPanel { Margin = new Thickness(newLook ? 24 : 16, newLook ? 20 : 4, newLook ? 24 : 16, newLook ? 24 : 16) };
            DockPanel.SetDock(buttons, Dock.Bottom);
            root.Children.Add(buttons);
            if (newLook)
            {
                var title = new TextBlock { Text = "By numbers in the names", FontSize = 22, FontWeight = FontWeights.SemiBold };
                DockPanel.SetDock(title, Dock.Top);
                root.Children.Add(title);
            }
            root.Children.Add(body);
            Content = root;

            var first = acrossRadios[across < 0 ? acrossRadios.Count - 1 : across];
            first.IsChecked = true;
            if (across >= 0)
            {
                downChecks[across].IsChecked = false;
                downChecks[across].Visibility = Visibility.Collapsed;
            }
            for (int i = 0; i < acrossRadios.Count; i++)
            {
                int picked = i < parts.Parts.Count ? i : -1;
                acrossRadios[i].Checked += (s, e) => PutAcross(picked);
            }
            foreach (var c in downChecks)
            {
                c.Checked += (s, e) => Refresh();
                c.Unchecked += (s, e) => Refresh();
            }
            Refresh();
            Loaded += (s, e) => first.Focus();
        }

        /// <summary>Another part goes across: the one that did goes down.</summary>
        void PutAcross(int part)
        {
            int was = across;
            across = part;
            if (was >= 0)
            {
                downChecks[was].Visibility = Visibility.Visible;
                downChecks[was].IsChecked = true;
            }
            if (part >= 0)
            {
                downChecks[part].Visibility = Visibility.Collapsed;
                downChecks[part].IsChecked = false;
            }
            Refresh();
        }

        void Refresh()
        {
            var a = Chosen = parts.Arrange(across, Enumerable.Range(0, downChecks.Count).Where(i => i != across && downChecks[i].IsChecked == true).ToList());
            preview.Show(a.Slots == null ? null : new MatrixGrid<string>
            {
                Columns = a.Columns,
                Rows = a.Rows,
                Slots = a.Slots.Select(i => i < 0 ? null : "").ToArray(),
                EmptySlots = a.Empty,
                ColLabels = a.ColLabels,
                RowLabels = a.RowLabels,
            });
            string columns = across < 0 ? "1 column" : parts.Parts[across].Counted(a.Columns);
            summary.Text = $"{columns} × {FolderWindow.Count(a.Rows, "row")}, {FolderWindow.Count(a.Empty, "empty slot")}";
            okButton.IsEnabled = a.CanApply;
            warning.SetResourceReference(TextBlock.ForegroundProperty, a.CanApply ? "Dim" : "WarnText");
            if (a.TooWide)
                warning.Text = $"That takes {a.Columns:N0} columns, and a grid has at most {Limits.Columns}. Put another part across, or nothing.";
            else if (a.TooBig)
                warning.Text = $"That takes {a.SlotCount:N0} slots, and a grid holds at most {NameParts.MostSlots:N0}. Put another part across.";
            else if (a.Tick != null)
                warning.Text = $"Tick {a.Tick.Name} as well: without it, different images would land in the same slot.";
            else
            {
                string Go(int n, string why) => n == 0 ? "" : $"{FolderWindow.Count(n, "image")} {why} in rows at the end. ";
                warning.Text = (Go(a.Same, a.Same == 1 ? "has the same parts as another and goes" : "have the same parts as others and go")
                    + Go(a.Misfits, a.Misfits == 1 ? "has a name that doesn't fit and goes" : "have names that don't fit and go")).Trim();
            }
        }
    }
}
