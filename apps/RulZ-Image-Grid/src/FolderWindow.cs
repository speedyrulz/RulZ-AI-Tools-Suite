using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Media;

namespace RulZImageGrid
{
    /// <summary>Lines up the images of folders: their names as labels, and a file per slot.</summary>
    static class FolderGrid
    {
        /// <summary>File names label their side only when all of them are at most this long: longer ones wouldn't fit over the tiles.</summary>
        public const int LongestLabel = 24;

        public static List<MatrixGroup<string>> Groups(IEnumerable<ImageFolder> folders) => folders.Select(f =>
        {
            var g = new MatrixGroup<string>(f.Name);
            foreach (var file in f.Files) g.Add(System.IO.Path.GetFileNameWithoutExtension(file), file, System.IO.Path.GetExtension(file));
            return g;
        }).ToList();

        public static MatrixGrid<string> Arrange(IList<MatrixGroup<string>> groups, bool foldersAreRows, bool byName)
        {
            var grid = Matrix.Arrange(groups, foldersAreRows, byName);
            var names = foldersAreRows ? grid.ColLabels : grid.RowLabels;
            if (names.Any(n => n.Length > LongestLabel)) names.Clear();
            return grid;
        }
    }

    /// <summary>
    /// Asks what to do with two or more folders: line them up in rows or in columns, or just add their images. Shows what
    /// it gives as a drawing of the slots, without opening any image.
    /// </summary>
    sealed class FolderWindow : Window
    {
        internal readonly RadioButton rowsRadio, columnsRadio, addRadio, nameRadio, positionRadio;
        internal readonly TextBlock summary, warning;
        internal readonly Button okButton;
        readonly FolderPreview preview = new FolderPreview { Width = 400, Height = 240 };
        readonly FoundImages found;
        readonly List<MatrixGroup<string>> groups;
        readonly Dictionary<(bool rows, bool byName), MatrixGrid<string>> grids = new Dictionary<(bool, bool), MatrixGrid<string>>();
        readonly bool replaces;

        /// <summary>Shows the window; false when it was cancelled.</summary>
        /// <param name="replaces">There are images on the grid, which building one replaces.</param>
        /// <param name="grid">The files in their slots; null to just add the images.</param>
        public static bool Ask(Window owner, FoundImages found, bool replaces, out MatrixGrid<string> grid)
        {
            var w = new FolderWindow(owner, found, replaces);
            bool ok = w.ShowDialog() == true;
            grid = ok ? w.Chosen : null;
            return ok;
        }

        /// <summary>The grid for the choices made now; null for just adding the images.</summary>
        internal MatrixGrid<string> Chosen => addRadio.IsChecked == true ? null : GridFor(rowsRadio.IsChecked == true, nameRadio.IsChecked == true);

        FolderWindow(Window owner, FoundImages found, bool replaces)
        {
            this.found = found;
            this.replaces = replaces;
            groups = FolderGrid.Groups(found.Folders);

            Theme.Attach(this);
            Owner = owner;
            Title = "From folders";
            SizeToContent = SizeToContent.WidthAndHeight;
            ResizeMode = ResizeMode.NoResize;
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            ShowInTaskbar = false;
            ShowActivated = owner.ShowActivated; // opened without taking the focus when the app was
            MaxHeight = Theme.RoomFor(owner).Height;
            bool newLook = Theme.NewLook;

            RadioButton Radio(Panel into, string text, string tip = null)
            {
                var r = new RadioButton { Content = text, ToolTip = tip, Margin = new Thickness(0, newLook ? 0 : 4, 0, newLook ? 0 : 4) };
                r.Checked += (s, e) => { if (IsReady) Refresh(); };
                into.Children.Add(r);
                return r;
            }

            var choices = new StackPanel { Width = newLook ? 290 : 240, Margin = new Thickness(0, 0, 24, 0) };
            choices.Children.Add(Ui.Section("Arrange"));
            var how = new StackPanel(); // radio buttons in one panel switch each other off
            rowsRadio = Radio(how, "Each folder is a row");
            columnsRadio = Radio(how, "Each folder is a column");
            addRadio = Radio(how, "Just add the images");
            choices.Children.Add(how);
            choices.Children.Add(Ui.Section("Line up the images"));
            var by = new StackPanel();
            nameRadio = Radio(by, "By file name", "Images with the same name go together, whatever their extension");
            positionRadio = Radio(by, "By position", "The first image of every folder goes together, then the second, and so on, in name order");
            choices.Children.Add(by);

            var result = new StackPanel { Width = 400 };
            result.Children.Add(Ui.Section("Result"));
            AutomationProperties.SetName(preview, "Preview of the grid");
            result.Children.Add(Ui.Res(new Border { CornerRadius = new CornerRadius(6), Child = preview, ClipToBounds = true }, Border.BackgroundProperty, "Workspace"));
            summary = new TextBlock { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 10, 0, 0) };
            result.Children.Add(summary);
            warning = new TextBlock { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0), FontSize = Ui.SmallText, MinHeight = newLook ? 57 : 48 }; // room for its longest text, so the window keeps its size
            result.Children.Add(warning);

            var body = new StackPanel { Orientation = Orientation.Horizontal };
            body.Children.Add(choices);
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
                var title = new TextBlock { Text = "From folders", FontSize = 22, FontWeight = FontWeights.SemiBold };
                DockPanel.SetDock(title, Dock.Top);
                root.Children.Add(title);
            }
            // On a screen too low for all of it the choices scroll and the buttons stay in view.
            root.Children.Add(new ScrollViewer { Content = body, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Focusable = false });
            Content = root;

            bool byName = Matrix.KeysMatch(groups);
            (byName ? nameRadio : positionRadio).IsChecked = true;
            bool rows = !GridFor(true, byName).TooWide || GridFor(false, byName).TooWide;
            (rows ? rowsRadio : columnsRadio).IsChecked = true;
            Refresh();
            Loaded += (s, e) => (rows ? rowsRadio : columnsRadio).Focus();
        }

        /// <summary>Both groups have their choice: while the window is being made they don't yet.</summary>
        bool IsReady => Content != null && (rowsRadio.IsChecked == true || columnsRadio.IsChecked == true || addRadio.IsChecked == true);

        MatrixGrid<string> GridFor(bool rows, bool byName)
        {
            if (!grids.TryGetValue((rows, byName), out var g)) grids[(rows, byName)] = g = FolderGrid.Arrange(groups, rows, byName);
            return g;
        }

        internal static string Count(long n, string what) => $"{n:N0} {what}{(n == 1 ? "" : "s")}";

        void Refresh()
        {
            var grid = Chosen;
            nameRadio.IsEnabled = positionRadio.IsEnabled = grid != null;
            preview.Show(grid);
            string left = found.WithoutImages == 0 ? "" : $" {Count(found.WithoutImages, "folder")} without images {(found.WithoutImages == 1 ? "is" : "are")} left out.";
            if (grid == null)
            {
                summary.Text = $"{Count(found.Files.Count, "image")} from {Count(found.Folders.Count, "folder")}, one after another.";
                warning.Text = "";
                okButton.IsEnabled = true;
                return;
            }
            bool rows = rowsRadio.IsChecked == true, byName = nameRadio.IsChecked == true;
            summary.Text = $"{Count(found.Folders.Count, "folder")}, {Count(grid.Across, byName ? "name" : "position")}, {Count(grid.EmptySlots, "empty slot")}";
            okButton.IsEnabled = !grid.TooWide && !grid.TooBig;
            warning.SetResourceReference(TextBlock.ForegroundProperty, okButton.IsEnabled ? "Dim" : "WarnText");
            if (grid.TooBig) // said first: the other direction doesn't help
                warning.Text = $"That takes {grid.SlotCount:N0} slots, and a grid holds at most {NameParts.MostSlots:N0}. " +
                    (byName && !GridFor(rows, false).TooBig ? "Choose \"By position\" instead."
                        : found.Files.Count <= NameParts.MostSlots ? "Just add the images, or pick fewer folders." : "Pick fewer folders.");
            else if (grid.TooWide)
                warning.Text = $"That takes {grid.Columns:N0} columns, and a grid has at most {Limits.Columns}. " +
                    (GridFor(!rows, byName).TooWide ? "The other direction takes too many as well: just add the images, or pick fewer folders."
                        : rows ? "Choose \"Each folder is a column\" instead." : "Choose \"Each folder is a row\" instead.");
            else warning.Text = ((replaces ? "This replaces the images on the grid. Undo brings them back." : "") + left).Trim();
        }
    }

    /// <summary>A drawing of a grid's slots: filled ones, empty ones and the labels. Big grids show their top left part.</summary>
    sealed class FolderPreview : FrameworkElement
    {
        const int MostColumns = 10, MostRows = 8;
        MatrixGrid<string> grid;

        public void Show(MatrixGrid<string> grid)
        {
            this.grid = grid;
            InvalidateVisual();
        }

        protected override void OnRender(DrawingContext dc)
        {
            if (grid?.Slots == null || grid.Columns == 0 || grid.Rows == 0) return;
            const double edge = 12, gap = 4;
            var look = Theme.Current;
            Brush text = Ui.Frozen(look.Text), dim = Ui.Frozen(look.Dim), full = Ui.Frozen(look.BorderStrong);
            var dash = new Pen(dim, 1) { DashStyle = new DashStyle(new double[] { 3, 3 }, 0) };
            dash.Freeze();
            double ppd = VisualTreeHelper.GetDpi(this).PixelsPerDip, size = Ui.SmallText, line = Math.Ceiling(TextMetrics.LineHeight(size, false));

            int cols = Math.Min(grid.Columns, MostColumns), rows = Math.Min(grid.Rows, MostRows);
            double x0 = edge + (grid.RowLabels.Count > 0 ? 104 : 0), y0 = edge + (grid.ColLabels.Count > 0 ? line + 4 : 0);
            double w = Math.Min(80, (ActualWidth - edge - x0 - (grid.Columns > cols ? 20 : 0)) / cols);
            double h = Math.Min(56, (ActualHeight - edge - y0 - (grid.Rows > rows ? line : 0)) / rows);
            if (w <= gap || h <= gap) return;

            for (int c = 0; c < Math.Min(cols, grid.ColLabels.Count); c++)
                dc.DrawText(TextMetrics.Line(grid.ColLabels[c], size, false, text, w - gap, TextAlignment.Center, ppd), new Point(x0 + c * w, edge));
            for (int r = 0; r < Math.Min(rows, grid.RowLabels.Count); r++)
                dc.DrawText(TextMetrics.Line(grid.RowLabels[r], size, false, text, 96, TextAlignment.Right, ppd), new Point(edge, y0 + r * h + (h - gap - line) / 2));
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                {
                    var slot = new Rect(x0 + c * w, y0 + r * h, w - gap, h - gap);
                    if (grid.Slots[r * grid.Columns + c] != null) dc.DrawRoundedRectangle(full, null, slot, 2, 2);
                    else dc.DrawRoundedRectangle(null, dash, new Rect(slot.X + 0.5, slot.Y + 0.5, slot.Width - 1, slot.Height - 1), 2, 2);
                }
            if (grid.Columns > cols) dc.DrawText(TextMetrics.Make("…", size, false, dim, ppd), new Point(x0 + cols * w + 4, y0 + (rows * h - line) / 2));
            if (grid.Rows > rows) dc.DrawText(TextMetrics.Make("…", size, false, dim, ppd), new Point(x0 + (cols * w - gap) / 2, y0 + rows * h));
        }
    }
}
