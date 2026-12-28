using System;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;

namespace RulZImageGrid
{
    /// <summary>
    /// The old look (1.4.0): the toolbar, the settings panel at the left and the status bar, moved here unchanged from
    /// MainWindow, plus the Try the new UI button. Deleted with the rest of src/OldUi once the new look has replaced it.
    /// </summary>
    sealed class OldLayout : UiLayout
    {
        readonly Image logoImage = new Image { Height = 22, Margin = new Thickness(2, 0, 10, 0), VerticalAlignment = VerticalAlignment.Center };
        readonly Image hintLogo = new Image { Height = 40, Opacity = 0.9, Margin = new Thickness(0, 0, 0, 18), HorizontalAlignment = HorizontalAlignment.Center };
        readonly TextBlock infoText = Ui.Dim(new TextBlock { TextWrapping = TextWrapping.Wrap, LineHeight = 20 });
        CheckBox lightCheck;
        Button gridButton, arrangeButton, addButton, removeButton;
        FrameworkElement emptyHint;

        public OldLayout(MainWindow w) : base(w) { }

        public override FrameworkElement EmptyHint => emptyHint;

        public override FrameworkElement Build()
        {
            var root = new DockPanel();

            // ── toolbar ──
            var toolbar = new DockPanel { Margin = new Thickness(12, 8, 12, 8), LastChildFill = false };
            var left = new StackPanel { Orientation = Orientation.Horizontal };
            logoImage.Source = Theme.LoadLogo(Theme.Current);
            RenderOptions.SetBitmapScalingMode(logoImage, BitmapScalingMode.HighQuality);
            left.Children.Add(logoImage);
            var appName = Ui.Dim(new TextBlock
            {
                Text = "I M A G E   G R I D",
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                VerticalAlignment = VerticalAlignment.Center,
            });
            left.Children.Add(appName);
            left.Children.Add(Ui.Divider());
            addButton = Ui.Button("Add Images…", (s, e) => W.BrowseForImages(), true);
            left.Children.Add(addButton);
            removeButton = Ui.Button("Remove", (s, e) =>
            {
                W.RemoveSelected();
                if (!removeButton.IsEnabled) addButton.Focus(); // the grid is empty now: the focus would be lost with this button
            });
            ToolTipService.SetShowOnDisabled(removeButton, true);
            left.Children.Add(removeButton);
            left.Children.Add(Ui.Button("Clear All", (s, e) => W.ClearAll()));
            arrangeButton = Ui.Button("Arrange ▾", (s, e) => W.ShowArrangeMenu(arrangeButton));
            arrangeButton.MinWidth = 0;
            arrangeButton.ToolTip = "Make a grid from folders, swap rows and columns, line up by the names, write the generation settings under the images, or sort";
            AutomationProperties.SetName(arrangeButton, "Arrange");
            left.Children.Add(arrangeButton);
            gridButton = Ui.Button("Grid ▾", (s, e) => W.ShowGridMenu(gridButton));
            gridButton.MinWidth = 0;
            gridButton.ToolTip = "Undo and redo, copy and paste, save the grid and open it again";
            AutomationProperties.SetName(gridButton, "Grid");
            left.Children.Add(gridButton);
            left.Children.Add(Ui.Divider());
            left.Children.Add(Ui.Button("Export Image…", (s, e) => W.ShowExport(), true));
            toolbar.Children.Add(left);

            var right = new StackPanel { Orientation = Orientation.Horizontal };
            right.Children.Add(new TextBlock { Text = "Zoom", VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(10, 0, 8, 0) });
            right.Children.Add(W.zoomSlider);
            right.Children.Add(new Border { Width = 8 });
            right.Children.Add(W.zoomText);
            var fit = Ui.Button("Fit", (s, e) => W.FitNow());
            var actual = Ui.Button("100%", (s, e) => W.ZoomActualSize());
            fit.MinWidth = actual.MinWidth = 48; // as wide as their words: the toolbar is full at the window's default width
            right.Children.Add(fit);
            right.Children.Add(actual);
            right.Children.Add(Ui.Divider());
            lightCheck = MainWindow.Check("Light mode", Theme.IsLight, W.SetLightMode);
            lightCheck.ToolTip = "Switch between the dark and light look";
            right.Children.Add(lightCheck);
            DockPanel.SetDock(right, Dock.Right);
            toolbar.Children.Add(right);
            var toolbarBar = Ui.Res(new Border { BorderThickness = new Thickness(0, 0, 0, 1), Child = toolbar }, Border.BackgroundProperty, "Panel");
            toolbarBar.SetResourceReference(Border.BorderBrushProperty, "Border");
            // Where the buttons still don't all fit, the app's name makes room: the title bar says it too. Where that isn't
            // enough, the zoom and Light mode go to a second row. Only for a new width: the row changes the height.
            double nameWidth = 0;
            toolbarBar.SizeChanged += (s, e) =>
            {
                if (!e.WidthChanged) return;
                if (appName.Visibility == Visibility.Visible) nameWidth = appName.DesiredSize.Width;
                double rest = 0;
                foreach (UIElement c in left.Children) if (c != appName) rest += c.DesiredSize.Width;
                foreach (UIElement c in right.Children) rest += c.DesiredSize.Width;
                double room = toolbarBar.ActualWidth - toolbar.Margin.Left - toolbar.Margin.Right;
                appName.Visibility = rest + nameWidth <= room ? Visibility.Visible : Visibility.Collapsed;
                bool twoRows = rest > room;
                DockPanel.SetDock(left, twoRows ? Dock.Top : Dock.Left);
                right.Margin = new Thickness(0, twoRows ? 8 : 0, 0, 0);
            };
            DockPanel.SetDock(toolbarBar, Dock.Top);
            root.Children.Add(toolbarBar);

            // ── status bar ──
            W.statusText.Margin = new Thickness(12, 5, 12, 5);
            W.statusText.FontSize = 14;
            // The new look is a preview until it becomes the default (2.0.0). Its button sits at the right end of the
            // status bar: the toolbar has no room left at the window's default width.
            var tryNew = Ui.Button("Try the new UI", (s, e) => W.SwitchLook(true));
            tryNew.Tag = "small";
            tryNew.MinHeight = 26;
            tryNew.Padding = new Thickness(12, 0, 12, 0);
            tryNew.Margin = new Thickness(0, 3, 8, 3);
            tryNew.ToolTip = "Open the new look of RulZ Image Grid (a preview). You can come back to this one from its settings.";
            var statusRow = new DockPanel();
            DockPanel.SetDock(tryNew, Dock.Right);
            statusRow.Children.Add(tryNew);
            statusRow.Children.Add(W.statusText);
            var status = Ui.Res(new Border { BorderThickness = new Thickness(0, 1, 0, 0), Child = statusRow }, Border.BackgroundProperty, "Panel");
            status.SetResourceReference(Border.BorderBrushProperty, "Border");
            DockPanel.SetDock(status, Dock.Bottom);
            root.Children.Add(status);

            // ── settings panel ──
            var side = new Border
            {
                Width = 296,
                BorderThickness = new Thickness(0, 0, 1, 0),
                Child = new ScrollViewer
                {
                    VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                    Content = BuildSettingsPanel(),
                },
            };
            side.SetResourceReference(Border.BackgroundProperty, "Panel");
            side.SetResourceReference(Border.BorderBrushProperty, "Border");
            DockPanel.SetDock(side, Dock.Left);
            root.Children.Add(side);

            // A dashed drop zone with the logo, shown until images are added.
            var dash = new Rectangle { StrokeThickness = 2, StrokeDashArray = new DoubleCollection { 4, 3 }, RadiusX = 12, RadiusY = 12 };
            dash.SetResourceReference(Shape.StrokeProperty, "Border");
            var hintStack = new StackPanel { Margin = new Thickness(64, 40, 64, 40), HorizontalAlignment = HorizontalAlignment.Center };
            RenderOptions.SetBitmapScalingMode(hintLogo, BitmapScalingMode.HighQuality);
            hintLogo.Source = logoImage.Source;
            hintStack.Children.Add(hintLogo);
            hintStack.Children.Add(new TextBlock { Text = "Drop images here", FontSize = 22, FontWeight = FontWeights.SemiBold, HorizontalAlignment = HorizontalAlignment.Center });
            hintStack.Children.Add(Ui.Dim(new TextBlock { Text = "or click  Add Images…", FontSize = 15, Margin = new Thickness(0, 4, 0, 0), HorizontalAlignment = HorizontalAlignment.Center }));
            var hintGrid = new Grid
            {
                IsHitTestVisible = false,
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center,
            };
            hintGrid.Children.Add(dash);
            hintGrid.Children.Add(hintStack);
            emptyHint = hintGrid;
            var center = new Grid();
            center.Children.Add(W.scroller);
            center.Children.Add(emptyHint);
            root.Children.Add(center);
            return root;
        }

        UIElement BuildSettingsPanel()
        {
            var p = new StackPanel { Margin = new Thickness(16, 0, 16, 16) };

            p.Children.Add(Ui.Section("Grid"));
            p.Children.Add(Ui.Row("Columns", W.columnsBox));
            AutomationProperties.SetName(W.columnsBox.Box, "Columns");
            p.Children.Add(W.keepCheck);
            p.Children.Add(Ui.Row("Padding (px)", W.paddingBox));
            AutomationProperties.SetName(W.paddingBox.Box, "Padding (px)");
            p.Children.Add(Ui.Row("Background", W.bgCombo));
            AutomationProperties.SetName(W.bgCombo, "Background");
            p.Children.Add(Ui.Row("Text color", W.textColorCombo));
            AutomationProperties.SetName(W.textColorCombo, "Text color");
            p.Children.Add(W.upscaleCheck);
            p.Children.Add(Ui.Row("Row height", W.rowHeightCombo));
            AutomationProperties.SetName(W.rowHeightCombo, "Row height");
            W.rowHeightCombo.ToolTip = "Fit each row removes the empty space above wide images.";
            p.Children.Add(Ui.Row("Crop to shape", W.cropCombo));
            AutomationProperties.SetName(W.cropCombo, "Crop to shape");
            W.cropCombo.ToolTip = "Shows the middle of each image in this shape. The files are not changed.";
            p.Children.Add(Ui.Row("Detail", W.detailCombo));
            AutomationProperties.SetName(W.detailCombo, "Detail");
            p.Children.Add(W.detailOutlineCheck);
            W.clearDetailButton.HorizontalAlignment = HorizontalAlignment.Left;
            W.clearDetailButton.Margin = new Thickness(0, 4, 0, 0);
            p.Children.Add(W.clearDetailButton);
            p.Children.Add(Ui.Dim(new TextBlock { Text = MainWindow.DetailHint, FontSize = 12, Margin = new Thickness(0, 6, 0, 0), TextWrapping = TextWrapping.Wrap }));

            p.Children.Add(Ui.Section("File names"));
            p.Children.Add(W.captionsCheck);
            p.Children.Add(Ui.Row("File name size (px)", W.captionFontBox));
            AutomationProperties.SetName(W.captionFontBox.Box, "File name size (px)");
            p.Children.Add(Ui.Row("Lines of text", W.captionLinesBox));
            AutomationProperties.SetName(W.captionLinesBox.Box, "Lines of text");
            W.captionLinesBox.ToolTip = "Longer text wraps onto up to this many lines, then ends in \"…\".";

            p.Children.Add(Ui.Section("Row & column labels"));
            p.Children.Add(W.colLabelsCheck);
            p.Children.Add(W.rowLabelsCheck);
            p.Children.Add(Ui.Row("Label size (px)", W.labelFontBox));
            AutomationProperties.SetName(W.labelFontBox.Box, "Label size (px)");

            p.Children.Add(new TextBlock { Text = "Column labels (one per line, left → right)", Margin = new Thickness(0, 8, 0, 3) });
            AutomationProperties.SetName(W.colLabelsBox, "Column labels");
            p.Children.Add(W.colLabelsBox);
            p.Children.Add(new TextBlock { Text = "Row labels (one per line, top → bottom)", Margin = new Thickness(0, 8, 0, 3) });
            AutomationProperties.SetName(W.rowLabelsBox, "Row labels");
            p.Children.Add(W.rowLabelsBox);
            p.Children.Add(Ui.Dim(new TextBlock
            {
                Text = "Tip: double-click a label or a file name on the grid to edit it. Labels left empty take no space in the saved image.",
                FontSize = 12,
                Margin = new Thickness(0, 4, 0, 0),
                TextWrapping = TextWrapping.Wrap,
            }));

            var auto = Ui.Button("Auto-size text & padding", (s, e) => W.AutoSizeNow());
            auto.Margin = new Thickness(0, 14, 0, 0);
            p.Children.Add(auto);

            p.Children.Add(Ui.Section("Output"));
            p.Children.Add(infoText);

            p.Children.Add(Ui.Section("Pasted pictures"));
            var clear = Ui.Button("Clear pasted pictures…", (s, e) => W.ClearPastedPictures());
            clear.ToolTip = "A picture you paste is kept as a file in the app's own folder. Saving the grid copies it to a folder beside the grid file, and saving under another name later keeps using that folder.";
            p.Children.Add(clear);
            return p;
        }

        public override void ShowInfo(GridInfo info)
        {
            if (info == null)
            {
                infoText.Text = "No images yet.";
                return;
            }
            infoText.Text =
                $"{info.Count} image{(info.Count == 1 ? "" : "s")}{(info.Gaps == 0 ? "" : $", {info.Gaps} empty slot{(info.Gaps == 1 ? "" : "s")}")} · {info.Cols} × {info.Rows} grid\n" +
                $"Tile: {info.Tiles("0")}\n" +
                $"Full-size output: {Math.Round(info.SavedW):N0} × {Math.Round(info.SavedH):N0} px";
        }

        public override void OnSelectionChanged(bool any)
        {
            if (removeButton == null) return;
            removeButton.IsEnabled = any;
            removeButton.ToolTip = any ? "Remove the selected image (Del)" : "Select an image first, then remove it (Del)";
        }

        public override void OnThemeChanged()
        {
            logoImage.Source = hintLogo.Source = Theme.LoadLogo(Theme.Current);
            if (lightCheck != null && lightCheck.IsChecked != Theme.IsLight) lightCheck.IsChecked = Theme.IsLight;
        }
    }
}
