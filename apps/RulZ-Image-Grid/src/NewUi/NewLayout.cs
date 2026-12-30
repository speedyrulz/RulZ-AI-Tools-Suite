using System;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Media.Effects;
using System.Windows.Shapes;
using System.Windows.Threading;

namespace RulZImageGrid
{
    /// <summary>
    /// The new look (the RulZ Design Guide's comfortable look, docs/new-ui-plan.md). Image Grid has one screen, so it
    /// gets the 72px icon rail at every width: the mark, a turning ring while images load, and Help, theme and
    /// Settings at its foot. Beside it: a PageHeader with the grid's numbers and its actions, the grid with a zoom bar
    /// under it, and the Layout panel at the right. Settings and Help open as side panels over the right of the window.
    /// </summary>
    sealed class NewLayout : UiLayout
    {
        // ── the frame ──
        Grid root;
        Image mark;
        FrameworkElement busyRing;
        Storyboard busySpin;
        Button helpButton, themeButton, settingsButton;
        ContentControl themeIcon;

        // ── the header ──
        Border header;
        StackPanel headerText;
        TextBlock titleText, lineText;
        StackPanel actions;
        Button addButton, removeButton, clearButton, arrangeButton, gridButton, exportButton;
        Button[] headerButtons;
        double fullActionsWidth, wordsWidth; // the header's buttons with their words, and how much of that the words take
        bool compact, stacked;

        // ── the rest ──
        Border layoutPanel;
        FrameworkElement emptyHint;
        Border sidePanel;
        Button sidePanelOpener;
        CheckBox settingsLight;
        Action applyPending; // a page size chosen just now, for when the Settings panel closes before it is applied
        bool anyImages, loading;

        public NewLayout(MainWindow w) : base(w) { }

        public override FrameworkElement EmptyHint => emptyHint;

        public override FrameworkElement Build()
        {
            root = new Grid();
            root.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(72) });
            root.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            root.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            root.Children.Add(BuildRail());

            var main = new DockPanel();
            Grid.SetColumn(main, 1);
            main.Children.Add(BuildHeader());
            main.Children.Add(BuildZoomBar());
            main.Children.Add(BuildGridArea());
            root.Children.Add(main);

            layoutPanel = BuildLayoutPanel();
            Grid.SetColumn(layoutPanel, 2);
            root.Children.Add(layoutPanel);

            sidePanel = new Border
            {
                Visibility = Visibility.Collapsed,
                HorizontalAlignment = HorizontalAlignment.Right,
                BorderThickness = new Thickness(1, 0, 0, 0),
                Effect = new DropShadowEffect { BlurRadius = 28, ShadowDepth = 0, Opacity = 0.35 },
            };
            sidePanel.SetResourceReference(Border.BackgroundProperty, "Panel");
            sidePanel.SetResourceReference(Border.BorderBrushProperty, "Border");
            Grid.SetColumn(sidePanel, 1);
            Grid.SetColumnSpan(sidePanel, 2);
            Panel.SetZIndex(sidePanel, 10);
            root.Children.Add(sidePanel);

            root.SizeChanged += (s, e) => FitToWidth();
            OnThemeChanged();
            return root;
        }

        // ───────────────────────── rail ─────────────────────────

        FrameworkElement BuildRail()
        {
            var rail = new DockPanel { LastChildFill = false };
            var railBorder = new Border { BorderThickness = new Thickness(0, 0, 1, 0), Child = rail };
            railBorder.SetResourceReference(Border.BackgroundProperty, "Rail");
            railBorder.SetResourceReference(Border.BorderBrushProperty, "Border");

            mark = new Image { Height = 34, Margin = new Thickness(0, 20, 0, 0), HorizontalAlignment = HorizontalAlignment.Center };
            RenderOptions.SetBitmapScalingMode(mark, BitmapScalingMode.HighQuality);
            AutomationProperties.SetName(mark, "RulZ Image Grid");
            DockPanel.SetDock(mark, Dock.Top);
            rail.Children.Add(mark);

            busyRing = BuildBusyRing();
            DockPanel.SetDock(busyRing, Dock.Top);
            rail.Children.Add(busyRing);

            var foot = new StackPanel { Margin = new Thickness(0, 0, 0, 16), HorizontalAlignment = HorizontalAlignment.Center };
            helpButton = RailButton("circle-help", "Help (mouse and keys)", (s, e) => TogglePanel(helpButton, "Help", BuildHelp));
            themeIcon = new ContentControl { Focusable = false };
            themeButton = RailButton(null, "Light mode", (s, e) => W.SetLightMode(!Theme.IsLight));
            themeButton.Content = themeIcon;
            settingsButton = RailButton("settings", "Settings", (s, e) => TogglePanel(settingsButton, "Settings", BuildSettings));
            foreach (var b in new[] { helpButton, themeButton, settingsButton })
            {
                b.Margin = new Thickness(0, 4, 0, 0);
                foot.Children.Add(b);
            }
            DockPanel.SetDock(foot, Dock.Bottom);
            rail.Children.Add(foot);
            return railBorder;
        }

        static Button RailButton(string icon, string name, RoutedEventHandler click)
        {
            var b = new Button { ToolTip = name };
            b.SetResourceReference(FrameworkElement.StyleProperty, "RailButton");
            if (icon != null) b.Content = Icons.Make(icon, 24);
            AutomationProperties.SetName(b, name);
            b.Click += click;
            return b;
        }

        /// <summary>The "what is running" slot: a turning quarter ring while images load (still when Windows asks for less motion).</summary>
        FrameworkElement BuildBusyRing()
        {
            var g = new Grid { Width = 40, Height = 40, Margin = new Thickness(0, 24, 0, 0), Visibility = Visibility.Collapsed, HorizontalAlignment = HorizontalAlignment.Center };
            var track = new Ellipse { StrokeThickness = 4, Opacity = 0.5 };
            track.SetResourceReference(Shape.StrokeProperty, "Border");
            var arc = new Path
            {
                Data = Geometry.Parse("M20,2 A18,18 0 0 1 38,20"),
                StrokeThickness = 4,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round,
                RenderTransformOrigin = new Point(0.5, 0.5),
                RenderTransform = new RotateTransform(0),
            };
            arc.SetResourceReference(Shape.StrokeProperty, "Accent");
            g.Children.Add(track);
            g.Children.Add(arc);
            AutomationProperties.SetName(g, "Loading images");
            g.ToolTip = "Loading images";
            var spin = new DoubleAnimation(0, 360, TimeSpan.FromSeconds(1)) { RepeatBehavior = RepeatBehavior.Forever };
            Storyboard.SetTarget(spin, arc);
            Storyboard.SetTargetProperty(spin, new PropertyPath("RenderTransform.Angle"));
            busySpin = new Storyboard();
            busySpin.Children.Add(spin);
            return g;
        }

        public override void OnLoadingChanged(bool busy)
        {
            loading = busy;
            UpdateClearButton();
            if (busyRing == null) return;
            busyRing.Visibility = busy ? Visibility.Visible : Visibility.Collapsed;
            if (busy && SystemParameters.ClientAreaAnimation) busySpin.Begin(busyRing, true);
            else busySpin.Stop(busyRing);
        }

        // ───────────────────────── header ─────────────────────────

        FrameworkElement BuildHeader()
        {
            var g = new Grid();
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            g.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            g.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            var text = headerText = new StackPanel { VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 24, 0) };
            titleText = new TextBlock { FontSize = 24, FontWeight = FontWeights.SemiBold, TextTrimming = TextTrimming.CharacterEllipsis };
            titleText.SetResourceReference(TextBlock.ForegroundProperty, "Text");
            lineText = Ui.Dim(new TextBlock { Margin = new Thickness(0, 4, 0, 0), TextWrapping = TextWrapping.Wrap, MaxHeight = 52, TextTrimming = TextTrimming.CharacterEllipsis });
            text.Children.Add(titleText);
            text.Children.Add(lineText);
            g.Children.Add(text);

            actions = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            addButton = ActionButton("image-plus", "Add images", "Add images (Ctrl+O)", null, (s, e) => W.BrowseForImages());
            removeButton = ActionButton("image-minus", "Remove", "Remove the selected image (Del)", "GhostButton", (s, e) => W.RemoveSelected());
            clearButton = ActionButton("trash-2", "Clear all", "Remove every image from the grid", "GhostButton", (s, e) => W.ClearAll());
            arrangeButton = ActionButton("move", "Arrange", "Make a grid from folders, swap rows and columns, line up by the names, write the generation settings under the images, or sort", "GhostButton", (s, e) => W.ShowArrangeMenu(arrangeButton));
            gridButton = ActionButton("grid-3x3", "Grid", "Undo and redo, copy and paste, save the grid and open it again", "GhostButton", (s, e) => W.ShowGridMenu(gridButton));
            exportButton = ActionButton("download", "Export image", "Save the grid as one image (Ctrl+E)", "PrimaryButton", (s, e) => W.ShowExport());
            headerButtons = new[] { addButton, removeButton, clearButton, arrangeButton, gridButton, exportButton };
            foreach (var b in headerButtons) actions.Children.Add(b);
            exportButton.Margin = new Thickness(12, 0, 0, 0);
            Grid.SetColumn(actions, 1);
            g.Children.Add(actions);

            header = new Border { Child = g, BorderThickness = new Thickness(0, 0, 0, 1), Padding = new Thickness(32, 20, 32, 18) };
            header.SetResourceReference(Border.BackgroundProperty, "Back");
            header.SetResourceReference(Border.BorderBrushProperty, "Border");
            DockPanel.SetDock(header, Dock.Top);
            return header;
        }

        static Button ActionButton(string icon, string label, string tip, string style, RoutedEventHandler click)
        {
            var content = new StackPanel { Orientation = Orientation.Horizontal };
            content.Children.Add(Icons.Make(icon, 20));
            content.Children.Add(new TextBlock { Text = label, Margin = new Thickness(8, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center });
            var b = new Button { Content = content, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0), Padding = new Thickness(16, 0, 16, 0) };
            if (style != null) b.SetResourceReference(FrameworkElement.StyleProperty, style);
            AutomationProperties.SetName(b, label);
            ToolTipService.SetShowOnDisabled(b, true);
            b.Click += click;
            return b;
        }

        /// <summary>
        /// Narrow windows: the header's buttons drop their words (icon only, the tooltip and the screen-reader name stay)
        /// before the title gets less than 320px, and where that isn't enough they go to a row of their own under the
        /// title; the Layout panel narrows under a 1456px window, and the side padding goes from 32 to 24px, as the
        /// guide asks.
        /// </summary>
        void FitToWidth()
        {
            if (root == null) return;
            double windowW = W.ActualWidth;
            layoutPanel.Width = windowW < 1456 ? 340 : 380;
            double pad = windowW < 1456 ? 24 : 32;
            header.Padding = new Thickness(pad, 20, pad, 18);
            if (sidePanel != null) sidePanel.Width = SidePanelWidth();

            if (!compact && actions.ActualWidth >= fullActionsWidth)
            {
                fullActionsWidth = actions.ActualWidth;
                wordsWidth = 0; // what compact takes off: the words, and 3px of padding on either side
                foreach (var b in headerButtons) wordsWidth += ((StackPanel)b.Content).Children[1].DesiredSize.Width + 6;
            }
            // Worked out from the window: the header itself has not been laid out again for its new width yet.
            double room = root.ActualWidth - 72 - layoutPanel.Width - 2 * pad - 24;
            bool want = fullActionsWidth > 0 && room - fullActionsWidth < 320;
            bool under = want && room + 24 - (fullActionsWidth - wordsWidth) < 320;
            if (under != stacked)
            {
                stacked = under;
                Grid.SetRow(actions, under ? 1 : 0);
                Grid.SetColumn(actions, under ? 0 : 1);
                Grid.SetColumnSpan(actions, under ? 2 : 1);
                Grid.SetColumnSpan(headerText, under ? 2 : 1);
                actions.Margin = new Thickness(0, under ? 12 : 0, 0, 0);
                actions.HorizontalAlignment = under ? HorizontalAlignment.Right : HorizontalAlignment.Stretch;
                headerText.Margin = new Thickness(0, 0, under ? 0 : 24, 0);
            }
            if (want == compact) return;
            compact = want;
            foreach (var b in headerButtons)
            {
                var sp = (StackPanel)b.Content;
                sp.Children[1].Visibility = compact ? Visibility.Collapsed : Visibility.Visible;
                b.Padding = compact ? new Thickness(13, 0, 13, 0) : new Thickness(16, 0, 16, 0);
            }
        }

        public override void ShowInfo(GridInfo info)
        {
            if (info == null)
            {
                titleText.Text = "Start a grid";
                lineText.Text = "Arrange images into a labelled grid and save it as one image.";
            }
            else
            {
                titleText.Text = $"{info.Count} image{(info.Count == 1 ? "" : "s")} in a {info.Cols} × {info.Rows} grid";
                lineText.Text = (info.Gaps == 0 ? "" : $"{info.Gaps} empty slot{(info.Gaps == 1 ? "" : "s")} · ") + $"Tiles {info.Tiles("N0")} · saved image {Math.Round(info.SavedW):N0} × {Math.Round(info.SavedH):N0} px at 100%";
            }
            bool any = info != null;
            exportButton.IsEnabled = any;
            exportButton.ToolTip = any ? "Save the grid as one image (Ctrl+E)" : "Add images first";
            anyImages = any;
            UpdateClearButton();
        }

        /// <summary>On while images load too: with the grid still empty, Clear all stops the load.</summary>
        void UpdateClearButton()
        {
            if (clearButton != null) clearButton.IsEnabled = anyImages || loading;
        }

        public override void OnSelectionChanged(bool any)
        {
            if (removeButton != null) removeButton.IsEnabled = any;
        }

        // ───────────────────────── grid and zoom bar ─────────────────────────

        FrameworkElement BuildZoomBar()
        {
            var bar = new DockPanel { LastChildFill = true };
            var zoom = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            zoom.Children.Add(Ui.Dim(new TextBlock { Text = "Zoom", FontSize = 15, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(16, 0, 12, 0) }));
            zoom.Children.Add(W.zoomSlider);
            W.zoomText.Margin = new Thickness(12, 0, 4, 0);
            W.zoomText.FontSize = 15;
            W.zoomText.TextAlignment = TextAlignment.Right;
            Typography.SetNumeralAlignment(W.zoomText, FontNumeralAlignment.Tabular);
            zoom.Children.Add(W.zoomText);
            var fit = SmallButton("maximize", "Fit", "Fit the whole grid in view", (s, e) => W.FitNow());
            var actual = SmallButton(null, "100%", "Show the images at their own size", (s, e) => W.ZoomActualSize());
            fit.Margin = new Thickness(12, 0, 0, 0);
            actual.Margin = new Thickness(8, 0, 0, 0);
            zoom.Children.Add(fit);
            zoom.Children.Add(actual);
            DockPanel.SetDock(zoom, Dock.Right);
            bar.Children.Add(zoom);

            // In a narrow window the status line gets a row of its own above the zoom, and the slider gives way too.
            bar.SizeChanged += (s, e) =>
            {
                if (!e.WidthChanged) return;
                double full = 160;
                foreach (FrameworkElement c in zoom.Children) if (c != W.zoomSlider) full += c.DesiredSize.Width;
                bool two = bar.ActualWidth - full < 240;
                DockPanel.SetDock(zoom, two ? Dock.Bottom : Dock.Right);
                zoom.HorizontalAlignment = two ? HorizontalAlignment.Right : HorizontalAlignment.Stretch;
                W.statusText.Margin = new Thickness(0, 0, 0, two ? 6 : 0);
                W.zoomSlider.Width = Math.Max(60, Math.Min(160, 160 - (full - bar.ActualWidth)));
            };

            W.statusText.Margin = new Thickness(0);
            W.statusText.FontSize = 15;
            W.statusText.VerticalAlignment = VerticalAlignment.Center;
            bar.Children.Add(W.statusText);

            var border = new Border { Child = bar, BorderThickness = new Thickness(0, 1, 0, 0), Padding = new Thickness(24, 10, 16, 10) };
            border.SetResourceReference(Border.BackgroundProperty, "Back");
            border.SetResourceReference(Border.BorderBrushProperty, "Border");
            DockPanel.SetDock(border, Dock.Bottom);
            return border;
        }

        static Button SmallButton(string icon, string label, string tip, RoutedEventHandler click)
        {
            object content = label;
            if (icon != null)
            {
                var sp = new StackPanel { Orientation = Orientation.Horizontal };
                sp.Children.Add(Icons.Make(icon, 16));
                sp.Children.Add(new TextBlock { Text = label, Margin = new Thickness(6, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center });
                content = sp;
            }
            var b = new Button { Content = content, Tag = "small", ToolTip = tip, FontSize = 15 };
            AutomationProperties.SetName(b, label);
            b.Click += click;
            return b;
        }

        FrameworkElement BuildGridArea()
        {
            var center = new Grid();
            center.Children.Add(W.scroller);

            // Until images are added: what to do, and one button that does it.
            var card = new StackPanel { Margin = new Thickness(56, 44, 56, 44), MaxWidth = 460 };
            var tile = new Border
            {
                Width = 64,
                Height = 64,
                CornerRadius = new CornerRadius(16),
                HorizontalAlignment = HorizontalAlignment.Center,
                Child = Icons.Make("image-plus", 32),
                Margin = new Thickness(0, 0, 0, 20),
            };
            tile.SetResourceReference(Border.BackgroundProperty, "Control");
            tile.SetResourceReference(TextElement.ForegroundProperty, "Dim");
            card.Children.Add(tile);
            var title = new TextBlock { Text = "Drop images here", FontSize = 28, FontWeight = FontWeights.Bold, HorizontalAlignment = HorizontalAlignment.Center };
            title.SetResourceReference(TextBlock.ForegroundProperty, "Text");
            card.Children.Add(title);
            var about = Ui.Dim(new TextBlock
            {
                Text = "Or a folder: its images are added in name order, img2 before img10. Drop two or more folders to line them up in rows or columns.",
                TextWrapping = TextWrapping.Wrap,
                TextAlignment = TextAlignment.Center,
                LineHeight = 24,
                Margin = new Thickness(0, 8, 0, 24),
            });
            card.Children.Add(about);
            var add = new Button { HorizontalAlignment = HorizontalAlignment.Center, MinHeight = 58, Padding = new Thickness(28, 0, 28, 0) };
            var addContent = new StackPanel { Orientation = Orientation.Horizontal };
            addContent.Children.Add(Icons.Make("image-plus", 20));
            addContent.Children.Add(new TextBlock { Text = "Add images", Margin = new Thickness(10, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center });
            add.Content = addContent;
            AutomationProperties.SetName(add, "Add images");
            add.SetResourceReference(FrameworkElement.StyleProperty, "PrimaryButton");
            add.Click += (s, e) => W.BrowseForImages();
            card.Children.Add(add);

            var dash = new Rectangle { StrokeThickness = 2, StrokeDashArray = new DoubleCollection { 5, 4 }, RadiusX = 18, RadiusY = 18, IsHitTestVisible = false };
            dash.SetResourceReference(Shape.StrokeProperty, "BorderStrong");
            var hint = new Grid { HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(24) };
            hint.SetResourceReference(Panel.BackgroundProperty, "Back");
            hint.Children.Add(dash);
            hint.Children.Add(card);
            emptyHint = hint;
            center.Children.Add(emptyHint);
            // In a low window the card keeps what it needs: its title and the button.
            center.SizeChanged += (s, e) =>
            {
                bool low = e.NewSize.Height < 440;
                tile.Visibility = about.Visibility = low ? Visibility.Collapsed : Visibility.Visible;
                card.Margin = low ? new Thickness(32, 16, 32, 20) : new Thickness(56, 44, 56, 44);
                title.Margin = new Thickness(0, 0, 0, low ? 16 : 0);
            };
            return center;
        }

        // ───────────────────────── Layout panel ─────────────────────────

        Border BuildLayoutPanel()
        {
            var p = new StackPanel { Margin = new Thickness(24, 20, 24, 28) };
            var title = new TextBlock { Text = "Layout", FontSize = 24, FontWeight = FontWeights.SemiBold };
            title.SetResourceReference(TextBlock.ForegroundProperty, "Text");
            p.Children.Add(title);
            p.Children.Add(Hint("Sizes are in pixels of the saved image at 100%, so the grid on screen is a smaller copy of it.", 4));

            p.Children.Add(Ui.Section("Grid"));
            p.Children.Add(Setting("Columns", W.columnsBox));
            p.Children.Add(W.keepCheck);
            p.Children.Add(Hint("Images stay under their own labels: removing one leaves a gap, and dragging swaps two.", 0, 34));
            p.Children.Add(Setting("Padding", W.paddingBox, "Space around and between the tiles."));
            p.Children.Add(Setting("Background", W.bgCombo, "Transparent keeps see-through edges in a PNG; a JPG gets white."));
            p.Children.Add(Setting("Text colour", W.textColorCombo, "Auto picks dark text on a light background and light text on a dark one."));
            p.Children.Add(W.upscaleCheck);
            p.Children.Add(Hint("The largest image sets the size of the tiles; this enlarges the smaller ones to fill theirs.", 0, 34));
            p.Children.Add(Setting("Row height", W.rowHeightCombo, "Fit each row removes the empty space above wide images."));
            p.Children.Add(Setting("Crop to shape", W.cropCombo, "Shows the middle of each image in this shape. The files are not changed."));
            p.Children.Add(Setting("Detail", W.detailCombo, MainWindow.DetailHint));
            p.Children.Add(W.detailOutlineCheck);
            W.clearDetailButton.HorizontalAlignment = HorizontalAlignment.Left;
            W.clearDetailButton.Margin = new Thickness(0, 6, 0, 0);
            p.Children.Add(W.clearDetailButton);

            p.Children.Add(Ui.Section("File names"));
            p.Children.Add(W.captionsCheck);
            p.Children.Add(Setting("Size", W.captionFontBox, "The file name under each image, without its extension. Double-click it on the grid to write something else."));
            p.Children.Add(Setting("Lines of text", W.captionLinesBox, "Longer text wraps onto up to this many lines, then ends in \"…\"."));

            p.Children.Add(Ui.Section("Row and column labels"));
            p.Children.Add(W.colLabelsCheck);
            p.Children.Add(W.rowLabelsCheck);
            p.Children.Add(Setting("Size", W.labelFontBox));
            p.Children.Add(Label("Column labels", 14));
            p.Children.Add(Hint("One per line, left to right.", 0));
            W.colLabelsBox.Margin = new Thickness(0, 8, 0, 0);
            AutomationProperties.SetName(W.colLabelsBox, "Column labels");
            p.Children.Add(W.colLabelsBox);
            p.Children.Add(Label("Row labels", 16));
            p.Children.Add(Hint("One per line, top to bottom.", 0));
            W.rowLabelsBox.Margin = new Thickness(0, 8, 0, 0);
            AutomationProperties.SetName(W.rowLabelsBox, "Row labels");
            p.Children.Add(W.rowLabelsBox);
            p.Children.Add(Hint("Double-click a label on the grid to edit it there. A set of labels left empty takes no space in the saved image.", 10));

            var auto = Ui.Button("Auto-size text and padding", (s, e) => W.AutoSizeNow());
            auto.Margin = new Thickness(0, 22, 0, 0);
            auto.HorizontalAlignment = HorizontalAlignment.Stretch;
            p.Children.Add(auto);
            p.Children.Add(Hint("Picks text and padding sizes that suit the size of the images.", 6));

            AutomationProperties.SetName(W.columnsBox.Box, "Columns");
            AutomationProperties.SetName(W.paddingBox.Box, "Padding");
            AutomationProperties.SetName(W.captionFontBox.Box, "File name size");
            AutomationProperties.SetName(W.captionLinesBox.Box, "Lines of text");
            AutomationProperties.SetName(W.labelFontBox.Box, "Label size");
            AutomationProperties.SetName(W.bgCombo, "Background");
            AutomationProperties.SetName(W.textColorCombo, "Text colour");
            AutomationProperties.SetName(W.rowHeightCombo, "Row height");
            AutomationProperties.SetName(W.cropCombo, "Crop to shape");
            AutomationProperties.SetName(W.detailCombo, "Detail");

            var scroll = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = p, Focusable = false };
            AutomationProperties.SetName(scroll, "Layout settings");
            var border = new Border
            {
                Width = 380,
                BorderThickness = new Thickness(1, 0, 0, 0),
                Child = scroll,
            };
            border.SetResourceReference(Border.BackgroundProperty, "Panel");
            border.SetResourceReference(Border.BorderBrushProperty, "Border");
            return border;
        }

        /// <summary>A setting: its name at the left, its control at the right, and its hint printed under both.</summary>
        static FrameworkElement Setting(string name, FrameworkElement control, string hint = null)
        {
            var s = new StackPanel { Margin = new Thickness(0, 6, 0, 6) };
            var g = new Grid();
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            g.Children.Add(Label(name, 0));
            control.VerticalAlignment = VerticalAlignment.Center;
            Grid.SetColumn(control, 1);
            g.Children.Add(control);
            s.Children.Add(g);
            if (hint != null) s.Children.Add(Hint(hint, 4));
            return s;
        }

        static TextBlock Label(string text, double top)
        {
            var t = new TextBlock { Text = text, FontSize = 16, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, top, 0, 0) };
            t.SetResourceReference(TextBlock.ForegroundProperty, "Text");
            return t;
        }

        static TextBlock Hint(string text, double top, double left = 0) => Ui.Dim(new TextBlock
        {
            Text = text,
            FontSize = 15,
            TextWrapping = TextWrapping.Wrap,
            LineHeight = 21,
            Margin = new Thickness(left, top, 0, 0),
        });

        // ───────────────────────── side panels ─────────────────────────

        /// <summary>Opens a side panel over the right of the window, or closes it when its rail button is pressed again.</summary>
        void TogglePanel(Button opener, string title, Func<FrameworkElement> body)
        {
            bool same = sidePanel.Visibility == Visibility.Visible && sidePanelOpener == opener;
            ClosePanel(false);
            if (same) { opener.Focus(); return; }

            var head = new DockPanel { Margin = new Thickness(24, 20, 16, 12) };
            var close = new Button { Content = Icons.Make("x", 20), ToolTip = "Close (Esc)", Width = 40, Height = 40, MinHeight = 40, Padding = new Thickness(0) };
            close.SetResourceReference(FrameworkElement.StyleProperty, "GhostButton");
            AutomationProperties.SetName(close, "Close " + title);
            close.Click += (s, e) => ClosePanel(true);
            DockPanel.SetDock(close, Dock.Right);
            head.Children.Add(close);
            var t = new TextBlock { Text = title, FontSize = 24, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center };
            t.SetResourceReference(TextBlock.ForegroundProperty, "Text");
            head.Children.Add(t);

            var dock = new DockPanel();
            DockPanel.SetDock(head, Dock.Top);
            dock.Children.Add(head);
            var content = body();
            content.Margin = new Thickness(24, 0, 24, 28);
            dock.Children.Add(new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = content, Focusable = false });
            sidePanel.Child = dock;
            sidePanel.Width = SidePanelWidth();
            sidePanel.Visibility = Visibility.Visible;
            sidePanelOpener = opener;
            KeyboardNavigation.SetTabNavigation(sidePanel, KeyboardNavigationMode.Cycle);
            // From the keyboard the focus moves into the panel; after a click it stays put, so no ring appears. Esc
            // closes the panel either way (the window handles it).
            if (InputManager.Current.MostRecentInputDevice is KeyboardDevice)
                sidePanel.Dispatcher.BeginInvoke(DispatcherPriority.Input, new Action(() => close.Focus()));
        }

        double SidePanelWidth() => Math.Min(460, Math.Max(320, (root.ActualWidth - 72) * 0.9));

        void ClosePanel(bool giveFocusBack)
        {
            if (sidePanel == null || sidePanel.Visibility != Visibility.Visible) return;
            sidePanel.Visibility = Visibility.Collapsed;
            sidePanel.Child = null;
            settingsLight = null;
            var apply = applyPending;
            applyPending = null;
            apply?.Invoke();
            if (giveFocusBack) sidePanelOpener?.Focus();
        }

        public override bool OnKey(KeyEventArgs e)
        {
            if (e.Key != Key.Escape || sidePanel == null || sidePanel.Visibility != Visibility.Visible) return false;
            ClosePanel(true);
            return true;
        }

        FrameworkElement BuildSettings()
        {
            var p = new StackPanel();

            settingsLight = MainWindow.Check("Light mode", Theme.IsLight, W.SetLightMode);
            p.Children.Add(settingsLight);
            p.Children.Add(Hint("Dark is the default. The window's title bar follows.", 0, 36));

            p.Children.Add(Ui.Section("Page size"));
            var row = new DockPanel();
            var value = new TextBlock { Width = 56, FontSize = 16, TextAlignment = TextAlignment.Right, VerticalAlignment = VerticalAlignment.Center };
            value.SetResourceReference(TextBlock.ForegroundProperty, "Text");
            Typography.SetNumeralAlignment(value, FontNumeralAlignment.Tabular);
            DockPanel.SetDock(value, Dock.Right);
            row.Children.Add(value);
            int current = (int)Math.Round(Theme.Page * 100);
            var slider = new Slider
            {
                Minimum = Program.PageMin,
                Maximum = Program.PageMax,
                TickFrequency = Program.PageStep,
                IsSnapToTickEnabled = true,
                SmallChange = Program.PageStep,
                LargeChange = Program.PageStep * 2,
                Value = current,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(6, 0, 8, 0),
            };
            AutomationProperties.SetName(slider, "Page size");
            value.Text = current + "%";
            row.Children.Add(slider);
            p.Children.Add(row);
            p.Children.Add(Hint("How big everything in this window is drawn, on top of Windows' own scaling. 90% until you choose another size.", 4));

            // Applied once the slider settles (mouse up, or half a second after the last key), so the window does not
            // resize under the pointer while it drags.
            var settle = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(450) };
            settle.Tick += (s, e) =>
            {
                if (slider.IsMouseCaptureWithin) return; // still dragging: wait for the mouse up
                settle.Stop();
                W.SetPageSize((int)Math.Round(slider.Value));
            };
            slider.ValueChanged += (s, e) =>
            {
                value.Text = (int)Math.Round(slider.Value) + "%";
                settle.Stop();
                settle.Start();
            };
            applyPending = () =>
            {
                if (!settle.IsEnabled) return;
                settle.Stop();
                W.SetPageSize((int)Math.Round(slider.Value));
            };

            p.Children.Add(Ui.Section("Pasted pictures"));
            var kept = Hint("A picture you paste is kept as a file in the app's own folder. Saving the grid copies it to a folder beside the grid file, and saving under another name later keeps using that folder.", 0);
            kept.Margin = new Thickness(0, 0, 0, 14); // as above the button of the next section
            p.Children.Add(kept);
            var clear = Ui.Button("Clear pasted pictures…", (s, e) => W.ClearPastedPictures());
            clear.HorizontalAlignment = HorizontalAlignment.Left;
            p.Children.Add(clear);

            p.Children.Add(Ui.Section("The new look"));
            p.Children.Add(Ui.Dim(new TextBlock
            {
                Text = "This look is a preview. The old one keeps working until this one becomes the default; you can switch back and forth at any time, and your grid stays as it is.",
                FontSize = 15,
                TextWrapping = TextWrapping.Wrap,
                LineHeight = 21,
                Margin = new Thickness(0, 0, 0, 14),
            }));
            var back = Ui.Button("Back to the old UI", (s, e) => W.SwitchLook(false));
            back.HorizontalAlignment = HorizontalAlignment.Left;
            p.Children.Add(back);
            return p;
        }

        static FrameworkElement BuildHelp()
        {
            var p = new StackPanel();
            p.Children.Add(Hint("Arrange images into a labelled grid and save it as one image.", 0));
            void Group(string name, params string[] rows)
            {
                p.Children.Add(Ui.Section(name));
                for (int i = 0; i < rows.Length; i += 2)
                {
                    var g = new Grid { Margin = new Thickness(0, 5, 0, 5) };
                    g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(150) });
                    g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
                    var key = new TextBlock { Text = rows[i], FontSize = 15, FontWeight = FontWeights.SemiBold, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 12, 0) };
                    key.SetResourceReference(TextBlock.ForegroundProperty, "Text");
                    var what = new TextBlock { Text = rows[i + 1], FontSize = 15, TextWrapping = TextWrapping.Wrap };
                    what.SetResourceReference(TextBlock.ForegroundProperty, "Body");
                    Grid.SetColumn(what, 1);
                    g.Children.Add(key);
                    g.Children.Add(what);
                    p.Children.Add(g);
                }
            }
            Group("Mouse",
                "Drop files or a folder", "Adds them. Dropped on the grid, they go in at the slot marked in red.",
                "Drop two or more folders", "Asks whether each one becomes a row or a column. So does one folder that holds only folders with images.",
                "Drop a grid file", "Opens that saved grid in place of this one.",
                "Drag a tile", "Moves it to another slot. On an empty slot it fills it and leaves its old place empty.",
                "Right-click a tile", "Edit its text, remove it, remove it and leave a gap, show it in File Explorer, or mark a detail on it.",
                "Right-click an empty slot", "Remove the gap. The dashed outline is not in the saved image.",
                "Double-click a file name", "Change the text under that image. The file keeps its name.",
                "Double-click a label", "Edit that row or column label.",
                "Ctrl+wheel", "Zoom in and out.");
            Group("Arrange",
                "From folders…", "Lines up the images of several folders by file name, with the folder names as labels. A missing image leaves an empty slot.",
                "Swap rows and columns", "Turns the grid on its side, labels included.",
                "By numbers in the names…", "Lines up the images by what changes in their file names, such as step and sample number. You choose what goes across and down.",
                "Text from generation settings…", "Writes the seed, steps, CFG, sampler, scheduler, model and LoRAs under the images, as far as RulZ Studio, ComfyUI or Automatic1111 stored them. Settings that are the same in a whole row or column can become its label.",
                "Sort A–Z", "Sorts by file name (img2 before img10) and closes the gaps.",
                "Keep rows and columns", "In the Layout panel, and on for a grid from folders. Removing leaves a gap, dragging swaps two images, and dropped files fill the empty slots or start a new row.");
            Group("Images of different shapes",
                "Row height", "In the Layout panel. Fit each row makes every row only as high as its own images, which removes the empty space above wide ones.",
                "Crop to shape", "In the Layout panel. Shows the middle of each image in the shape you choose, so all tiles look alike. The image files are not changed.");
            Group("Details",
                "Mark a detail…", "Right-click an image, then draw a box on it. The same area of every image is shown enlarged, under each image or instead of it. In that window the arrow keys move the box, with Shift they resize it, and with Ctrl they take bigger steps.",
                "Red outline", "Shows on each whole image where its detail is. It is in the saved image too.",
                "Clear detail", "In the Layout panel, or right-click an image. The grid is as it was before.");
            Group("Keys",
                "Ctrl+O", "Add images.",
                "Ctrl+C", "Copy the finished grid as one image, to paste in another app.",
                "Ctrl+V", "Add copied image files, or a picture that was copied in another app.",
                "Ctrl+S", "Save the grid, to go on with it later.",
                "Ctrl+E", "Export the grid as one image.",
                "Arrow keys, Home, End", "Select a tile, once Tab has brought you to the grid.",
                "Alt+arrow keys", "Move the selected image, as dragging it does.",
                "Menu key or Shift+F10", "Open the right-click menu of the selected tile.",
                "Delete", "Remove the selected image or gap.",
                "Ctrl+Z", "Undo the last change to the grid, up to 50 of them. In a box you type in, it undoes the typing.",
                "Ctrl+Y or Ctrl+Shift+Z", "Redo what was undone.",
                "Esc", "Cancel a tile drag, or close this panel.");
            Group("Saving",
                "Export image", "Choose a scale from 1% to 200% and see the size in pixels before you save. The file name decides PNG or JPG.",
                "Save grid", "In the Grid menu. Keeps the layout, labels, texts and gaps in a .rulzgrid file, with where the images are and not the images themselves. Only pasted pictures are copied, to a folder beside the file. Move the file together with the images' folder and it still finds them.",
                "Open grid…", "Brings a saved grid back. Undo returns to the one before it. A * after the file name in the title bar means there are changes that aren't saved.",
                "Find missing images…", "For images that were moved: looks for them by file name in a folder you pick and its subfolders.");
            return p;
        }

        // ───────────────────────── theme ─────────────────────────

        public override void OnThemeChanged()
        {
            if (mark == null) return;
            mark.Source = Theme.LoadMark(Theme.Current);
            themeIcon.Content = Icons.Make(Theme.IsLight ? "moon" : "sun", 24);
            string name = Theme.IsLight ? "Dark mode" : "Light mode";
            themeButton.ToolTip = name;
            AutomationProperties.SetName(themeButton, name);
            if (settingsLight != null && settingsLight.IsChecked != Theme.IsLight) settingsLight.IsChecked = Theme.IsLight;
        }

        public override void Teardown()
        {
            ClosePanel(false);
            busySpin?.Stop(busyRing);
        }
    }
}
