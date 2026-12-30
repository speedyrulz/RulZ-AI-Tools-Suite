using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Data;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using Microsoft.Win32;

namespace RulZImageGrid
{
    public partial class MainWindow : Window
    {
        readonly List<Cell> cells = new List<Cell>();
        GridSettings S = new GridSettings(); // another object after an undo or redo
        readonly History history;            // every change of the two above is recorded in it (Record)
        readonly Settings settings;
        GridLayout layout;

        // view
        readonly Canvas canvas = new GridCanvas { Focusable = true, ClipToBounds = true, FocusVisualStyle = null }; // ShowSelection draws the focus
        readonly ScaleTransform zoomT = new ScaleTransform(1, 1);
        readonly Border canvasHolder;
        internal readonly ScrollViewer scroller;
        internal Slider zoomSlider;
        internal TextBlock zoomText;
        internal readonly TextBlock statusText = Ui.Dim(new TextBlock { TextTrimming = TextTrimming.CharacterEllipsis });
        readonly List<Image> tileImages = new List<Image>(); // the canvas's first children, in the images' order
        readonly List<Image> detailImages = new List<Image>(); // after them, in the same order: the details under the images; none without
        readonly List<TextBlock> colHeaders = new List<TextBlock>(), rowHeaders = new List<TextBlock>(); // after them, in this order
        SolidColorBrush textBrush; // the grid's text colour; kept while it stays the same, so kept headers aren't redrawn
        Rectangle selRect, dropMarker, fileDropMarker;
        GapLayer gapLayer; // the outlines of the empty slots; null when there are none
        OutlineLayer outlineLayer; // the lines around the detail's area on the images; null without details under them
        Image ghost;
        TranslateTransform ghostAt; // moves the ghost without arranging every tile again
        double zoom = 1; // 1 = an image pixel per screen pixel (at Windows' 100%), whatever the page size

        // The toolbar, panels and status bar: the old look or the new one (src/OldUi, src/NewUi).
        UiLayout ui;

        // The pictures, by cell id: only here, and only for the cells on the grid, never in the cells or the undo steps.
        // So Clear All gives their memory back, and an undo loads the ones it needs again.
        readonly Dictionary<int, BitmapSource> thumbs = new Dictionary<int, BitmapSource>(); // the small previews
        readonly Dictionary<int, string> unreadable = new Dictionary<int, string>(); // why a preview couldn't be loaded again
        readonly HashSet<int> previewsLoading = new HashSet<int>();
        const int MaxPreviewLoads = 4;
        // Loads a preview again; a test swaps in a slow stand-in.
        internal static Func<ImageRecord, (BitmapSource bmp, int orientation)> PreviewLoad = LoadPreview;

        // Sharper copies of the tiles on screen, for when they're shown bigger than their small preview.
        readonly Dictionary<int, BitmapSource> sharp = new Dictionary<int, BitmapSource>();
        readonly DispatcherTimer sharpenTimer;
        CancellationTokenSource sharpenCancel;
        bool sharpenBusy, sharpenRefreshNeeded, closed; // at most one worker; a refresh asked for while it runs
        Dictionary<int, int> wanted = new Dictionary<int, int>(); // latest view: cell id → width it needs
        // Loads the full-size copies for the worker; a test swaps in a slow stand-in.
        internal static Func<string, int, int, BitmapSource> SharpenLoad = ImageLoader.Load;

        // Memory the grid has let go of (removed images, sharp copies) that no garbage collection has freed yet.
        readonly DispatcherTimer giveBackTimer;
        long letGo;
        internal const long GiveBackBytes = 32L << 20;

        // settings controls: made again from S for each look, and laid out by it
        internal IntBox columnsBox, paddingBox, captionFontBox, captionLinesBox, labelFontBox;
        internal CheckBox captionsCheck, colLabelsCheck, rowLabelsCheck, upscaleCheck, keepCheck;
        internal TextBox colLabelsBox, rowLabelsBox;
        internal ComboBox bgCombo, textColorCombo, rowHeightCombo, cropCombo, detailCombo;
        internal CheckBox detailOutlineCheck;
        internal Button clearDetailButton;

        // state
        int selected = -1;
        bool autoFit = true, suppressZoom, rebuildPending;
        bool restoring; // the controls are being set to what an undo brought back: their events are not changes
        readonly DispatcherTimer rememberTimer; // writes the layout options once they have settled
        readonly DispatcherTimer columnsTimer; // asks about another number of columns once the typing has stopped
        internal static int AskColumnsMs = 700; // a test needn't wait
        int dragIndex = -1;
        bool dragging;
        Point dragStart;
        bool movedWithAlt; // a tile was moved with Alt held, which has not been let go yet

        internal static readonly (string Name, Color Color, bool Transparent)[] Backgrounds =
        {
            ("White", Colors.White, false),
            ("Light gray", Color.FromRgb(0xEE, 0xEE, 0xEE), false),
            ("Dark gray", Color.FromRgb(0x2B, 0x2B, 0x2B), false),
            ("Black", Colors.Black, false),
            ("Transparent (PNG)", Colors.Transparent, true),
        };

        // In the order of CropShapes.All.
        internal static readonly string[] CropNames = CropShapes.All.Select(s => s.W == 0 ? "Off" : s.Name).ToArray();
        internal static readonly string[] RowHeightNames = { "Same for every row", "Fit each row" };

        const string OldStartHint =
            "Drag images onto the window or click Add Images… Drag tiles to rearrange. Double-click a header or a file name to change it.";
        // Shorter: the new look's status line shares its bar with the zoom, and its empty grid says how to add images.
        const string NewStartHint = "Drag tiles to rearrange. Double-click a label or name to edit it.";
        internal static string StartHint => Theme.NewLook ? NewStartHint : OldStartHint;

        public MainWindow(Settings settings)
        {
            this.settings = settings;
            LayoutOptions.Read(settings, S);
            document = new GridDocument();
            history = new History(document.Start = Snapshot());
            Theme.Attach(this);
            UpdateTitle();
            Icon = Theme.AppIcon();
            Width = 1320;
            Height = 860;
            MinWidth = 800;
            MinHeight = 500;
            Theme.LimitToScreen(this, null);
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            AllowDrop = true;
            statusText.Text = StartHint;
            // The line is cut off where the window is narrow, or the path long: the tool tip has all of it.
            statusText.SetBinding(ToolTipProperty, new Binding("Text") { Source = statusText });

            // ── canvas area (both looks place this scroller) ──
            canvasHolder = new Border
            {
                LayoutTransform = zoomT,
                Child = canvas,
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(24),
            };
            scroller = new ScrollViewer
            {
                HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                Content = canvasHolder,
                Focusable = false,
            };
            scroller.SetResourceReference(BackgroundProperty, "Workspace");
            scroller.SizeChanged += (s, e) => { if (autoFit) FitZoom(); };
            scroller.PreviewMouseWheel += Scroller_PreviewMouseWheel;
            sharpenTimer = new DispatcherTimer(DispatcherPriority.Background) { Interval = TimeSpan.FromMilliseconds(200) };
            sharpenTimer.Tick += (s, e) => RefreshSharpness();
            giveBackTimer = new DispatcherTimer(DispatcherPriority.Background) { Interval = TimeSpan.FromSeconds(1) };
            giveBackTimer.Tick += (s, e) => GiveBack();
            rememberTimer = new DispatcherTimer(DispatcherPriority.Background) { Interval = TimeSpan.FromSeconds(1) };
            rememberTimer.Tick += (s, e) => RememberLayout();
            columnsTimer = new DispatcherTimer(DispatcherPriority.Background);
            columnsTimer.Tick += (s, e) => AskColumns();
            scroller.ScrollChanged += (s, e) => ScheduleSharpen(); // scrolling, zooming and resizing all land here
            DpiChanged += (s, e) => ScheduleSharpen();

            canvas.MouseLeftButtonDown += Canvas_MouseLeftButtonDown;
            canvas.MouseMove += Canvas_MouseMove;
            canvas.MouseLeftButtonUp += Canvas_MouseLeftButtonUp;
            canvas.MouseRightButtonUp += Canvas_MouseRightButtonUp;
            canvas.KeyDown += Canvas_KeyDown;
            canvas.KeyUp += (s, e) =>
            {
                // As it is let go: a menu that is open by then closes on that.
                if (e.Key == Key.Apps) e.Handled = OpenTileMenu();
                // Alt let go after Alt+arrow: Windows never saw the arrow, so it would open the window's own menu.
                var let = e.Key == Key.System ? e.SystemKey : e.Key;
                if (movedWithAlt && (let == Key.LeftAlt || let == Key.RightAlt))
                {
                    movedWithAlt = false;
                    e.Handled = true;
                }
            };
            canvas.GotKeyboardFocus += (s, e) =>
            {
                focusedByKeys = InputManager.Current.MostRecentInputDevice is KeyboardDevice; // no outline after a click
                ShowSelection();
            };
            canvas.LostKeyboardFocus += (s, e) =>
            {
                focusedByKeys = movedWithAlt = false;
                ShowSelection();
            };
            canvas.LostMouseCapture += (s, e) => { if (dragIndex >= 0) EndDrag(); };

            DragOver += Window_DragOver;
            DragLeave += (s, e) => ShowFileDropMarker(-1);
            Drop += Window_Drop;
            PreviewKeyDown += Window_PreviewKeyDown;
            Theme.Changed += OnThemeChanged;
            Closing += Window_Closing;
            var app = Application.Current;
            if (app != null) app.SessionEnding += App_SessionEnding;
            Closed += (s, e) =>
            {
                Theme.Changed -= OnThemeChanged;
                if (app != null) app.SessionEnding -= App_SessionEnding;
                closed = true;
                sharpenTimer.Stop();
                giveBackTimer.Stop();
                columnsTimer.Stop();
                RememberLayout();
                sharpenCancel?.Cancel();
                copyCancel?.Cancel();
                ui.Teardown();
            };

            BuildUi();
        }

        /// <summary>The look in use (for the tests and the layouts).</summary>
        internal UiLayout CurrentLayout => ui;

        /// <summary>
        /// Builds the window's content in the look in use: the old toolbar and side panel, or the new rail, header and
        /// panels. The grid, its images, the selection, the zoom and every setting carry over.
        /// </summary>
        void BuildUi()
        {
            FontSize = Theme.NewLook ? 16 : 14;
            ui = Theme.NewLook ? (UiLayout)new NewLayout(this) : new OldLayout(this);
            MakeZoomControls();
            MakeSettingControls();
            Content = ui.Build();
            Theme.ScaleContent(this);
            ApplyZoom();
            Rebuild();
            if (statusText.Text == OldStartHint || statusText.Text == NewStartHint) statusText.Text = StartHint; // the other look's
            ui.OnSelectionChanged(selected >= 0);
            ui.OnLoadingChanged(loading > 0);
            if (autoFit) Dispatcher.BeginInvoke(DispatcherPriority.Loaded, new Action(FitZoom));
        }

        /// <summary>Switches to the new look or back to the old one, and remembers the choice.</summary>
        internal void SwitchLook(bool newLook)
        {
            if (newLook == Theme.NewLook) return;
            settings.Set("ui", newLook ? "new" : "old");
            settings.Save();
            // The outgoing look goes first, so the new styles and colours aren't worked out for controls that are dropped.
            ui.Teardown();
            UiLayout.Detach(scroller);
            UiLayout.Detach(statusText);
            Content = null;
            ui = null;
            Theme.SetLook(newLook);
            BuildUi();
        }

        /// <summary>The new look's page size, in percent (75 to 110). 90% is the default and is not stored.</summary>
        internal void SetPageSize(int percent)
        {
            percent = Program.CleanPageSize(percent);
            if (percent == Program.PageDefault) settings.Remove("pageSize");
            else settings.Set("pageSize", percent);
            settings.Save();
            if (Math.Abs(Theme.Page - percent / 100.0) < 0.001) return;
            Theme.Page = percent / 100.0;
            Theme.ScaleContent(this);
            ApplyZoom();
            if (autoFit) Dispatcher.BeginInvoke(DispatcherPriority.Loaded, new Action(FitZoom));
        }

        void MakeZoomControls()
        {
            zoomSlider = new Slider
            {
                Width = Theme.NewLook ? 160 : 110,
                Minimum = Math.Log(ManualMinZoom),
                Maximum = Math.Log(4),
                VerticalAlignment = VerticalAlignment.Center,
            };
            AutomationProperties.SetName(zoomSlider, "Zoom");
            zoomSlider.ValueChanged += (s, e) => { if (!suppressZoom) SetZoom(Math.Exp(zoomSlider.Value), true); };
            zoomText = new TextBlock { Width = Theme.NewLook ? 60 : 48, VerticalAlignment = VerticalAlignment.Center };
        }

        void OnThemeChanged()
        {
            ui?.OnThemeChanged();
            if (cells.Any(c => !c.IsEmpty && !thumbs.ContainsKey(c.Id))) RequestRebuild(); // the placeholders are drawn in the theme's colours
        }

        internal void SetLightMode(bool light)
        {
            if (light == Theme.IsLight) return;
            Theme.Apply(Theme.PaletteFor(light));
            settings.Set("theme", light ? "light" : "dark");
            settings.Save();
        }

        // ───────────────────────── settings controls ─────────────────────────

        /// <summary>
        /// Makes the layout controls from the current settings (so switching the look keeps them) and wires them up.
        /// The layout in use arranges them.
        /// </summary>
        void MakeSettingControls()
        {
            int step = 2;
            columnsBox = new IntBox(S.Columns, 1, Limits.Columns);
            columnsBox.ValueChanged += v =>
            {
                if (S.KeepPlaces && cells.Count > 0) AskColumnsSoon();
                else Change("columns", () => S.Columns = v, true);
            };
            keepCheck = Check("Keep rows and columns", S.KeepPlaces, SetKeepPlaces);
            keepCheck.ToolTip = "Every image stays in its row and column: removing one leaves a gap, and dragging swaps two";
            paddingBox = new IntBox(S.Padding, 0, Limits.Padding, step);
            paddingBox.ValueChanged += v => Change("padding", () => { S.Padding = v; S.UserSized = true; }, true);

            bgCombo = new ComboBox { Width = Theme.NewLook ? 168 : 150 };
            foreach (var b in Backgrounds) bgCombo.Items.Add(b.Name);
            bgCombo.SelectedIndex = BackgroundIndex();
            bgCombo.SelectionChanged += (s, e) => Change("background", () =>
            {
                var b = Backgrounds[bgCombo.SelectedIndex];
                S.Background = b.Color;
                S.Transparent = b.Transparent;
            });

            textColorCombo = new ComboBox { Width = Theme.NewLook ? 168 : 150 };
            foreach (var t in new[] { "Auto", "Black", "White", "Gray" }) textColorCombo.Items.Add(t);
            textColorCombo.SelectedIndex = Math.Max(0, Math.Min(3, S.TextColorMode));
            textColorCombo.SelectionChanged += (s, e) => Change("text color", () => S.TextColorMode = textColorCombo.SelectedIndex);

            upscaleCheck = Check("Enlarge smaller images to fill tiles", S.Upscale, v => Change("enlarging smaller images", () => S.Upscale = v));

            rowHeightCombo = new ComboBox { Width = Theme.NewLook ? 186 : 156 }; // its longest choice needs a little more room
            foreach (var n in RowHeightNames) rowHeightCombo.Items.Add(n);
            rowHeightCombo.SelectedIndex = S.FitRows ? 1 : 0;
            rowHeightCombo.SelectionChanged += (s, e) => Change("row height", () => S.FitRows = rowHeightCombo.SelectedIndex == 1);

            cropCombo = new ComboBox { Width = Theme.NewLook ? 168 : 150 };
            foreach (var n in CropNames) cropCombo.Items.Add(n);
            cropCombo.SelectedIndex = CropShapes.Known(S.CropShape);
            cropCombo.SelectionChanged += (s, e) => Change("crop to shape", () => S.CropShape = cropCombo.SelectedIndex);

            detailCombo = new ComboBox { Width = Theme.NewLook ? 204 : 166 };
            foreach (var n in DetailPlaceNames) detailCombo.Items.Add(n);
            detailCombo.SelectedIndex = S.DetailInstead ? 1 : 0;
            detailCombo.SelectionChanged += (s, e) => Change("place of the detail", () => S.DetailInstead = detailCombo.SelectedIndex == 1);
            detailOutlineCheck = Check(DetailOutlineName, S.DetailOutline, v => Change("red outline", () => S.DetailOutline = v));
            clearDetailButton = Ui.Button("Clear detail", (s, e) => ClearDetail());
            foreach (var c in new FrameworkElement[] { detailCombo, detailOutlineCheck, clearDetailButton }) ToolTipService.SetShowOnDisabled(c, true);
            ShowDetailState();

            captionsCheck = Check("Show file name under each image", S.ShowCaptions, v => Change("showing file names", () => S.ShowCaptions = v));
            captionFontBox = new IntBox((int)S.CaptionFont, Limits.MinFont, Limits.MaxFont, step);
            captionFontBox.ValueChanged += v => Change("file name size", () => { S.CaptionFont = v; S.UserSized = true; }, true);
            captionLinesBox = new IntBox(S.CaptionLines, 1, Limits.CaptionLines);
            captionLinesBox.ValueChanged += v => Change("lines of text", () => S.CaptionLines = v, true);
            colLabelsCheck = Check("Show column labels", S.ShowColLabels, v => Change("showing column labels", () => S.ShowColLabels = v));
            rowLabelsCheck = Check("Show row labels", S.ShowRowLabels, v => Change("showing row labels", () => S.ShowRowLabels = v));
            labelFontBox = new IntBox((int)S.LabelFont, Limits.MinFont, Limits.MaxFont, step);
            labelFontBox.ValueChanged += v => Change("label size", () => { S.LabelFont = v; S.UserSized = true; }, true);

            colLabelsBox = LabelsBox(S.ColLabels);
            colLabelsBox.TextChanged += (s, e) =>
            {
                if (restoring) return;
                S.ColLabels = SplitLines(colLabelsBox.Text);
                Record("column labels", true, colLabelsBox.IsKeyboardFocused);
                UpdateColHeaders();
            };
            rowLabelsBox = LabelsBox(S.RowLabels);
            rowLabelsBox.TextChanged += (s, e) =>
            {
                if (restoring) return;
                S.RowLabels = SplitLines(rowLabelsBox.Text);
                Record("row labels", true, rowLabelsBox.IsKeyboardFocused);
                RequestRebuild();
            };
            // Coming back to a label box later is another step.
            colLabelsBox.LostKeyboardFocus += (s, e) => history.EndBurst();
            rowLabelsBox.LostKeyboardFocus += (s, e) => history.EndBurst();
        }

        /// <summary>One change of a layout option, from its control.</summary>
        /// <param name="burst">Several of these in quick succession (typing, holding a number button) are one undo step.</param>
        void Change(string what, Action set, bool burst = false)
        {
            if (restoring) return;
            set();
            Record(what, burst);
            RequestRebuild();
        }

        int BackgroundIndex() =>
            Math.Max(0, Array.FindIndex(Backgrounds, b => b.Transparent == S.Transparent && (S.Transparent || b.Color == S.Background)));

        /// <summary>Shows the current settings in the controls, without that counting as changes.</summary>
        void ShowSettings()
        {
            restoring = true;
            try
            {
                columnsBox.SetSilently(S.Columns);
                keepCheck.IsChecked = S.KeepPlaces;
                paddingBox.SetSilently(S.Padding);
                bgCombo.SelectedIndex = BackgroundIndex();
                textColorCombo.SelectedIndex = Math.Max(0, Math.Min(3, S.TextColorMode));
                upscaleCheck.IsChecked = S.Upscale;
                rowHeightCombo.SelectedIndex = S.FitRows ? 1 : 0;
                cropCombo.SelectedIndex = CropShapes.Known(S.CropShape);
                detailCombo.SelectedIndex = S.DetailInstead ? 1 : 0;
                detailOutlineCheck.IsChecked = S.DetailOutline;
                ShowDetailState();
                captionsCheck.IsChecked = S.ShowCaptions;
                captionFontBox.SetSilently((int)S.CaptionFont);
                captionLinesBox.SetSilently(S.CaptionLines);
                colLabelsCheck.IsChecked = S.ShowColLabels;
                rowLabelsCheck.IsChecked = S.ShowRowLabels;
                labelFontBox.SetSilently((int)S.LabelFont);
                // Only when it differs: setting the text moves the caret.
                string cols = string.Join(Environment.NewLine, S.ColLabels), rows = string.Join(Environment.NewLine, S.RowLabels);
                if (colLabelsBox.Text != cols) colLabelsBox.Text = cols;
                if (rowLabelsBox.Text != rows) rowLabelsBox.Text = rows;
            }
            finally { restoring = false; }
        }

        // ───────────────────────── empty slots, and keeping rows and columns ─────────────────────────

        int ImageCount => cells.Count(c => !c.IsEmpty);

        /// <summary>
        /// Puts the empty slots at the end right, after a change of the cells: none without Keep rows and columns, and
        /// whole rows with it. A grid without any image left is an empty grid, and a detail goes with the images it was marked for.
        /// </summary>
        void Tidy()
        {
            if (cells.All(c => c.IsEmpty))
            {
                cells.Clear();
                S.Detail = null;
            }
            else if (S.KeepPlaces) while (cells.Count % S.Columns != 0) cells.Add(Cell.Gap());
            else DropLastGaps();
        }

        void DropLastGaps()
        {
            while (cells.Count > 0 && cells[cells.Count - 1].IsEmpty) cells.RemoveAt(cells.Count - 1);
        }

        void SetKeepPlaces(bool on)
        {
            if (restoring) return;
            columnsBox.SetSilently(S.Columns); // a question about the columns that is still to come is off
            S.KeepPlaces = on;
            Tidy();
            Record("keeping rows and columns");
            Rebuild();
        }

        /// <summary>Another number of columns moves images under other labels, so that is asked first: once, when the number has settled.</summary>
        void AskColumnsSoon()
        {
            columnsTimer.Stop();
            columnsTimer.Interval = TimeSpan.FromMilliseconds(AskColumnsMs);
            columnsTimer.Start();
        }

        void AskColumns()
        {
            // Not while the box's button is held down, or another question or window is open: the next tick asks.
            if (Mouse.LeftButton == MouseButtonState.Pressed || ComponentDispatcher.IsThreadModal) return;
            columnsTimer.Stop();
            int v = columnsBox.Value;
            if (closed || v == S.Columns) return; // put back meanwhile, by hand or by an undo
            if (Dialogs.Show(this, "Change the columns?",
                    $"Keep rows and columns is on. With {v} column{(v == 1 ? "" : "s")} the images move to other rows and columns, so they may no longer match their labels. " +
                    "Keep rows and columns is switched off.\n\nChange the columns?",
                    MessageBoxButton.OKCancel, MessageBoxImage.Question, "Change columns") != MessageBoxResult.OK)
            {
                columnsBox.SetSilently(S.Columns);
                return;
            }
            S.Columns = v;
            S.KeepPlaces = false;
            Tidy();
            Record("columns");
            ShowSettings();
            Rebuild();
        }

        // ───────────────────────── undo and remembered options ─────────────────────────

        GridState Snapshot() => new GridState(cells, S, document);

        /// <summary>Makes what was just changed an undo step. Call it after every change of the cells or the settings.</summary>
        void Record(string what, bool burst = false, bool stillTyping = false)
        {
            history.Record(Snapshot(), what, burst ? what : null, stillTyping);
            UpdateTitle();
            RememberSoon();
        }

        internal void Undo() => Step(history.Undo(), "Undid", "Nothing to undo.");
        internal void Redo() => Step(history.Redo(), "Redid", "Nothing to redo.");

        /// <summary>Shows the grid that an undo or redo went to. A load that is still running goes on, and adds its images to it.</summary>
        void Step(string what, string done, string nothing)
        {
            if (what == null)
            {
                statusText.Text = nothing;
                return;
            }
            int sel = SelectedId;
            bool wasEmpty = cells.Count == 0;
            cells.Clear();
            cells.AddRange(history.Current.Cells);
            S = history.Current.CopySettings();
            document = history.Current.Document; // an undo of opening a grid goes back to the file of before
            UpdateTitle();
            selected = IndexOf(sel); // the same tile stays selected, wherever it is now
            if (wasEmpty) autoFit = true;
            unreadable.Clear(); // a file may be back by now
            ShowSettings();
            RememberSoon();
            Rebuild();
            statusText.Text = $"{done}: {what}.";
        }

        /// <summary>The Arrange menu, the same in both looks.</summary>
        internal ContextMenu ArrangeMenu()
        {
            var menu = new ContextMenu();
            MenuItem Add(string name, bool enabled, string tip, Action act)
            {
                var m = new MenuItem { Header = name, IsEnabled = enabled, ToolTip = tip };
                ToolTipService.SetShowOnDisabled(m, true);
                m.Click += (s, e) => act();
                menu.Items.Add(m);
                return m;
            }
            Add("From folders…", true, "Line up the images of several folders in rows or columns", BrowseForFolders);
            Add("Swap rows and columns", CanSwap, RowCount > Limits.Columns ? $"This grid has {RowCount:N0} rows, and a grid has at most {Limits.Columns} columns"
                : "Turn the grid on its side, labels included", SwapRowsAndColumns);
            Add("By numbers in the names…", ImageCount > 1, "Line up the images by what changes in their file names, such as step and sample number", ArrangeByNumbers);
            Add("Text from generation settings…", ImageCount > 0, "Write the seed, steps, model and more under the images, read from what RulZ Studio, ComfyUI or Automatic1111 stored with them", TextFromSettings);
            Add("Sort A–Z", ImageCount > 1 || cells.Any(c => c.IsEmpty), "Sort by file name (img2 before img10) and close the gaps", SortByName);
            return menu;
        }

        /// <summary>The Grid menu, the same in both looks.</summary>
        internal ContextMenu GridMenu()
        {
            MenuItem Item(string name, string what, string keys, Action act)
            {
                var m = new MenuItem { Header = what == null ? name : $"{name}: {what}", InputGestureText = keys, IsEnabled = what != null };
                m.Click += (s, e) => act();
                return m;
            }
            var menu = new ContextMenu();
            menu.Items.Add(Item("Undo", history.UndoName, "Ctrl+Z", Undo));
            menu.Items.Add(Item("Redo", history.RedoName, "Ctrl+Y", Redo));
            void Add(string name, bool enabled, string keys, string tip, Action act)
            {
                var m = new MenuItem { Header = name, InputGestureText = keys, IsEnabled = enabled, ToolTip = tip };
                ToolTipService.SetShowOnDisabled(m, true);
                m.Click += (s, e) => act();
                menu.Items.Add(m);
            }
            Add("Copy grid", cells.Count > 0, "Ctrl+C", $"Copy the finished grid as one image, to paste in another app. A copy has at most {ClipboardImages.MaxCopyPixels / 1_000_000:N0} megapixels", CopyGrid);
            Add("Paste", true, "Ctrl+V", "Add the copied images, or the picture that was copied in another app", Paste);
            Add("Save grid", CanSaveGrid, "Ctrl+S", "Save the grid to a file, to go on with it later. The file remembers where the images are, not the images themselves", SaveGrid);
            Add("Save grid as…", CanSaveGrid, "", "Save the grid to another file", SaveGridAs);
            Add("Open grid…", true, "", "Open a saved grid in place of this one", BrowseForGrid);
            Add("Find missing images…", cells.Any(IsMissing), "", "Look in a folder and its subfolders for the images that weren't found", FindMissingImages);
            return menu;
        }

        /// <summary>Opens the Grid menu under its button.</summary>
        internal ContextMenu ShowGridMenu(UIElement button) => ShowMenu(GridMenu(), button);

        internal ContextMenu ShowArrangeMenu(UIElement button) => ShowMenu(ArrangeMenu(), button);

        static ContextMenu ShowMenu(ContextMenu menu, UIElement button)
        {
            menu.PlacementTarget = button;
            menu.Placement = System.Windows.Controls.Primitives.PlacementMode.Bottom;
            menu.IsOpen = true;
            return menu;
        }

        void RememberSoon()
        {
            rememberTimer.Stop(); // from the last change, so typing or holding a button writes the file once
            rememberTimer.Start();
        }

        /// <summary>Writes the layout options for the next start, if they changed.</summary>
        void RememberLayout()
        {
            rememberTimer.Stop();
            var own = document.FromFile == null ? S : LayoutOptions.Own(S, document.FromFile, document.Usual);
            if (LayoutOptions.Store(own, settings)) settings.Save();
        }

        /// <summary>
        /// Auto-size text &amp; padding: the button in both looks. Sizes set by hand are forgotten, so the next grid gets
        /// sizes of its own again.
        /// </summary>
        internal void AutoSizeNow()
        {
            S.UserSized = false;
            AutoSize();
            Record("auto-size");
            RequestRebuild();
        }

        internal static CheckBox Check(string text, bool value, Action<bool> changed)
        {
            var c = new CheckBox { Content = text, IsChecked = value, Margin = new Thickness(0, 4, 0, 4) };
            c.Checked += (s, e) => changed(true);
            c.Unchecked += (s, e) => changed(false);
            return c;
        }

        static TextBox LabelsBox(List<string> lines) => new TextBox
        {
            AcceptsReturn = true,
            Height = Theme.NewLook ? 120 : 96,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Padding = Theme.NewLook ? new Thickness(10, 8, 10, 8) : new Thickness(3),
            VerticalContentAlignment = VerticalAlignment.Top,
            Text = string.Join(Environment.NewLine, lines),
        };

        static List<string> SplitLines(string text) =>
            text.Replace("\r", "").Split('\n').ToList();

        /// <summary>Scales text and padding to suit the image size so they're readable at 100%.</summary>
        void AutoSize()
        {
            var shown = cells.Where(c => !c.IsEmpty).Select(c => CropShapes.Area(c.Image.PixelW, c.Image.PixelH, S.CropShape)).ToList();
            if (shown.Count == 0) return;
            double cellW = shown.Max(a => a.Width), cellH = shown.Max(a => a.Height);
            int caption = (int)Math.Max(12, Math.Min(600, Math.Round(cellH * 0.05)));
            S.CaptionFont = caption;
            S.LabelFont = Math.Round(caption * 1.25);
            S.Padding = (int)Math.Max(4, Math.Min(1000, Math.Round(Math.Max(cellW, cellH) * 0.03)));
            captionFontBox.SetSilently((int)S.CaptionFont);
            labelFontBox.SetSilently((int)S.LabelFont);
            paddingBox.SetSilently(S.Padding);
        }

        // ───────────────────────── rendering the editor ─────────────────────────

        /// <summary>
        /// Rebuilds once pending input has been handled, so typing in a label box or holding a spin button on a
        /// big grid runs one rebuild for the burst instead of one per keystroke.
        /// </summary>
        void RequestRebuild()
        {
            if (rebuildPending) return;
            rebuildPending = true;
            Dispatcher.BeginInvoke(DispatcherPriority.Background, new Action(() =>
            {
                if (!rebuildPending) return;
                Rebuild();
                history.KeepBurst(); // a held button waits for a big grid's rebuild: that is no pause
            }));
        }

        void Rebuild()
        {
            rebuildPending = false;
            if (selected >= cells.Count) selected = -1;
            DropPictures();
            // The tiles are about to be replaced, so a tile being pressed or dragged would point at the wrong image
            // (or past the end) once images finish loading or one is removed.
            if (dragIndex >= 0) EndDrag();
            layout = GridLayout.Compute(S, cells);
            // The picture elements and the headers are kept and put right below: making hundreds of new ones took most of
            // a rebuild. Everything after them (file names, outlines) is made again.
            bool any = cells.Count > 0;
            int keptEnd = tileImages.Count + detailImages.Count + colHeaders.Count + rowHeaders.Count;
            canvas.Children.RemoveRange(keptEnd, canvas.Children.Count - keptEnd);
            Trim(rowHeaders, tileImages.Count + detailImages.Count + colHeaders.Count, any && S.ShowRowLabels ? layout.Rows : 0);
            Trim(colHeaders, tileImages.Count + detailImages.Count, any && S.ShowColLabels ? layout.Cols : 0);
            Trim(detailImages, tileImages.Count, layout.DetailUnder ? cells.Count : 0);
            Trim(tileImages, 0, cells.Count);
            selRect = dropMarker = fileDropMarker = null;
            gapLayer = null;
            outlineLayer = null;
            ghost = null;
            ghostAt = null;
            ScheduleSharpen();

            bool empty = cells.Count == 0;
            ui.EmptyHint.Visibility = empty ? Visibility.Visible : Visibility.Collapsed;
            canvasHolder.Visibility = empty ? Visibility.Collapsed : Visibility.Visible;
            UpdateInfo();
            ShowDetailState();
            if (empty)
            {
                UpdateSelection(); // nothing is selected any more: the layout turns Remove off
                return;
            }

            canvas.Width = layout.Width;
            canvas.Height = layout.Height;
            canvas.Background = S.Transparent ? CheckerBrush() : Ui.Frozen(S.Background);
            var textColor = S.ResolveTextColor();
            if (textBrush == null || textBrush.Color != textColor) textBrush = Ui.Frozen(textColor);

            for (int i = 0; i < cells.Count; i++)
            {
                var parts = PartsOf(i);
                PlacePicture(tileImages, 0, i, parts, 0);
                if (layout.DetailUnder) PlacePicture(detailImages, tileImages.Count, i, parts, 1);
            }
            int pictures = tileImages.Count + detailImages.Count;

            if (S.ShowColLabels)
                for (int c = 0; c < layout.Cols; c++) PlaceHeader(colHeaders, pictures, true, c, layout.ColHeaderRect(c));

            if (S.ShowRowLabels)
                for (int r = 0; r < layout.Rows; r++)
                {
                    var hr = layout.RowHeaderRect(r);
                    double lineH = layout.LabelLineH;
                    PlaceHeader(rowHeaders, pictures + colHeaders.Count, false, r,
                        new Rect(hr.X, hr.Y + (hr.Height - lineH) / 2, hr.Width, lineH));
                }

            if (layout.DetailUnder && S.DetailOutline)
                canvas.Children.Add(outlineLayer = new OutlineLayer(layout, cells.ToArray(), id => thumbs.ContainsKey(id)));
            // The texts under the images are drawn in one pass, the way the export draws them: one TextBlock per tile made
            // a rebuild of a few hundred images take several times longer.
            if (S.ShowCaptions)
                canvas.Children.Add(new CaptionLayer(layout, cells.Select(c => c.Caption).ToArray(), S.CaptionFont, textBrush));
            if (cells.Any(c => c.IsEmpty))
                canvas.Children.Add(gapLayer = new GapLayer(layout, Enumerable.Range(0, cells.Count).Where(i => cells[i].IsEmpty).ToArray(), textColor, Zoom));

            UpdateSelection();
            if (autoFit) FitZoom(); else UpdateStrokes();
            LoadPreviews();
        }

        /// <summary>
        /// Puts the picture element of one part of a tile right, making it first if the list (from canvas child <paramref name="at"/>)
        /// has none for the tile yet.
        /// </summary>
        void PlacePicture(List<Image> list, int at, int i, PicturePart[] parts, int n)
        {
            Image img;
            if (i < list.Count) img = list[i];
            else
            {
                img = new Image { Stretch = Stretch.Fill };
                RenderOptions.SetBitmapScalingMode(img, BitmapScalingMode.HighQuality);
                list.Add(img);
                canvas.Children.Insert(at + i, img);
            }
            var r = n < parts.Length ? parts[n].At : layout.CellRect(i); // an empty slot: there is no picture in it
            img.Source = SourceFor(i, parts, n);
            img.Width = r.Width;
            img.Height = r.Height;
            Canvas.SetLeft(img, r.X);
            Canvas.SetTop(img, r.Y);
        }

        /// <summary>Drops the elements past the first <paramref name="keep"/> of a list whose first one is the canvas's child number <paramref name="at"/>.</summary>
        void Trim<T>(List<T> list, int at, int keep) where T : UIElement
        {
            int extra = list.Count - keep;
            if (extra <= 0) return;
            canvas.Children.RemoveRange(at + keep, extra);
            list.RemoveRange(keep, extra);
        }

        /// <summary>A column label changes nothing but its header (and the saved size), so the grid isn't rebuilt for it.</summary>
        void UpdateColHeaders()
        {
            if (rebuildPending || cells.Count == 0) return; // a rebuild that is waiting, or the next one, shows it
            for (int c = 0; c < colHeaders.Count; c++) SetHeaderText(colHeaders[c], true, c);
            UpdateInfo();
        }

        void SetHeaderText(TextBlock tb, bool isColumn, int index)
        {
            string text = isColumn ? S.ColLabel(index) : S.RowLabel(index);
            bool isEmpty = text.Length == 0;
            tb.Text = isEmpty ? $"{(isColumn ? "Column" : "Row")} {index + 1}" : text;
            tb.FontStyle = isEmpty ? FontStyles.Italic : FontStyles.Normal;
            tb.Opacity = isEmpty ? 0.3 : 1; // placeholders are on-screen only, never exported
        }

        /// <summary>Puts a row's or column's header right, making it first if the list (from canvas child <paramref name="at"/>) has none yet.</summary>
        void PlaceHeader(List<TextBlock> list, int at, bool isColumn, int index, Rect r)
        {
            bool isNew = index == list.Count;
            var tb = isNew ? NewHeader(isColumn, index) : list[index];
            tb.Width = r.Width;
            tb.Height = r.Height;
            tb.FontSize = S.LabelFont;
            tb.Foreground = textBrush;
            SetHeaderText(tb, isColumn, index);
            Canvas.SetLeft(tb, r.X);
            Canvas.SetTop(tb, r.Y);
            if (!isNew) return;
            list.Add(tb);
            canvas.Children.Insert(at + index, tb);
        }

        static readonly FontFamily HeaderFont = new FontFamily("Segoe UI");

        TextBlock NewHeader(bool isColumn, int index)
        {
            var tb = new TextBlock
            {
                FontFamily = HeaderFont,
                FontWeight = FontWeights.SemiBold,
                TextAlignment = isColumn ? TextAlignment.Center : TextAlignment.Right,
                TextTrimming = TextTrimming.CharacterEllipsis,
                Background = Brushes.Transparent,
                Cursor = Cursors.Hand,
                ToolTip = $"Double-click to edit {(isColumn ? "column" : "row")} {index + 1} label",
            };
            tb.MouseLeftButtonDown += (s, e) =>
            {
                e.Handled = true;
                if (e.ClickCount == 2) EditLabel(isColumn, index);
            };
            return tb;
        }

        void EditLabel(bool isColumn, int index)
        {
            var current = isColumn ? S.ColLabel(index) : S.RowLabel(index);
            var result = InputDialog.Ask(this, "Edit label",
                $"{(isColumn ? "Column" : "Row")} {index + 1} label:", current);
            if (result == null) return;

            var list = new List<string>(isColumn ? S.ColLabels : S.RowLabels);
            while (list.Count <= index) list.Add("");
            list[index] = result.Replace("\r", "").Replace("\n", " ");
            while (list.Count > 0 && list[list.Count - 1].Trim().Length == 0) list.RemoveAt(list.Count - 1);
            history.EndBurst(); // a step of its own, apart from anything typed in the box
            (isColumn ? colLabelsBox : rowLabelsBox).Text = string.Join(Environment.NewLine, list);
            history.EndBurst();
        }

        Brush CheckerBrush()
        {
            double size = Math.Max(8, Math.Max(layout.Width, layout.Height) / 80);
            var g = new DrawingGroup();
            g.Children.Add(new GeometryDrawing(Brushes.White, null, new RectangleGeometry(new Rect(0, 0, 2, 2))));
            var gray = Ui.Frozen(Color.FromRgb(0xDD, 0xDD, 0xDD));
            g.Children.Add(new GeometryDrawing(gray, null, new RectangleGeometry(new Rect(0, 0, 1, 1))));
            g.Children.Add(new GeometryDrawing(gray, null, new RectangleGeometry(new Rect(1, 1, 1, 1))));
            return new DrawingBrush(g)
            {
                TileMode = TileMode.Tile,
                Viewport = new Rect(0, 0, size * 2, size * 2),
                ViewportUnits = BrushMappingMode.Absolute,
            };
        }

        void UpdateInfo()
        {
            if (cells.Count == 0)
            {
                ui.ShowInfo(null);
                return;
            }
            // The saved image can be smaller than the editor's canvas: empty label sets take no space in it.
            var saved = S.ForExport(cells.Count);
            ui.ShowInfo(new GridInfo
            {
                Count = ImageCount,
                Gaps = cells.Count(c => c.IsEmpty),
                Cols = layout.Cols,
                Rows = layout.Rows,
                CellW = layout.CellW,
                CellH = layout.HighestRowHeight,
                LowH = layout.LowestRowHeight,
                SavedW = layout.Width - (saved.ShowRowLabels ? 0 : layout.RowHeaderW),
                SavedH = layout.Height - (saved.ShowColLabels ? 0 : layout.ColHeaderH),
            });
        }

        // ───────────────────────── zoom ─────────────────────────

        double Zoom => zoom;

        /// <summary>
        /// The new look draws the whole window at its page size, so the grid's own scale makes up for it: 100% stays
        /// one image pixel per screen pixel (at Windows' 100%) in both looks.
        /// </summary>
        static double PageScale => Theme.NewLook ? Theme.Page : 1;

        const double ManualMinZoom = 0.01;

        /// <summary>The furthest out the grid zooms: 1%, or less when a huge grid needs that to be seen whole.</summary>
        double MinZoom => Math.Min(ManualMinZoom, FitScale());

        /// <summary>The zoom that shows the whole grid; 1 while there is no grid or no room to show it in.</summary>
        double FitScale()
        {
            if (layout == null || cells.Count == 0) return 1;
            double vw = scroller.ActualWidth - 64, vh = scroller.ActualHeight - 64;
            if (vw <= 0 || vh <= 0) return 1;
            return Math.Min(vw / layout.Width, vh / layout.Height) * PageScale;
        }

        void ApplyZoom()
        {
            zoomT.ScaleX = zoomT.ScaleY = zoom / PageScale;
            suppressZoom = true;
            zoomSlider.Minimum = Math.Log(Math.Min(zoom, MinZoom));
            zoomSlider.Value = Math.Log(zoom);
            suppressZoom = false;
            zoomText.Text = (zoom * 100).ToString(zoom < 0.01 ? "0.##" : "0.#") + "%";
            UpdateStrokes();
            ScheduleSharpen();
        }

        void SetZoom(double z, bool fromUser)
        {
            zoom = Math.Max(MinZoom, Math.Min(4, z));
            if (fromUser) autoFit = false;
            ApplyZoom();
        }

        /// <summary>Fit: the whole grid in view, and kept so as the window changes size.</summary>
        internal void FitNow()
        {
            autoFit = true;
            FitZoom();
        }

        /// <summary>100%: one image pixel per screen pixel.</summary>
        internal void ZoomActualSize() => SetZoom(1, true);

        void FitZoom()
        {
            if (layout == null || cells.Count == 0 || scroller.ActualWidth <= 64 || scroller.ActualHeight <= 64) return;
            SetZoom(Math.Min(1, FitScale()), false);
        }

        void Scroller_PreviewMouseWheel(object sender, MouseWheelEventArgs e)
        {
            if ((Keyboard.Modifiers & ModifierKeys.Control) == 0) return;
            SetZoom(Zoom * (e.Delta > 0 ? 1.15 : 1 / 1.15), true);
            e.Handled = true;
        }

        /// <summary>Keeps selection/drop outlines a constant on-screen thickness regardless of zoom.</summary>
        void UpdateStrokes()
        {
            double t = 3 / Zoom;
            if (selRect != null)
            {
                selRect.StrokeThickness = t;
                PositionSelection();
            }
            if (dropMarker != null) dropMarker.StrokeThickness = t;
            if (gapLayer != null) gapLayer.Zoom = Zoom;
        }

        // ───────────────────────── sharper tiles when zoomed in ─────────────────────────
        // Each image keeps only a small preview (ImageLoader.ThumbSide). Tiles near the visible area that are shown
        // bigger than their preview get a sharper copy loaded in the background; the copy is dropped again when
        // the tile scrolls away or shrinks, so memory stays around one screenful. Images are loaded whole, so with a crop or
        // a detail that shows little of each it could be many times that: then SharpBytes is the limit.

        /// <summary>The most that the sharp copies take together where parts of images are shown; the ones furthest from the middle keep their preview.</summary>
        internal static long SharpBytes = 512L << 20;

        /// <summary>With headroom, so the next few zoom steps don't each need a reload.</summary>
        static int SharpWidth(int need, ImageRecord image) => Math.Min(image.PixelW, (int)Math.Ceiling(need * 1.5));

        void ScheduleSharpen()
        {
            sharpenTimer.Stop();
            sharpenTimer.Start();
        }

        /// <summary>
        /// Notes a picture the grid no longer uses. WPF bitmaps can't be disposed: their memory goes with the next garbage
        /// collection, and an app that sits idle after Clear All or zooming out may have none for a long time.
        /// </summary>
        void LetGo(BitmapSource bmp)
        {
            if (bmp == null) return;
            letGo += (long)bmp.PixelWidth * bmp.PixelHeight * bmp.Format.BitsPerPixel / 8;
            if (letGo < GiveBackBytes) return; // not worth a collection yet
            giveBackTimer.Stop(); // from the last one, so a burst of zooming or scrolling ends in one collection
            giveBackTimer.Start(); // and after the window has been drawn without them, which is when WPF lets go too
        }

        void GiveBack()
        {
            giveBackTimer.Stop();
            letGo = 0;
            Task.Run(() => { GC.Collect(); GC.WaitForPendingFinalizers(); });
        }

        // ───────────────────────── the tiles' pictures ─────────────────────────

        int IndexOf(int id) => id == 0 ? -1 : cells.FindIndex(c => c.Id == id);
        int SelectedId => selected >= 0 && selected < cells.Count ? cells[selected].Id : 0; // 0: none; ids start at 1

        /// <summary>
        /// The pieces of a tile's picture, each in a picture element of its own: the first in <see cref="tileImages"/> and the one
        /// under it, if any, in <see cref="detailImages"/>. None for an empty slot.
        /// </summary>
        PicturePart[] PartsOf(int i) => layout.Parts(i, cells[i].Image?.PixelW ?? 0, cells[i].Image?.PixelH ?? 0);

        /// <summary>All of a tile's picture, from its first part to its last.</summary>
        static Rect Around(PicturePart[] parts)
        {
            var r = parts[0].At;
            for (int n = 1; n < parts.Length; n++) r.Union(parts[n].At);
            return r;
        }

        /// <summary>
        /// What one part of a tile shows: its piece of the sharp copy or of the preview, or a placeholder until that is loaded
        /// again. Nothing in an empty slot.
        /// </summary>
        ImageSource SourceFor(int i, PicturePart[] parts, int n)
        {
            if (n >= parts.Length) return null;
            int id = cells[i].Id;
            var elements = n == 0 ? tileImages : detailImages;
            if (sharp.TryGetValue(id, out var b) || thumbs.TryGetValue(id, out b)) return parts[n].From(b, i < elements.Count ? elements[i].Source : null);
            unreadable.TryGetValue(id, out string why);
            if (cells[i].Image.Refused) why = NetworkImage;
            return Placeholder(parts[n].At.Width, parts[n].At.Height, n == 0 ? why : null); // once is enough
        }

        void RefreshTile(int id)
        {
            int i = IndexOf(id);
            if (i < 0 || i >= tileImages.Count) return;
            var parts = PartsOf(i);
            tileImages[i].Source = SourceFor(i, parts, 0);
            if (i < detailImages.Count) detailImages[i].Source = SourceFor(i, parts, 1);
        }

        /// <summary>A plain tile in the theme's colours, with what is wrong with its file, if anything is.</summary>
        static ImageSource Placeholder(double w, double h, string text)
        {
            var g = new DrawingGroup();
            using (var dc = g.Open())
            {
                dc.DrawRectangle(Ui.Frozen(Theme.Current.Control), null, new Rect(0, 0, w, h));
                if (text != null)
                {
                    double size = Math.Max(1, Math.Min(10000, Math.Min(w / 10, h / 3))); // in step with the tile, so it can be read at any zoom that shows it; WPF has no text over 35,000
                    var ft = TextMetrics.Line(text, size, false, Ui.Frozen(Theme.Current.Dim), w, TextAlignment.Center);
                    dc.DrawText(ft, new Point(0, (h - ft.Height) / 2));
                }
            }
            var image = new DrawingImage(g);
            image.Freeze();
            return image;
        }

        /// <summary>Lets go of the previews of cells that are no longer on the grid.</summary>
        void DropPictures()
        {
            var here = new HashSet<int>(cells.Select(c => c.Id));
            foreach (int id in thumbs.Keys.Where(k => !here.Contains(k)).ToList())
            {
                LetGo(thumbs[id]);
                thumbs.Remove(id);
            }
            foreach (int id in unreadable.Keys.Where(k => !here.Contains(k)).ToList()) unreadable.Remove(id);
        }

        /// <summary>
        /// Loads the previews that an undo or a grid file brought back tiles for, a few at a time in the background, in the grid's order.
        /// Each one that ends starts the next, so tiles removed meanwhile are never loaded.
        /// </summary>
        void LoadPreviews()
        {
            if (closed) return;
            foreach (var c in cells)
            {
                if (previewsLoading.Count >= MaxPreviewLoads) return;
                if (c.IsEmpty || c.Image.Refused || thumbs.ContainsKey(c.Id) || unreadable.ContainsKey(c.Id) || !previewsLoading.Add(c.Id)) continue;
                int id = c.Id;
                var image = c.Image;
                Renderer.RunSta(() =>
                {
                    BitmapSource bmp = null;
                    string why = null;
                    int orientation = 1;
                    try { (bmp, orientation) = PreviewLoad(image); }
                    catch (ShapeChangedException) { why = ShapeChanged; }
                    catch (Exception) { why = Disk.Exists(image.Path) ? "Can't be opened" : NotFound; }
                    Dispatcher.BeginInvoke(new Action(() => PreviewLoaded(id, orientation, bmp, why)));
                    return true;
                });
            }
        }

        /// <summary>A preview from the file as it is now, with the orientation it was turned by.</summary>
        internal static (BitmapSource bmp, int orientation) LoadPreview(ImageRecord image)
        {
            int orientation = ImageLoader.CurrentOrientation(image.Path, image.PixelW, image.PixelH);
            return (ImageLoader.Load(image.Path, orientation, ImageLoader.PreviewWidth(image.PixelW, image.PixelH)), orientation);
        }

        void PreviewLoaded(int id, int orientation, BitmapSource bmp, string why)
        {
            previewsLoading.Remove(id);
            if (closed) return;
            if (bmp != null && orientation != 1) LetGo(bmp); // turning it left the unturned one behind, as big
            if (IndexOf(id) < 0 || thumbs.ContainsKey(id)) LetGo(bmp); // removed again meanwhile
            else
            {
                if (bmp != null) thumbs[id] = bmp;
                else unreadable[id] = why;
                RefreshTile(id);
                outlineLayer?.InvalidateVisual(); // the area can be shown on it now
                ScheduleSharpen();
            }
            LoadPreviews();
        }

        void RefreshSharpness()
        {
            sharpenTimer.Stop();
            var want = new Dictionary<int, int>(); // cell id → the width its image needs for the tile on screen, in device pixels
            var distance = new Dictionary<int, double>(); // cell id → how far from the middle of the view; the ones out of view last
            if (layout != null && cells.Count > 0 && canvasHolder.IsVisible && scroller.ViewportWidth > 0)
            {
                Rect view;
                try
                {
                    view = scroller.TransformToDescendant(canvas)
                        .TransformBounds(new Rect(0, 0, scroller.ViewportWidth, scroller.ViewportHeight));
                }
                catch (InvalidOperationException) { return; }
                var inView = view;
                view.Inflate(view.Width * 0.25, view.Height * 0.25); // load a little ahead of scrolling
                double dpi = VisualTreeHelper.GetDpi(this).DpiScaleX;
                for (int i = 0; i < cells.Count; i++)
                {
                    if (cells[i].IsEmpty) continue;
                    var parts = PartsOf(i);
                    var r = Around(parts);
                    var image = cells[i].Image;
                    if (!r.IntersectsWith(view) || !thumbs.TryGetValue(cells[i].Id, out var thumb) || thumb.PixelWidth >= image.PixelW) continue;
                    int need = parts.Max(p => p.WidthToLoad(p.At.Width * Zoom * dpi)); // of the whole image, as that is what is loaded
                    // A full-size copy is as sharp as the tile gets, even shown bigger than that; asking for more made
                    // every scroll or zoom reload it.
                    if (need <= thumb.PixelWidth) continue;
                    want[cells[i].Id] = need;
                    double dx = r.X + r.Width / 2 - inView.X - inView.Width / 2, dy = r.Y + r.Height / 2 - inView.Y - inView.Height / 2;
                    distance[cells[i].Id] = dx * dx + dy * dy + (r.IntersectsWith(inView) ? 0 : 1e18);
                }
            }

            if (S.CropShape != 0 || S.Detail != null)
            {
                long left = SharpBytes;
                bool first = true; // always gets its copy, however big
                foreach (int id in want.Keys.OrderBy(k => distance[k]).ToList())
                {
                    var image = cells[IndexOf(id)].Image;
                    left -= Renderer.BytesOf(image.PixelW, image.PixelH, SharpWidth(want[id], image));
                    if (left < 0 && !first) want.Remove(id);
                    first = false;
                }
            }

            wanted = want;
            foreach (int id in sharp.Keys.Where(k => !want.ContainsKey(k)).ToList())
            {
                LetGo(sharp[id]);
                sharp.Remove(id);
                RefreshTile(id);
            }

            // Load with headroom; swap a copy that's far bigger
            // than needed (after zooming out a lot) for a smaller one. The tiles in view come first, from the middle out.
            var jobs = want
                .Where(kv => !sharp.TryGetValue(kv.Key, out var b) || b.PixelWidth < kv.Value || b.PixelWidth > kv.Value * 4)
                .OrderBy(kv => distance[kv.Key])
                .Select(kv => (id: kv.Key, image: cells[IndexOf(kv.Key)].Image, need: kv.Value))
                .Select(j => (j.id, j.image, width: SharpWidth(j.need, j.image)))
                .ToList();
            sharpenCancel?.Cancel(); // a running batch stops before its next image
            sharpenCancel = null;
            if (sharpenBusy)
            {
                // Never a second worker alongside the first (each decodes whole photos, so they pile up in memory and
                // decode the same image again and again): start again when the running one ends.
                sharpenRefreshNeeded = true;
                return;
            }
            if (jobs.Count == 0 || closed) return;
            var cts = sharpenCancel = new CancellationTokenSource();
            var cancel = cts.Token;
            sharpenBusy = true;
            Renderer.RunSta(() =>
            {
                try
                {
                    foreach (var (id, image, width) in jobs)
                    {
                        if (cancel.IsCancellationRequested) break;
                        BitmapSource bmp;
                        int orientation;
                        try { bmp = SharpenLoad(image.Path, orientation = ImageLoader.CurrentOrientation(image.Path, image.PixelW, image.PixelH), width >= image.PixelW ? 0 : width); }
                        catch (Exception) { continue; } // moved, unreadable or cropped since it was added: keep the preview
                        Dispatcher.BeginInvoke(new Action(() =>
                        {
                            // A decode that was cancelled while it ran is still good if the latest view wants this tile
                            // at about this size; otherwise it's dropped.
                            if (closed) return;
                            if (orientation != 1) LetGo(bmp); // turning it left the unturned one behind, as big
                            if (IndexOf(id) < 0 || !wanted.TryGetValue(id, out int need) || bmp.PixelWidth < need || bmp.PixelWidth > need * 4)
                            {
                                LetGo(bmp);
                                return;
                            }
                            if (sharp.TryGetValue(id, out var old)) LetGo(old);
                            sharp[id] = bmp;
                            RefreshTile(id);
                        }));
                    }
                }
                finally { Dispatcher.BeginInvoke(new Action(SharpenEnded)); } // after the results above, which queue first
                return true;
            });
        }

        void SharpenEnded()
        {
            sharpenBusy = false;
            if (!sharpenRefreshNeeded || closed) return;
            sharpenRefreshNeeded = false;
            RefreshSharpness();
        }

        // ───────────────────────── selection ─────────────────────────

        void Select(int idx)
        {
            if (idx < 0 && selected >= 0) statusText.Text = StartHint; // it named the tile that was selected
            selected = idx;
            UpdateSelection();
        }

        void UpdateSelection()
        {
            ui?.OnSelectionChanged(selected >= 0);
            ShowSelection();
            if (selected < 0) return;
            var image = cells[selected].Image;
            if (image == null)
            {
                statusText.Text = $"Selected: the empty slot in row {selected / layout.Cols + 1}, column {selected % layout.Cols + 1}. Drop an image on it to fill it.";
                return;
            }
            statusText.Text = $"Selected: {image.Name}  ({image.PixelW} × {image.PixelH} px)  —  {image.Path}";
        }

        bool focusedByKeys; // the grid has the focus, and it came from the keyboard

        /// <summary>
        /// The red outline around the selected tile. It is the sign of the keyboard focus too, so it goes around the whole
        /// grid when the focus is there with no tile selected.
        /// </summary>
        void ShowSelection()
        {
            if (cells.Count == 0 || dragging || (selected < 0 && !focusedByKeys))
            {
                if (selRect != null) selRect.Visibility = Visibility.Collapsed;
                return;
            }
            if (selRect == null)
            {
                selRect = new Rectangle { Stroke = Ui.Red, IsHitTestVisible = false };
                Panel.SetZIndex(selRect, 50);
                canvas.Children.Add(selRect);
            }
            selRect.Visibility = Visibility.Visible;
            selRect.StrokeThickness = 3 / Zoom;
            PositionSelection();
        }

        void PositionSelection()
        {
            if (selected >= 0)
            {
                PositionOutline(selRect, selected, selRect.StrokeThickness);
                return;
            }
            selRect.Width = layout.Width;
            selRect.Height = layout.Height;
            Canvas.SetLeft(selRect, 0);
            Canvas.SetTop(selRect, 0);
        }

        /// <summary>Opens the right-click menu of the selected tile, on that tile.</summary>
        bool OpenTileMenu()
        {
            if (dragIndex >= 0 || selected < 0 || cells.Count == 0) return false;
            canvas.BringIntoView(layout.SlotRect(selected));
            canvas.UpdateLayout(); // scrolled before the menu is placed on the tile
            var menu = TileMenu(cells[selected]);
            menu.PlacementTarget = canvas;
            menu.Placement = PlacementMode.Relative;
            menu.PlacementRectangle = layout.SlotRect(selected);
            menu.IsOpen = true;
            return true;
        }

        /// <summary>The arrow keys, Home and End select a tile, with Alt they move it; Shift+F10 opens its right-click menu, as the Menu key does.</summary>
        void Canvas_KeyDown(object sender, KeyEventArgs e)
        {
            if (dragIndex >= 0 || cells.Count == 0) return;
            if (e.Key == Key.System && e.SystemKey == Key.F10 && Keyboard.Modifiers == ModifierKeys.Shift)
            {
                e.Handled = OpenTileMenu();
                return;
            }
            // With Alt held the key arrives as Key.System.
            if (e.Key == Key.System && Keyboard.Modifiers == ModifierKeys.Alt && IsArrow(e.SystemKey))
            {
                if (selected >= 0 && selected < cells.Count) MoveBy(cells[selected].Id, e.SystemKey);
                movedWithAlt = e.Handled = true;
                return;
            }
            if (Keyboard.Modifiers != ModifierKeys.None) return;
            int last = cells.Count - 1, to;
            if (e.Key == Key.Home) to = 0;
            else if (e.Key == Key.End) to = last;
            else if (IsArrow(e.Key)) to = selected < 0 ? 0 : Neighbour(selected, e.Key);
            else return;
            var slot = layout.SlotRect(to);
            // No tile that way, and this one is larger than the view: the arrow keys scroll it.
            if (to == selected && e.Key != Key.Home && e.Key != Key.End
                && (slot.Width * Zoom > scroller.ViewportWidth || slot.Height * Zoom > scroller.ViewportHeight)) return;
            if (to != selected) Select(to);
            canvas.BringIntoView(slot);
            e.Handled = true;
        }

        static bool IsArrow(Key key) => key == Key.Left || key == Key.Right || key == Key.Up || key == Key.Down;

        /// <summary>The slot an arrow key leads to from a slot; the slot itself where there is none that way.</summary>
        int Neighbour(int idx, Key way)
        {
            int last = cells.Count - 1, cols = layout.Cols;
            switch (way)
            {
                case Key.Left: return Math.Max(0, idx - 1);
                case Key.Right: return Math.Min(last, idx + 1);
                case Key.Up: return idx >= cols ? idx - cols : idx;
                // Above the end of a shorter last row, down goes to its last tile.
                case Key.Down: return idx / cols < last / cols ? Math.Min(last, idx + cols) : idx;
                default: return idx;
            }
        }

        /// <summary>Moves an image one slot over, as dragging its tile there does (Alt+arrow keys, and the tile's menu).</summary>
        void MoveBy(int id, Key way)
        {
            int from = IndexOf(id);
            if (dragIndex >= 0 || from < 0 || cells[from].IsEmpty) return; // as with the mouse: an empty slot is not dragged
            int target = Neighbour(from, way);
            if (target == from) return;
            MoveTile(from, target);
            canvas.UpdateLayout();
            canvas.BringIntoView(layout.SlotRect(selected));
        }

        void PositionOutline(Rectangle rect, int idx, double thickness)
        {
            if (idx < 0 || layout == null) return;
            var r = layout.SlotRect(idx);
            r.Inflate(thickness + 2 / Zoom, thickness + 2 / Zoom);
            rect.Width = r.Width;
            rect.Height = r.Height;
            Canvas.SetLeft(rect, r.X);
            Canvas.SetTop(rect, r.Y);
        }

        // ───────────────────────── drag to rearrange ─────────────────────────

        void Canvas_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
        {
            canvas.Focus();
            focusedByKeys = false; // it may have had the focus already
            var at = e.GetPosition(canvas);
            int idx = layout.HitTest(at);
            Select(idx);
            if (idx < 0 || cells[idx].IsEmpty) return; // an empty slot has no text, and nothing to drag
            if (e.ClickCount == 2 && layout.CaptionAt(at) == idx)
            {
                // Before the press can start a drag: the dialog takes the mouse, so its end would never be seen here.
                e.Handled = true;
                EditText(cells[idx].Id);
                return;
            }
            dragIndex = idx;
            dragStart = e.GetPosition(this);
            canvas.CaptureMouse();
        }

        void Canvas_MouseMove(object sender, MouseEventArgs e)
        {
            if (dragIndex < 0 || e.LeftButton != MouseButtonState.Pressed) return;
            if (!dragging)
            {
                if ((e.GetPosition(this) - dragStart).Length < 6) return;
                BeginDrag();
            }

            var p = e.GetPosition(canvas);
            ghostAt.X = p.X - ghost.Width / 2;
            ghostAt.Y = p.Y - ghost.Height / 2;
            int target = layout.DropIndex(p, cells.Count - 1);
            PositionOutline(dropMarker, target, dropMarker.StrokeThickness);
            AutoScroll(e.GetPosition(scroller));
        }

        void BeginDrag()
        {
            dragging = true;
            var parts = PartsOf(dragIndex);
            var r = Around(parts);
            ghost = new Image
            {
                Source = GhostPicture(dragIndex, parts),
                Width = r.Width * 0.6,
                Height = r.Height * 0.6,
                Stretch = Stretch.Fill,
                Opacity = 0.75,
                IsHitTestVisible = false,
                RenderTransform = ghostAt = new TranslateTransform(),
            };
            Panel.SetZIndex(ghost, 100);
            canvas.Children.Add(ghost);

            dropMarker = NewDropMarker();
            canvas.Children.Add(dropMarker);
            tileImages[dragIndex].Opacity = Dimmed;
            if (dragIndex < detailImages.Count) detailImages[dragIndex].Opacity = Dimmed;
            if (outlineLayer != null) outlineLayer.DimmedSlot = dragIndex;
            if (selRect != null) selRect.Visibility = Visibility.Collapsed;
            Cursor = Cursors.SizeAll;
        }

        internal const double Dimmed = 0.3; // how much of a tile stays in its place while it is dragged

        /// <summary>What is dragged: the tile's preview, with its detail under it if it has one there.</summary>
        ImageSource GhostPicture(int i, PicturePart[] parts)
        {
            bool loaded = thumbs.TryGetValue(cells[i].Id, out var thumb);
            ImageSource Of(int n) => loaded ? parts[n].From(thumb) : SourceFor(i, parts, n);
            if (parts.Length == 1) return Of(0);
            var g = new DrawingGroup();
            using (var dc = g.Open())
            {
                for (int n = 0; n < parts.Length; n++) dc.DrawImage(Of(n), parts[n].At);
                if (loaded) DetailArea.DrawOutline(dc, layout, i, cells[i].Image.PixelW, cells[i].Image.PixelH);
            }
            var both = new DrawingImage(g);
            both.Freeze();
            return both;
        }

        /// <summary>The dashed red slot outline shown where a dragged tile or dropped files will go.</summary>
        Rectangle NewDropMarker()
        {
            var r = new Rectangle
            {
                Stroke = Ui.Red,
                StrokeThickness = 3 / Zoom,
                StrokeDashArray = new DoubleCollection { 3, 2 },
                Fill = Ui.Frozen(Color.FromArgb(0x30, 237, 0, 13)),
                IsHitTestVisible = false,
            };
            Panel.SetZIndex(r, 90);
            return r;
        }

        void AutoScroll(Point p)
        {
            const double edge = 40, step = 25;
            if (p.X < edge) scroller.ScrollToHorizontalOffset(scroller.HorizontalOffset - step);
            else if (p.X > scroller.ViewportWidth - edge) scroller.ScrollToHorizontalOffset(scroller.HorizontalOffset + step);
            if (p.Y < edge) scroller.ScrollToVerticalOffset(scroller.VerticalOffset - step);
            else if (p.Y > scroller.ViewportHeight - edge) scroller.ScrollToVerticalOffset(scroller.VerticalOffset + step);
        }

        void Canvas_MouseLeftButtonUp(object sender, MouseButtonEventArgs e)
        {
            if (dragIndex < 0) return;
            int from = dragIndex;
            bool wasDragging = dragging;
            int target = layout.DropIndex(e.GetPosition(canvas), cells.Count - 1);
            EndDrag();
            if (wasDragging && target != from) MoveTile(from, target);
        }

        /// <summary>
        /// Moves an image to another slot. The ones between shift along, but not when it goes to an empty slot, which it
        /// swaps places with, or when the grid keeps its rows and columns: then two images swap too.
        /// </summary>
        void MoveTile(int from, int target)
        {
            Cell cell = cells[from], other = cells[target];
            if (other.IsEmpty || S.KeepPlaces)
            {
                cells[target] = cell;
                cells[from] = other;
            }
            else
            {
                cells.RemoveAt(from);
                cells.Insert(target, cell);
            }
            Tidy();
            selected = target;
            Record("move");
            Rebuild();
            statusText.Text = S.KeepPlaces && !other.IsEmpty ? $"Swapped \"{cell.Image.Name}\" and \"{other.Image.Name}\"."
                : $"Moved \"{cell.Image.Name}\" to position {target + 1}.";
        }

        void EndDrag()
        {
            dragIndex = -1;
            dragging = false;
            Cursor = loading > 0 ? Cursors.Wait : null;
            if (ghost != null) { canvas.Children.Remove(ghost); ghost = null; ghostAt = null; }
            if (dropMarker != null) { canvas.Children.Remove(dropMarker); dropMarker = null; }
            foreach (var img in tileImages.Concat(detailImages)) img.Opacity = 1;
            if (outlineLayer != null) outlineLayer.DimmedSlot = -1;
            if (canvas.IsMouseCaptured) canvas.ReleaseMouseCapture();
            UpdateSelection();
        }

        void Canvas_MouseRightButtonUp(object sender, MouseButtonEventArgs e)
        {
            int idx = layout.HitTest(e.GetPosition(canvas));
            if (idx < 0) return;
            Select(idx);
            TileMenu(cells[idx]).IsOpen = true;
            e.Handled = true;
        }

        /// <summary>The right-click menu of a tile. The images can change while it is open, so its actions find the cell again.</summary>
        ContextMenu TileMenu(Cell cell)
        {
            var menu = new ContextMenu();
            MenuItem Add(string name, string keys, Action act)
            {
                var m = new MenuItem { Header = name, InputGestureText = keys };
                m.Click += (s, e) => act();
                menu.Items.Add(m);
                return m;
            }
            if (cell.IsEmpty)
            {
                var gap = Add("Remove gap", "Del", () => RemoveGap(cell.Id));
                gap.IsEnabled = !S.KeepPlaces;
                gap.ToolTip = S.KeepPlaces ? "Keep rows and columns is on: without the gap, the images after it would move under other labels" : null;
                ToolTipService.SetShowOnDisabled(gap, true);
                return menu;
            }
            if (S.ShowCaptions) Add("Edit text", "", () => EditText(cell.Id));
            if (S.ShowCaptions && cell.Text != null) Add("Use the file name again", "", () => SetText(cell.Id, null));
            int at = IndexOf(cell.Id);
            foreach (var way in new[] { Key.Left, Key.Right, Key.Up, Key.Down })
                if (at >= 0 && Neighbour(at, way) != at) // only the ways it can go
                    Add("Move " + way.ToString().ToLowerInvariant(), "Alt+" + way, () => MoveBy(cell.Id, way));
            // With Keep rows and columns on, removing always leaves a gap: one item says so.
            if (!S.KeepPlaces) Add("Remove from grid", "Del", RemoveSelected);
            Add("Remove and leave a gap", S.KeepPlaces ? "Del" : "", () => LeaveGap(cell.Id));
            var show = Add("Show in File Explorer", "", () => ShowInExplorer(cell.Image.Path));
            show.IsEnabled = !cell.Image.Refused;
            show.ToolTip = cell.Image.Refused ? OnNetworkWhy : null;
            ToolTipService.SetShowOnDisabled(show, true);
            var mark = Add("Mark a detail…", "", () => MarkDetail(cell.Id));
            string why = WhyNoMarking(cell);
            mark.IsEnabled = why == null;
            mark.ToolTip = why ?? "Draw a box on this image to show the same area of every image enlarged";
            ToolTipService.SetShowOnDisabled(mark, true);
            if (S.Detail != null) Add("Clear detail", "", ClearDetail);
            return menu;
        }

        // ───────────────────────── the text under an image ─────────────────────────

        void EditText(int id)
        {
            int i = IndexOf(id);
            if (i < 0 || cells[i].IsEmpty) return;
            var text = InputDialog.Ask(this, "Edit text",
                "Text under this image. Leave it empty to show no text. The file itself keeps its name.", cells[i].Caption);
            if (text != null) SetText(id, text.Replace("\r", "").Replace("\n", " ").Trim());
        }

        /// <summary>Changes the text under an image; null, or the file name itself, shows the file name.</summary>
        void SetText(int id, string text)
        {
            int i = IndexOf(id); // images may have been added while the dialog was open
            if (i < 0 || cells[i].IsEmpty) return;
            string name = cells[i].Image.Name;
            text = OwnText(cells[i].Image, text);
            if (text == cells[i].Text) return;
            cells[i] = cells[i].WithText(text);
            Record("text");
            Rebuild();
            statusText.Text = text == null ? $"\"{name}\" shows its file name again."
                : text.Length == 0 ? $"\"{name}\" shows no text now." : $"Changed the text under \"{name}\".";
        }

        /// <summary>What a cell keeps for a text: null, which shows the file name, when the text is just that. A name can start or end with a space, which the dialog drops.</summary>
        static string OwnText(ImageRecord image, string text) => text != null && text.Trim() == image.Name.Trim() ? null : text;

        /// <summary>Opens a file's folder with the file selected. Explorer says nothing when the file is gone and opens some other folder, so that is checked first.</summary>
        async void ShowInExplorer(string path)
        {
            bool there = await Task.Run(() => Disk.Exists(path)); // a drive that is gone can take a while to say so
            if (closed) return;
            if (there)
            {
                using (Process.Start(ExplorerAt(path))) { }
                return;
            }
            Dialogs.Show(this, "The image can't be found",
                "This image can't be found. It was moved, renamed or deleted after it was added, or it's on a drive that isn't available right now:\n\n" + path,
                MessageBoxButton.OK, MessageBoxImage.Warning);
        }

        /// <summary>
        /// Windows' own Explorer by its full path: a bare "explorer.exe" is looked for in the current folder first, which is
        /// the last one a file dialog showed, so a program of that name among downloaded images would run instead.
        /// </summary>
        internal static ProcessStartInfo ExplorerAt(string path) => new ProcessStartInfo(
            System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "explorer.exe"), $"/select,\"{path}\"")
        { UseShellExecute = false };

        // ───────────────────────── adding / removing images ─────────────────────────

        internal void BrowseForImages()
        {
            var dlg = new OpenFileDialog
            {
                Title = "Add images",
                Multiselect = true,
                Filter = "Images|" + string.Join(";", ImageLoader.Extensions.Select(x => "*" + x)) + "|All files|*.*",
            };
            if (dlg.ShowDialog(this) == true) OpenOrAdd(dlg.FileNames);
        }

        /// <summary>Asks for folders; a test swaps in its own answer.</summary>
        internal static Func<Window, string[]> PickFolders = FolderPicker.Ask;

        internal void BrowseForFolders()
        {
            string[] folders;
            try { folders = PickFolders(this); }
            catch (Exception ex) when (ex is System.Runtime.InteropServices.COMException || ex is InvalidCastException)
            {
                Dialogs.Show(this, "The folder dialog didn't open", "Windows' folder dialog couldn't be used:\n\n" + ex.Message +
                    "\n\nDrag the folders from File Explorer onto the window instead.", MessageBoxButton.OK, MessageBoxImage.Warning);
                return;
            }
            if (folders != null && folders.Length > 0) AddFiles(folders, -1, true);
        }

        void Window_DragOver(object sender, DragEventArgs e)
        {
            bool files = e.Data.GetDataPresent(DataFormats.FileDrop);
            e.Effects = files ? DragDropEffects.Copy : DragDropEffects.None;
            e.Handled = true;
            // A grid file takes the place of the whole grid, not of a slot.
            bool grid = files && e.Data.GetData(DataFormats.FileDrop) is string[] paths && paths.All(GridFile.Is);
            ShowFileDropMarker(files && !grid ? FirstSlot(FileDropIndex(e)) : -1);
        }

        void Window_Drop(object sender, DragEventArgs e)
        {
            ShowFileDropMarker(-1);
            if (!(e.Data.GetData(DataFormats.FileDrop) is string[] paths)) return;
            OpenOrAdd(paths, FileDropIndex(e));
        }

        /// <summary>
        /// The grid slot dropped files go into, or -1 (the end) when they aren't dropped on the grid. Uses the
        /// element the drop lands on: IsMouseOver isn't updated while files are dragged in from another app.
        /// </summary>
        int FileDropIndex(DragEventArgs e)
        {
            if (cells.Count == 0 || layout == null || !(e.OriginalSource is Visual v)) return -1;
            if (v != canvas && !canvas.IsAncestorOf(v)) return -1;
            return layout.DropIndex(e.GetPosition(canvas), cells.Count);
        }

        /// <summary>The slot the first dropped file goes in: where it is dropped, or the next empty one when the grid keeps its rows and columns.</summary>
        int FirstSlot(int dropped)
        {
            if (dropped < 0 || !S.KeepPlaces) return dropped;
            int at = cells.FindIndex(Math.Min(dropped, cells.Count), c => c.IsEmpty);
            if (at < 0) at = cells.FindIndex(c => c.IsEmpty);
            return at < 0 ? cells.Count : at;
        }

        void ShowFileDropMarker(int idx)
        {
            if (idx < 0)
            {
                if (fileDropMarker != null) fileDropMarker.Visibility = Visibility.Collapsed;
                return;
            }
            if (fileDropMarker == null)
            {
                fileDropMarker = NewDropMarker();
                canvas.Children.Add(fileDropMarker);
            }
            fileDropMarker.Visibility = Visibility.Visible;
            fileDropMarker.StrokeThickness = 3 / Zoom;
            PositionOutline(fileDropMarker, idx, fileDropMarker.StrokeThickness);
        }

        /// <summary>Adds the images among some files and folders. Folders that can be lined up in rows or columns are asked about first.</summary>
        /// <param name="foldersAsked">Folders were picked to be lined up, so just adding their images without asking is not what was meant.</param>
        public async void AddFiles(IEnumerable<string> paths, int insertAt = -1, bool foldersAsked = false) => await AddFilesNow(paths, insertAt, foldersAsked);

        /// <summary>The same; ends when the images are on the grid.</summary>
        async Task AddFilesNow(IEnumerable<string> paths, int insertAt, bool foldersAsked = false)
        {
            var dropped = paths.ToArray();
            // The tile the new images go in front of (0: the end), so they still land there if the grid changes
            // while they load.
            int before = insertAt >= 0 && insertAt < cells.Count ? cells[insertAt].Id : 0;
            int generation = loadGeneration; // Clear All while this loads must not let the images come back
            LoadingStarted();
            try
            {
                statusText.Text = "Looking for images…";
                // Off the UI thread: listing a big or network folder can take a while.
                var found = await Task.Run(() => ImageLoader.Find(dropped, foldersAsked, () => generation != Volatile.Read(ref loadGeneration)));
                if (generation != loadGeneration) return; // cleared meanwhile: don't read the files either
                var failed = found.Failed;
                MatrixGrid<string> grid = null;
                GridState settled = null;
                if (found.Folders.Count > 0)
                {
                    if (closed) return;
                    statusText.Text = "Choose how to arrange the folders.";
                    if (!FolderWindow.Ask(this, found, cells.Count > 0, out grid))
                    {
                        statusText.Text = "Nothing was added.";
                        return;
                    }
                    if (generation != loadGeneration || closed) return;
                    if (grid != null)
                    {
                        if (!await SettleChanges())
                        {
                            if (generation == loadGeneration && !closed) statusText.Text = "Nothing was added.";
                            return;
                        }
                        if (generation != loadGeneration || closed) return;
                        settled = history.Current;
                        generation = ++loadGeneration; // loads from before would fill the new grid's empty slots
                    }
                }
                else if (foldersAsked)
                {
                    statusText.Text = "Nothing was added.";
                    if (closed) return;
                    Dialogs.Show(this, "No folders to line up",
                        "Pick two or more folders with images, or one folder that holds such folders." + (failed.Count > 0 ? "\n\n" + Listed(failed) : ""),
                        MessageBoxButton.OK, MessageBoxImage.Information);
                    return;
                }

                var files = grid == null ? found.Files : grid.Slots.Where(f => f != null).ToList();
                var ok = await ReadFiles(files, failed, generation);
                AfterFilesRead?.Invoke();
                if (generation != loadGeneration) return; // the grid was cleared meanwhile: add nothing, say nothing

                if (grid != null && ok.Count > 0)
                {
                    if (!await SettleSince(settled))
                    {
                        if (generation == loadGeneration && !closed) statusText.Text = "Nothing was added.";
                        return;
                    }
                    if (generation != loadGeneration || closed) return;
                    BuildFromFolders(grid, ok);
                }
                else if (ok.Count > 0)
                {
                    int at = before != 0 ? IndexOf(before) : cells.Count;
                    if (at < 0) at = Math.Min(insertAt, cells.Count); // that tile was removed meanwhile
                    InsertImages(at, ok);
                }

                statusText.Text = files.Count == 0 && failed.Count == 0
                    ? "No supported image files found."
                    : (grid == null || ok.Count == 0 ? $"Added {ok.Count} image{(ok.Count == 1 ? "" : "s")}."
                        : $"Made a {grid.Columns} × {grid.Rows} grid from {FolderWindow.Count(found.Folders.Count, "folder")}, with {(grid.Slots.Length == ok.Count ? "no" : (grid.Slots.Length - ok.Count).ToString("N0"))} empty slot{(grid.Slots.Length - ok.Count == 1 ? "" : "s")}.") +
                      (failed.Count > 0 ? $" {failed.Count} could not be opened." : "");
                if (failed.Count > 0)
                    Dialogs.Show(this, failed.Count == 1 ? "An image could not be opened" : "Some images could not be opened",
                        "These could not be opened:\n\n" + Listed(failed) + (grid != null && ok.Count > 0 ? "\n\nTheir slots are left empty." : ""),
                        MessageBoxButton.OK, MessageBoxImage.Warning);
            }
            finally { LoadingEnded(); }
        }

        /// <summary>At most 15 of the messages, one per line.</summary>
        static string Listed(List<string> failed) =>
            string.Join("\n", failed.Take(15)) + (failed.Count > 15 ? $"\n…and {failed.Count - 15} more" : "");

        /// <summary>Reads the files in the background and shows how far it is; what can't be read is added to <paramref name="failed"/>.</summary>
        async Task<List<ImageItem>> ReadFiles(List<string> files, List<string> failed, int generation)
        {
            if (files.Count == 0) return new List<ImageItem>();
            statusText.Text = $"Loading {files.Count} image{(files.Count == 1 ? "" : "s")}…";
            int step = Math.Max(1, files.Count / 50); // about 50 progress updates at most
            bool readDone = false; // a progress update that arrives after the load has finished is dropped
            var result = await ImageLoader.ReadInfoMany(files, done =>
            {
                if (done % step == 0 && done < files.Count)
                    Dispatcher.BeginInvoke(new Action(() =>
                    {
                        if (generation == loadGeneration && !readDone) statusText.Text = $"Loading images… {done} of {files.Count}";
                    }));
            }, () => generation != Volatile.Read(ref loadGeneration)); // Clear All stops the reading too
            readDone = true;
            failed.AddRange(result.failed);
            return result.ok;
        }

        /// <summary>A cell for an image that has been read; its preview is kept for it.</summary>
        Cell NewCell(ImageItem it)
        {
            var cell = Cell.New(new ImageRecord(it.Path, it.Name, it.PixelW, it.PixelH, it.Orientation), it.Text);
            if (it.Thumb != null) thumbs[cell.Id] = it.Thumb;
            if (it.Orientation != 1) LetGo(it.Thumb); // the unturned copy the loading left behind
            return cell;
        }

        /// <summary>Replaces the grid by one with a folder per row or column, as one undo step. A file that couldn't be read leaves its slot empty.</summary>
        void BuildFromFolders(MatrixGrid<string> grid, List<ImageItem> images)
        {
            var read = images.ToDictionary(it => it.Path);
            cells.Clear();
            cells.AddRange(grid.Slots.Select(f => f != null && read.TryGetValue(f, out var it) ? NewCell(it) : Cell.Gap()));
            S.Columns = grid.Columns;
            S.KeepPlaces = true;
            S.ColLabels = new List<string>(grid.ColLabels);
            S.RowLabels = new List<string>(grid.RowLabels);
            S.Detail = null; // it was marked on the images of the grid before
            if (grid.ColLabels.Count > 0) S.ShowColLabels = true;
            if (grid.RowLabels.Count > 0) S.ShowRowLabels = true;
            selected = -1;
            autoFit = true;
            if (!S.UserSized) AutoSize();
            NewDocument();
            Record("a grid from folders");
            ShowSettings();
            Rebuild();
        }

        /// <summary>
        /// Puts images that have been read on the grid, as one undo step: in front of the tile at <paramref name="at"/>. A
        /// single one fills the empty slot it is dropped on. In a grid that keeps its rows and columns they go in the empty
        /// slots, from that place on and then the ones before it, and what is left starts a new last row.
        /// </summary>
        void InsertImages(int at, List<ImageItem> images)
        {
            bool wasEmpty = cells.Count == 0;
            int sel = SelectedId;
            var added = images.Select(NewCell).ToList();
            if (S.KeepPlaces)
            {
                int slots = cells.Count, used = 0;
                for (int k = 0; k < slots && used < added.Count; k++)
                {
                    int i = (at + k) % slots;
                    if (cells[i].IsEmpty) cells[i] = added[used++];
                }
                cells.AddRange(added.Skip(used));
            }
            else if (added.Count == 1 && at < cells.Count && cells[at].IsEmpty) cells[at] = added[0];
            else
            {
                if (at >= cells.Count) // after the last image, not after empty rows that a swap left
                {
                    DropLastGaps();
                    at = cells.Count;
                }
                cells.InsertRange(at, added);
            }
            Tidy();
            selected = IndexOf(sel); // the same tile stays selected
            if (wasEmpty)
            {
                if (!S.UserSized) AutoSize();
                autoFit = true;
            }
            Record(images.Count == 1 ? "adding an image" : $"adding {images.Count} images");
            Rebuild();
        }

        int loading; // AddFiles calls still reading files; they can overlap
        internal static Action AfterFilesRead = null; // test seam: runs when a load has read its files, before they are added
        int loadGeneration; // bumped by Clear All and by a grid from folders; a load that started before it is stale and adds nothing

        void LoadingStarted()
        {
            if (loading++ == 0 && dragIndex < 0) Cursor = Cursors.Wait;
            if (loading == 1) ui?.OnLoadingChanged(true);
        }

        void LoadingEnded()
        {
            if (--loading == 0 && dragIndex < 0) Cursor = null;
            if (loading == 0) ui?.OnLoadingChanged(false);
        }

        internal void RemoveSelected()
        {
            if (selected < 0 || selected >= cells.Count) return;
            if (cells[selected].IsEmpty)
            {
                RemoveGap(cells[selected].Id);
                return;
            }
            if (S.KeepPlaces)
            {
                LeaveGap(cells[selected].Id);
                return;
            }
            var name = cells[selected].Image.Name;
            cells.RemoveAt(selected);
            Tidy();
            selected = cells.Count == 0 ? -1 : Math.Min(selected, cells.Count - 1);
            Record("remove");
            Rebuild();
            statusText.Text = $"Removed \"{name}\".";
        }

        /// <summary>Takes an image off the grid and leaves its slot empty, so the others stay where they are.</summary>
        void LeaveGap(int id)
        {
            int i = IndexOf(id);
            if (i < 0 || cells[i].IsEmpty) return;
            string name = cells[i].Image.Name;
            cells[i] = Cell.Gap();
            Tidy();
            if (cells.Count == 0) ForgetPlaces();
            selected = i < cells.Count ? i : -1;
            Record("remove");
            Rebuild();
            statusText.Text = i < cells.Count ? $"Removed \"{name}\" and left a gap." : $"Removed \"{name}\"."; // no gap after the last image
        }

        void RemoveGap(int id)
        {
            int i = IndexOf(id);
            if (i < 0 || !cells[i].IsEmpty) return;
            if (S.KeepPlaces)
            {
                statusText.Text = "This slot is empty already. Switch off Keep rows and columns to close gaps.";
                return;
            }
            cells.RemoveAt(i);
            Tidy();
            selected = Math.Min(i, cells.Count - 1);
            Record("remove gap");
            Rebuild();
            statusText.Text = "Removed the gap.";
        }

        /// <summary>A grid without images has no rows and columns to keep: the next one starts as usual.</summary>
        void ForgetPlaces()
        {
            S.KeepPlaces = false;
            if (cells.Count == 0)
            {
                // Its number of columns belonged to that grid as well.
                var remembered = new GridSettings();
                LayoutOptions.Read(settings, remembered);
                S.Columns = remembered.Columns;
            }
            ShowSettings();
        }

        internal void SortByName()
        {
            if (S.KeepPlaces && cells.Count > 0 && Dialogs.Show(this, "Sort the images?",
                    "Keep rows and columns is on. Sorting moves the images to other rows and columns, so they may no longer match their labels. " +
                    "It closes the gaps and switches Keep rows and columns off.\n\nSort by file name?",
                    MessageBoxButton.OKCancel, MessageBoxImage.Question, "Sort") != MessageBoxResult.OK) return;
            int sel = SelectedId;
            var sorted = cells.Where(c => !c.IsEmpty).OrderBy(c => c.Image.Name, new NaturalComparer()).ToList();
            cells.Clear();
            cells.AddRange(sorted);
            selected = IndexOf(sel);
            if (S.KeepPlaces) ForgetPlaces();
            Record("sort");
            Rebuild();
        }

        /// <summary>Lines up the images on the grid by the parts of their file names that change.</summary>
        internal void ArrangeByNumbers()
        {
            if (ImageCount < 2) return;
            var atOpen = cells.ToArray();
            var images = atOpen.Where(c => !c.IsEmpty).ToList();
            var parts = NameParts.Read(images.Select(c => c.Image.Name).ToList(), images.Select(c => c.Image.Path).ToList());
            if (parts.Parts.Count == 0)
            {
                statusText.Text = "The names of these images have no numbers that change.";
                return;
            }
            if (!NumbersWindow.Ask(this, parts, out var chosen) || closed) return;
            // Images that were still loading may have arrived while the window was open: the slots are for the old ones.
            if (!cells.SequenceEqual(atOpen))
            {
                statusText.Text = "The grid changed meanwhile. Try again.";
                return;
            }
            var arranged = chosen.Slots.Select(i => i < 0 ? Cell.Gap() : images[i]).ToList();
            bool showCols = chosen.ColLabels.Count > 0 || S.ShowColLabels, showRows = chosen.RowLabels.Count > 0 || S.ShowRowLabels;
            if (S.KeepPlaces && S.Columns == chosen.Columns && showCols == S.ShowColLabels && showRows == S.ShowRowLabels
                && S.ColLabels.SequenceEqual(chosen.ColLabels) && S.RowLabels.SequenceEqual(chosen.RowLabels)
                && cells.Count == arranged.Count && cells.Zip(arranged, (a, b) => a == b || (a.IsEmpty && b.IsEmpty)).All(same => same))
            {
                statusText.Text = "The images are arranged like that already.";
                return;
            }
            int sel = selected >= 0 && selected < cells.Count && !cells[selected].IsEmpty ? cells[selected].Id : 0;
            columnsBox.SetSilently(chosen.Columns); // a question about the columns that is still to come is off
            cells.Clear();
            cells.AddRange(arranged);
            S.Columns = chosen.Columns;
            S.KeepPlaces = true;
            S.ColLabels = new List<string>(chosen.ColLabels);
            S.RowLabels = new List<string>(chosen.RowLabels);
            S.ShowColLabels = showCols;
            S.ShowRowLabels = showRows;
            selected = IndexOf(sel);
            Record("arranging by numbers");
            ShowSettings();
            Rebuild();
            statusText.Text = $"Arranged by the names: {S.Columns} × {RowCount}.";
        }

        int RowCount => (cells.Count + S.Columns - 1) / S.Columns;
        bool CanSwap => cells.Count > 0 && RowCount <= Limits.Columns;

        /// <summary>Turns the grid on its side: every row becomes a column, and the labels go along.</summary>
        internal void SwapRowsAndColumns()
        {
            if (!CanSwap) return;
            int sel = SelectedId, rows = S.Columns, columns = RowCount;
            var turned = new List<Cell>();
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < columns; c++)
                {
                    int was = c * rows + r;
                    turned.Add(was < cells.Count ? cells[was] : Cell.Gap());
                }
            cells.Clear();
            cells.AddRange(turned);
            // Only the last row is shortened: whole rows left empty are the columns that had no images, and swapping again
            // must give those back.
            if (!S.KeepPlaces && cells.Skip(cells.Count - columns).Any(c => !c.IsEmpty)) DropLastGaps();
            S.Columns = columns;
            (S.ColLabels, S.RowLabels) = (S.RowLabels, S.ColLabels);
            (S.ShowColLabels, S.ShowRowLabels) = (S.ShowRowLabels, S.ShowColLabels);
            selected = IndexOf(sel);
            Record("swapping rows and columns");
            ShowSettings();
            Rebuild();
            statusText.Text = $"Swapped rows and columns: {S.Columns} × {RowCount} now.";
        }

        internal async void ClearAll()
        {
            while (saves > 0) await lastSave; // what is in the file by then decides the question
            if (closed) return;
            if (cells.Count == 0 && document.Path == null)
            {
                // Nothing to confirm, but a first load may still be running: stop it from filling the grid.
                if (loading > 0) ClearAllNow();
                return;
            }
            if (Unsaved)
            {
                // One question, not two: this one has a Cancel as well.
                if (await SettleChanges("Every image comes off the grid.") && !closed) ClearAllNow();
                return;
            }
            if (cells.Count > 0 && Dialogs.Show(this, "Remove all images?",
                    Theme.NewLook ? "Every image comes off the grid. The image files themselves are not touched." : "Remove all images from the grid?",
                    MessageBoxButton.OKCancel, MessageBoxImage.Question, "Remove all", danger: true) != MessageBoxResult.OK) return;
            ClearAllNow();
        }

        /// <summary>Empties the grid and cancels any load that is still running (its images are dropped when it ends).</summary>
        internal void ClearAllNow()
        {
            loadGeneration++;
            bool had = cells.Count > 0 || document.Path != null;
            cells.Clear();
            S.Detail = null; // the next images have nothing to do with it
            selected = -1;
            if (S.KeepPlaces) ForgetPlaces();
            if (had) NewDocument(); // so Save grid doesn't put the next grid in this one's file
            Record("clear all");
            Rebuild();
            statusText.Text = "Cleared.";
        }

        /// <summary>The grid's images for the renderer, with the previews loaded so far.</summary>
        List<ImageItem> ItemsToDraw() => cells.Select(c => c.ToItem(thumbs.TryGetValue(c.Id, out var t) ? t : null)).ToList();

        internal void ShowExport()
        {
            if (cells.Count == 0)
            {
                Dialogs.Show(this, "Nothing to export", "Add some images first.", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }
            var win = new ExportWindow(this, S.ForExport(cells.Count), ItemsToDraw());
            if (win.ShowDialog() == true)
                statusText.Text = $"Saved {win.SavedSize} image to {win.SavedPath}";
        }

        void Window_PreviewKeyDown(object sender, KeyEventArgs e)
        {
            // Not with Alt: AltGr arrives as Ctrl+Alt, and AltGr+E or AltGr+O types a letter on many keyboards.
            bool ctrl = (Keyboard.Modifiers & (ModifierKeys.Control | ModifierKeys.Alt)) == ModifierKeys.Control;
            if (ctrl && e.Key == Key.O) { BrowseForImages(); e.Handled = true; return; }
            if (ctrl && e.Key == Key.E) { ShowExport(); e.Handled = true; return; }
            if (ctrl && e.Key == Key.S)
            {
                if (!e.IsRepeat) SaveGrid();
                e.Handled = true;
                return;
            }
            if (e.Key == Key.Escape && dragIndex >= 0) { EndDrag(); e.Handled = true; return; }
            if (ui.OnKey(e)) { e.Handled = true; return; }
            if (TypingInBox) return; // Ctrl+Z is the box's own undo there, and Ctrl+C and Ctrl+V its own copy and paste
            if (ctrl && (e.Key == Key.C || e.Key == Key.V) && (Keyboard.Modifiers & ModifierKeys.Shift) == 0)
            {
                if (!e.IsRepeat) // neither does anything while a tile is held down
                {
                    if (e.Key == Key.C) CopyGrid(); else Paste();
                }
                e.Handled = true;
                return;
            }
            bool redo = ctrl && (e.Key == Key.Y || (e.Key == Key.Z && (Keyboard.Modifiers & ModifierKeys.Shift) != 0));
            if (redo || (ctrl && e.Key == Key.Z))
            {
                if (dragIndex < 0) // not while a tile is held down
                {
                    if (redo) Redo(); else Undo();
                }
                e.Handled = true;
                return;
            }
            if (e.Key == Key.Delete)
            {
                if (dragIndex < 0) RemoveSelected(); // not while a tile is held down
                e.Handled = true;
            }
        }
    }

    /// <summary>The grid's canvas. A plain Canvas is not there for screen readers, whatever its name is.</summary>
    sealed class GridCanvas : Canvas
    {
        public GridCanvas() { AutomationProperties.SetName(this, "Image grid"); }

        protected override AutomationPeer OnCreateAutomationPeer() => new FrameworkElementAutomationPeer(this);
    }

    /// <summary>Every text under the tiles, drawn by the same code as the export so the two match.</summary>
    sealed class CaptionLayer : FrameworkElement
    {
        readonly GridLayout layout;
        readonly string[] texts;
        readonly double size;
        readonly Brush brush;

        public CaptionLayer(GridLayout layout, string[] texts, double size, Brush brush)
        {
            this.layout = layout;
            this.texts = texts;
            this.size = size;
            this.brush = brush;
            Width = layout.Width;
            Height = layout.Height;
            IsHitTestVisible = false;
        }

        protected override void OnRender(DrawingContext dc)
        {
            double ppd = VisualTreeHelper.GetDpi(this).PixelsPerDip;
            for (int i = 0; i < texts.Length; i++) TextMetrics.DrawCaption(dc, layout, i, texts[i], size, brush, ppd);
        }

        // Moving to a monitor with other scaling only re-measures elements, and this one's size never changes, so ask
        // for a redraw to lay the text out for the new monitor.
        protected override void OnDpiChanged(DpiScale oldDpi, DpiScale newDpi) => InvalidateVisual();
    }

    /// <summary>The red lines around the detail's area on the images, drawn by the same code as the export so the two match.</summary>
    sealed class OutlineLayer : FrameworkElement
    {
        readonly GridLayout layout;
        readonly Cell[] cells;
        readonly Func<int, bool> isShown;
        int dimmedSlot = -1;

        /// <param name="isShown">Whether the image of the cell with this id is there: a placeholder has nothing to point at.</param>
        public OutlineLayer(GridLayout layout, Cell[] cells, Func<int, bool> isShown)
        {
            this.layout = layout;
            this.cells = cells;
            this.isShown = isShown;
            Width = layout.Width;
            Height = layout.Height;
            IsHitTestVisible = false;
        }

        /// <summary>The slot that a tile is dragged from, or -1.</summary>
        public int DimmedSlot
        {
            get => dimmedSlot;
            set
            {
                if (value == dimmedSlot) return;
                dimmedSlot = value;
                InvalidateVisual();
            }
        }

        protected override void OnRender(DrawingContext dc)
        {
            for (int i = 0; i < cells.Length; i++)
            {
                if (cells[i].IsEmpty || !isShown(cells[i].Id)) continue;
                if (i == dimmedSlot) dc.PushOpacity(MainWindow.Dimmed);
                DetailArea.DrawOutline(dc, layout, i, cells[i].Image.PixelW, cells[i].Image.PixelH);
                if (i == dimmedSlot) dc.Pop();
            }
        }
    }

    /// <summary>The faint dashed outlines of the empty slots: on screen only, never in a saved image.</summary>
    sealed class GapLayer : FrameworkElement
    {
        readonly GridLayout layout;
        readonly int[] slots;
        readonly Brush brush;
        double zoom;

        public GapLayer(GridLayout layout, int[] slots, Color color, double zoom)
        {
            this.layout = layout;
            this.slots = slots;
            this.zoom = zoom;
            brush = Ui.Frozen(Color.FromArgb(0x59, color.R, color.G, color.B)); // the labels' placeholders are about as faint
            Width = layout.Width;
            Height = layout.Height;
            IsHitTestVisible = false;
        }

        /// <summary>The outlines keep their thickness on screen, whatever the zoom.</summary>
        public double Zoom
        {
            set
            {
                if (value == zoom) return;
                zoom = value;
                InvalidateVisual();
            }
        }

        protected override void OnRender(DrawingContext dc)
        {
            Pen pen = null;
            foreach (int i in slots)
            {
                var r = layout.CellRect(i);
                double t = Math.Min(1.5 / zoom, Math.Min(r.Width, r.Height) / 8);
                if (pen == null || pen.Thickness != t) // rows of another height can need a thinner one
                {
                    pen = new Pen(brush, t) { DashStyle = new DashStyle(new double[] { 5, 4 }, 0) };
                    pen.Freeze();
                }
                r.Inflate(-t / 2, -t / 2);
                dc.DrawRectangle(null, pen, r);
            }
        }
    }

    /// <summary>Sorts "img2" before "img10".</summary>
    class NaturalComparer : IComparer<string>
    {
        [System.Runtime.InteropServices.DllImport("shlwapi.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
        static extern int StrCmpLogicalW(string a, string b);
        public int Compare(string a, string b) => StrCmpLogicalW(a, b);
    }
}
