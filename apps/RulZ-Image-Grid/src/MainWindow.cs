using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using Microsoft.Win32;

namespace RulZImageGrid
{
    public class MainWindow : Window
    {
        readonly List<ImageItem> items = new List<ImageItem>();
        readonly GridSettings S = new GridSettings();
        readonly Settings settings;
        GridLayout layout;

        // view
        readonly Canvas canvas = new Canvas { Focusable = true, ClipToBounds = true };
        readonly ScaleTransform zoomT = new ScaleTransform(1, 1);
        readonly Border canvasHolder;
        internal readonly ScrollViewer scroller;
        internal Slider zoomSlider;
        internal TextBlock zoomText;
        internal readonly TextBlock statusText = Ui.Dim(new TextBlock { TextTrimming = TextTrimming.CharacterEllipsis });
        readonly List<Image> tileImages = new List<Image>(); // the canvas's first children, in the images' order
        readonly List<TextBlock> colHeaders = new List<TextBlock>(), rowHeaders = new List<TextBlock>(); // after them, in this order
        SolidColorBrush textBrush; // the grid's text colour; kept while it stays the same, so kept headers aren't redrawn
        Rectangle selRect, dropMarker, fileDropMarker;
        Image ghost;
        TranslateTransform ghostAt; // moves the ghost without arranging every tile again
        double zoom = 1; // 1 = an image pixel per screen pixel (at Windows' 100%), whatever the page size

        // The toolbar, panels and status bar: the old look or the new one (src/OldUi, src/NewUi).
        UiLayout ui;

        // Sharper copies of the tiles on screen, for when they're shown bigger than their small preview.
        readonly Dictionary<ImageItem, BitmapSource> sharp = new Dictionary<ImageItem, BitmapSource>();
        readonly DispatcherTimer sharpenTimer;
        CancellationTokenSource sharpenCancel;
        bool sharpenBusy, sharpenRefreshNeeded, closed; // at most one worker; a refresh asked for while it runs
        Dictionary<ImageItem, int> wanted = new Dictionary<ImageItem, int>(); // latest view: tile → width it needs
        // Loads the full-size copies for the worker; a test swaps in a slow stand-in.
        internal static Func<string, int, int, BitmapSource> SharpenLoad = ImageLoader.Load;

        // Memory the grid has let go of (removed images, sharp copies) that no garbage collection has freed yet.
        readonly DispatcherTimer giveBackTimer;
        long letGo;
        internal const long GiveBackBytes = 32L << 20;

        // settings controls: made again from S for each look, and laid out by it
        internal IntBox columnsBox, paddingBox, captionFontBox, labelFontBox;
        internal CheckBox captionsCheck, colLabelsCheck, rowLabelsCheck, upscaleCheck;
        internal TextBox colLabelsBox, rowLabelsBox;
        internal ComboBox bgCombo, textColorCombo;

        // state
        int selected = -1;
        bool autoFit = true, suppressZoom, userSized, rebuildPending;
        int dragIndex = -1;
        bool dragging;
        Point dragStart;

        static readonly (string Name, Color Color, bool Transparent)[] Backgrounds =
        {
            ("White", Colors.White, false),
            ("Light gray", Color.FromRgb(0xEE, 0xEE, 0xEE), false),
            ("Dark gray", Color.FromRgb(0x2B, 0x2B, 0x2B), false),
            ("Black", Colors.Black, false),
            ("Transparent (PNG)", Colors.Transparent, true),
        };

        internal const string StartHint =
            "Drag images onto the window or click Add Images… Drag tiles to rearrange. Double-click a header to label it.";

        public MainWindow(Settings settings)
        {
            this.settings = settings;
            Theme.Attach(this);
            Title = "RulZ Image Grid";
            Icon = Theme.AppIcon();
            Width = 1320;
            Height = 860;
            MinWidth = 800;
            MinHeight = 500;
            Theme.LimitToScreen(this, null);
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            AllowDrop = true;
            statusText.Text = StartHint;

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
            scroller.ScrollChanged += (s, e) => ScheduleSharpen(); // scrolling, zooming and resizing all land here
            DpiChanged += (s, e) => ScheduleSharpen();

            canvas.MouseLeftButtonDown += Canvas_MouseLeftButtonDown;
            canvas.MouseMove += Canvas_MouseMove;
            canvas.MouseLeftButtonUp += Canvas_MouseLeftButtonUp;
            canvas.MouseRightButtonUp += Canvas_MouseRightButtonUp;
            canvas.LostMouseCapture += (s, e) => { if (dragIndex >= 0) EndDrag(); };

            DragOver += Window_DragOver;
            DragLeave += (s, e) => ShowFileDropMarker(-1);
            Drop += Window_Drop;
            PreviewKeyDown += Window_PreviewKeyDown;
            Theme.Changed += OnThemeChanged;
            Closed += (s, e) =>
            {
                Theme.Changed -= OnThemeChanged;
                closed = true;
                sharpenTimer.Stop();
                giveBackTimer.Stop();
                sharpenCancel?.Cancel();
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
                Width = Theme.NewLook ? 160 : 130,
                Minimum = Math.Log(ManualMinZoom),
                Maximum = Math.Log(4),
                VerticalAlignment = VerticalAlignment.Center,
            };
            AutomationProperties.SetName(zoomSlider, "Zoom");
            zoomSlider.ValueChanged += (s, e) => { if (!suppressZoom) SetZoom(Math.Exp(zoomSlider.Value), true); };
            zoomText = new TextBlock { Width = Theme.NewLook ? 60 : 48, VerticalAlignment = VerticalAlignment.Center };
        }

        void OnThemeChanged() => ui?.OnThemeChanged();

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
            columnsBox = new IntBox(S.Columns, 1, 100);
            columnsBox.ValueChanged += v => { S.Columns = v; RequestRebuild(); };
            paddingBox = new IntBox(S.Padding, 0, 5000, step);
            paddingBox.ValueChanged += v => { S.Padding = v; userSized = true; RequestRebuild(); };

            bgCombo = new ComboBox { Width = Theme.NewLook ? 168 : 150 };
            foreach (var b in Backgrounds) bgCombo.Items.Add(b.Name);
            int bg = Array.FindIndex(Backgrounds, b => b.Transparent == S.Transparent && (S.Transparent || b.Color == S.Background));
            bgCombo.SelectedIndex = Math.Max(0, bg);
            bgCombo.SelectionChanged += (s, e) =>
            {
                var b = Backgrounds[bgCombo.SelectedIndex];
                S.Background = b.Color;
                S.Transparent = b.Transparent;
                RequestRebuild();
            };

            textColorCombo = new ComboBox { Width = Theme.NewLook ? 168 : 150 };
            foreach (var t in new[] { "Auto", "Black", "White", "Gray" }) textColorCombo.Items.Add(t);
            textColorCombo.SelectedIndex = Math.Max(0, Math.Min(3, S.TextColorMode));
            textColorCombo.SelectionChanged += (s, e) => { S.TextColorMode = textColorCombo.SelectedIndex; RequestRebuild(); };

            upscaleCheck = Check("Enlarge smaller images to fill tiles", S.Upscale, v => { S.Upscale = v; RequestRebuild(); });
            captionsCheck = Check("Show file name under each image", S.ShowCaptions, v => { S.ShowCaptions = v; RequestRebuild(); });
            captionFontBox = new IntBox((int)S.CaptionFont, 4, 2000, step);
            captionFontBox.ValueChanged += v => { S.CaptionFont = v; userSized = true; RequestRebuild(); };
            colLabelsCheck = Check("Show column labels", S.ShowColLabels, v => { S.ShowColLabels = v; RequestRebuild(); });
            rowLabelsCheck = Check("Show row labels", S.ShowRowLabels, v => { S.ShowRowLabels = v; RequestRebuild(); });
            labelFontBox = new IntBox((int)S.LabelFont, 4, 2000, step);
            labelFontBox.ValueChanged += v => { S.LabelFont = v; userSized = true; RequestRebuild(); };

            colLabelsBox = LabelsBox(S.ColLabels);
            colLabelsBox.TextChanged += (s, e) => { S.ColLabels = SplitLines(colLabelsBox.Text); UpdateColHeaders(); };
            rowLabelsBox = LabelsBox(S.RowLabels);
            rowLabelsBox.TextChanged += (s, e) => { S.RowLabels = SplitLines(rowLabelsBox.Text); RequestRebuild(); };
        }

        /// <summary>Auto-size text &amp; padding: the button in both looks.</summary>
        internal void AutoSizeNow()
        {
            AutoSize();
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
            if (items.Count == 0) return;
            double cellW = items.Max(i => i.PixelW), cellH = items.Max(i => i.PixelH);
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
            Dispatcher.BeginInvoke(DispatcherPriority.Background, new Action(() => { if (rebuildPending) Rebuild(); }));
        }

        void Rebuild()
        {
            rebuildPending = false;
            if (selected >= items.Count) selected = -1;
            // The tiles are about to be replaced, so a tile being pressed or dragged would point at the wrong image
            // (or past the end) once images finish loading or one is removed.
            if (dragIndex >= 0) EndDrag();
            layout = GridLayout.Compute(S, items);
            // The picture elements and the headers are kept and put right below: making hundreds of new ones took most of
            // a rebuild. Everything after them (file names, outlines) is made again.
            bool any = items.Count > 0;
            int keptEnd = tileImages.Count + colHeaders.Count + rowHeaders.Count;
            canvas.Children.RemoveRange(keptEnd, canvas.Children.Count - keptEnd);
            Trim(rowHeaders, tileImages.Count + colHeaders.Count, any && S.ShowRowLabels ? layout.Rows : 0);
            Trim(colHeaders, tileImages.Count, any && S.ShowColLabels ? layout.Cols : 0);
            Trim(tileImages, 0, items.Count);
            selRect = dropMarker = fileDropMarker = null;
            ghost = null;
            ghostAt = null;
            ScheduleSharpen();

            bool empty = items.Count == 0;
            ui.EmptyHint.Visibility = empty ? Visibility.Visible : Visibility.Collapsed;
            canvasHolder.Visibility = empty ? Visibility.Collapsed : Visibility.Visible;
            UpdateInfo();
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

            for (int i = 0; i < items.Count; i++)
            {
                var it = items[i];
                var r = layout.ImageRect(i, it.PixelW, it.PixelH);
                Image img;
                if (i < tileImages.Count) img = tileImages[i];
                else
                {
                    img = new Image { Stretch = Stretch.Fill };
                    RenderOptions.SetBitmapScalingMode(img, BitmapScalingMode.HighQuality);
                    tileImages.Add(img);
                    canvas.Children.Insert(i, img);
                }
                img.Source = SourceFor(it);
                img.Width = r.Width;
                img.Height = r.Height;
                Canvas.SetLeft(img, r.X);
                Canvas.SetTop(img, r.Y);
            }

            if (S.ShowColLabels)
                for (int c = 0; c < layout.Cols; c++) PlaceHeader(colHeaders, tileImages.Count, true, c, layout.ColHeaderRect(c));

            if (S.ShowRowLabels)
                for (int r = 0; r < layout.Rows; r++)
                {
                    var hr = layout.RowHeaderRect(r);
                    double lineH = layout.LabelLineH;
                    PlaceHeader(rowHeaders, tileImages.Count + colHeaders.Count, false, r,
                        new Rect(hr.X, hr.Y + (hr.Height - lineH) / 2, hr.Width, lineH));
                }

            // File names are drawn in one pass, the way the export draws them: one TextBlock per tile made a rebuild
            // of a few hundred images take several times longer.
            if (S.ShowCaptions)
                canvas.Children.Add(new CaptionLayer(layout, items.Select(i => i.Name).ToArray(), S.CaptionFont, textBrush));

            UpdateSelection();
            if (autoFit) FitZoom(); else UpdateStrokes();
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
            if (rebuildPending || items.Count == 0) return; // a rebuild that is waiting, or the next one, shows it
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
            (isColumn ? colLabelsBox : rowLabelsBox).Text = string.Join(Environment.NewLine, list);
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
            if (items.Count == 0)
            {
                ui.ShowInfo(null);
                return;
            }
            // The saved image can be smaller than the editor's canvas: empty label sets take no space in it.
            var saved = S.ForExport(items.Count);
            ui.ShowInfo(new GridInfo
            {
                Count = items.Count,
                Cols = layout.Cols,
                Rows = layout.Rows,
                CellW = layout.CellW,
                CellH = layout.CellH,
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
            if (layout == null || items.Count == 0) return 1;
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
            if (layout == null || items.Count == 0 || scroller.ActualWidth <= 64 || scroller.ActualHeight <= 64) return;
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
                PositionOutline(selRect, selected, t);
            }
            if (dropMarker != null) dropMarker.StrokeThickness = t;
        }

        // ───────────────────────── sharper tiles when zoomed in ─────────────────────────
        // Each image keeps only a small preview (ImageLoader.ThumbSide). Tiles near the visible area that are shown
        // bigger than their preview get a sharper copy loaded in the background; the copy is dropped again when
        // the tile scrolls away or shrinks, so memory stays around one screenful.

        BitmapSource SourceFor(ImageItem it) => sharp.TryGetValue(it, out var b) ? b : it.Thumb;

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

        void SetTileSource(ImageItem it, BitmapSource src)
        {
            int i = items.IndexOf(it);
            if (i >= 0 && i < tileImages.Count) tileImages[i].Source = src;
        }

        void RefreshSharpness()
        {
            sharpenTimer.Stop();
            var want = new Dictionary<ImageItem, int>(); // tile → on-screen width in device pixels
            var distance = new Dictionary<ImageItem, double>(); // tile → how far from the middle of the view; the ones out of view last
            if (layout != null && items.Count > 0 && canvasHolder.IsVisible && scroller.ViewportWidth > 0)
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
                for (int i = 0; i < items.Count; i++)
                {
                    var it = items[i];
                    var r = layout.ImageRect(i, it.PixelW, it.PixelH);
                    if (!r.IntersectsWith(view) || it.Thumb == null || it.Thumb.PixelWidth >= it.PixelW) continue;
                    int need = (int)Math.Ceiling(r.Width * Zoom * dpi);
                    // A full-size copy is as sharp as the tile gets, even shown bigger than that; asking for more made
                    // every scroll or zoom reload it.
                    if (need <= it.Thumb.PixelWidth) continue;
                    want[it] = Math.Min(need, it.PixelW);
                    double dx = r.X + r.Width / 2 - inView.X - inView.Width / 2, dy = r.Y + r.Height / 2 - inView.Y - inView.Height / 2;
                    distance[it] = dx * dx + dy * dy + (r.IntersectsWith(inView) ? 0 : 1e18);
                }
            }

            wanted = want;
            foreach (var it in sharp.Keys.Where(k => !want.ContainsKey(k)).ToList())
            {
                LetGo(sharp[it]);
                sharp.Remove(it);
                SetTileSource(it, it.Thumb);
            }

            // Load with headroom so the next few zoom steps don't each need a reload; swap a copy that's far bigger
            // than needed (after zooming out a lot) for a smaller one. The tiles in view come first, from the middle out.
            var jobs = want
                .Where(kv => !sharp.TryGetValue(kv.Key, out var b) || b.PixelWidth < kv.Value || b.PixelWidth > kv.Value * 4)
                .OrderBy(kv => distance[kv.Key])
                .Select(kv => (item: kv.Key, width: Math.Min(kv.Key.PixelW, (int)Math.Ceiling(kv.Value * 1.5))))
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
                    foreach (var (item, width) in jobs)
                    {
                        if (cancel.IsCancellationRequested) break;
                        BitmapSource bmp;
                        int orientation;
                        try { bmp = SharpenLoad(item.Path, orientation = ImageLoader.CurrentOrientation(item), width >= item.PixelW ? 0 : width); }
                        catch (Exception) { continue; } // moved, unreadable or cropped since it was added: keep the preview
                        Dispatcher.BeginInvoke(new Action(() =>
                        {
                            // A decode that was cancelled while it ran is still good if the latest view wants this tile
                            // at about this size; otherwise it's dropped.
                            if (closed) return;
                            if (orientation != 1) LetGo(bmp); // turning it left the unturned one behind, as big
                            if (!items.Contains(item) || !wanted.TryGetValue(item, out int need) || bmp.PixelWidth < need || bmp.PixelWidth > need * 4)
                            {
                                LetGo(bmp);
                                return;
                            }
                            if (sharp.TryGetValue(item, out var old)) LetGo(old);
                            sharp[item] = bmp;
                            SetTileSource(item, bmp);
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
            if (selected < 0)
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
            PositionOutline(selRect, selected, selRect.StrokeThickness);
            statusText.Text = $"Selected: {items[selected].Name}  ({items[selected].PixelW} × {items[selected].PixelH} px)  —  {items[selected].Path}";
        }

        void PositionOutline(Rectangle rect, int idx, double thickness)
        {
            if (idx < 0 || layout == null) return;
            var r = layout.CellRect(idx);
            r.Height += layout.CaptionH;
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
            int idx = layout.HitTest(e.GetPosition(canvas));
            Select(idx);
            if (idx < 0) return;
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
            int target = layout.DropIndex(p, items.Count - 1);
            PositionOutline(dropMarker, target, dropMarker.StrokeThickness);
            AutoScroll(e.GetPosition(scroller));
        }

        void BeginDrag()
        {
            dragging = true;
            var it = items[dragIndex];
            var r = layout.ImageRect(dragIndex, it.PixelW, it.PixelH);
            ghost = new Image
            {
                Source = it.Thumb,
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
            tileImages[dragIndex].Opacity = 0.3;
            if (selRect != null) selRect.Visibility = Visibility.Collapsed;
            Cursor = Cursors.SizeAll;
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
            int target = layout.DropIndex(e.GetPosition(canvas), items.Count - 1);
            EndDrag();
            if (wasDragging && target != from)
            {
                var it = items[from];
                items.RemoveAt(from);
                items.Insert(target, it);
                selected = target;
                Rebuild();
                statusText.Text = $"Moved \"{it.Name}\" to position {target + 1}.";
            }
        }

        void EndDrag()
        {
            dragIndex = -1;
            dragging = false;
            Cursor = loading > 0 ? Cursors.Wait : null;
            if (ghost != null) { canvas.Children.Remove(ghost); ghost = null; ghostAt = null; }
            if (dropMarker != null) { canvas.Children.Remove(dropMarker); dropMarker = null; }
            foreach (var img in tileImages) img.Opacity = 1;
            if (canvas.IsMouseCaptured) canvas.ReleaseMouseCapture();
            UpdateSelection();
        }

        void Canvas_MouseRightButtonUp(object sender, MouseButtonEventArgs e)
        {
            int idx = layout.HitTest(e.GetPosition(canvas));
            if (idx < 0) return;
            Select(idx);
            var menu = new ContextMenu();
            var remove = new MenuItem { Header = "Remove from grid", InputGestureText = "Del" };
            remove.Click += (s, a) => RemoveSelected();
            var show = new MenuItem { Header = "Show in File Explorer" };
            var path = items[idx].Path;
            show.Click += (s, a) => ShowInExplorer(path);
            menu.Items.Add(remove);
            menu.Items.Add(show);
            menu.IsOpen = true;
            e.Handled = true;
        }

        /// <summary>Opens a file's folder with the file selected. Explorer says nothing when the file is gone and opens some other folder, so that is checked first.</summary>
        async void ShowInExplorer(string path)
        {
            bool there = await Task.Run(() => System.IO.File.Exists(path)); // a drive that is gone can take a while to say so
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
            if (dlg.ShowDialog(this) == true) AddFiles(dlg.FileNames);
        }

        void Window_DragOver(object sender, DragEventArgs e)
        {
            bool files = e.Data.GetDataPresent(DataFormats.FileDrop);
            e.Effects = files ? DragDropEffects.Copy : DragDropEffects.None;
            e.Handled = true;
            ShowFileDropMarker(files ? FileDropIndex(e) : -1);
        }

        void Window_Drop(object sender, DragEventArgs e)
        {
            ShowFileDropMarker(-1);
            if (!(e.Data.GetData(DataFormats.FileDrop) is string[] paths)) return;
            AddFiles(paths, FileDropIndex(e));
        }

        /// <summary>
        /// The grid slot dropped files go into, or -1 (the end) when they aren't dropped on the grid. Uses the
        /// element the drop lands on: IsMouseOver isn't updated while files are dragged in from another app.
        /// </summary>
        int FileDropIndex(DragEventArgs e)
        {
            if (items.Count == 0 || layout == null || !(e.OriginalSource is Visual v)) return -1;
            if (v != canvas && !canvas.IsAncestorOf(v)) return -1;
            return layout.DropIndex(e.GetPosition(canvas), items.Count);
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

        public async void AddFiles(IEnumerable<string> paths, int insertAt = -1)
        {
            var dropped = paths.ToArray();
            // The tile the new images go in front of (null: the end), so they still land there if the grid changes
            // while they load.
            ImageItem before = insertAt >= 0 && insertAt < items.Count ? items[insertAt] : null;
            int generation = loadGeneration; // Clear All while this loads must not let the images come back
            LoadingStarted();
            try
            {
                statusText.Text = "Looking for images…";
                // Off the UI thread: listing a big or network folder can take a while.
                var (files, failed) = await Task.Run(() => ImageLoader.FindImages(dropped));
                if (generation != loadGeneration) return; // cleared meanwhile: don't read the files either
                var ok = new List<ImageItem>();
                if (files.Count > 0)
                {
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
                    ok = result.ok;
                    failed.AddRange(result.failed);
                }

                AfterFilesRead?.Invoke();
                if (generation != loadGeneration) return; // the grid was cleared meanwhile: add nothing, say nothing

                if (ok.Count > 0)
                {
                    bool wasEmpty = items.Count == 0;
                    int at = before != null ? items.IndexOf(before) : items.Count;
                    if (at < 0) at = Math.Min(insertAt, items.Count); // that tile was removed meanwhile
                    var sel = selected >= 0 && selected < items.Count ? items[selected] : null;
                    items.InsertRange(at, ok);
                    foreach (var it in ok) if (it.Orientation != 1) LetGo(it.Thumb); // the unturned copies the loading left behind
                    selected = sel == null ? -1 : items.IndexOf(sel); // the same tile stays selected
                    if (wasEmpty)
                    {
                        if (!userSized) AutoSize();
                        autoFit = true;
                    }
                    Rebuild();
                }

                statusText.Text = files.Count == 0 && failed.Count == 0
                    ? "No supported image files found."
                    : $"Added {ok.Count} image{(ok.Count == 1 ? "" : "s")}." +
                      (failed.Count > 0 ? $" {failed.Count} could not be opened." : "");
                if (failed.Count > 0)
                    Dialogs.Show(this, failed.Count == 1 ? "An image could not be opened" : "Some images could not be opened",
                        "These could not be opened:\n\n" + string.Join("\n", failed.Take(15)) +
                        (failed.Count > 15 ? $"\n…and {failed.Count - 15} more" : ""),
                        MessageBoxButton.OK, MessageBoxImage.Warning);
            }
            finally { LoadingEnded(); }
        }

        int loading; // AddFiles calls still reading files; they can overlap
        internal static Action AfterFilesRead = null; // test seam: runs when a load has read its files, before they are added
        int loadGeneration; // bumped by Clear All; a load that started before it is stale and adds nothing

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
            if (selected < 0 || selected >= items.Count) return;
            var name = items[selected].Name;
            LetGo(items[selected].Thumb);
            items.RemoveAt(selected);
            selected = items.Count == 0 ? -1 : Math.Min(selected, items.Count - 1);
            Rebuild();
            statusText.Text = $"Removed \"{name}\".";
        }

        internal void SortByName()
        {
            var sel = selected >= 0 ? items[selected] : null;
            var sorted = items.OrderBy(i => i.Name, new NaturalComparer()).ToList();
            items.Clear();
            items.AddRange(sorted);
            selected = sel == null ? -1 : items.IndexOf(sel);
            Rebuild();
        }

        internal void ClearAll()
        {
            if (items.Count == 0)
            {
                // Nothing to confirm, but a first load may still be running: stop it from filling the grid.
                if (loading > 0) ClearAllNow();
                return;
            }
            if (Dialogs.Show(this, "Remove all images?",
                    Theme.NewLook ? "Every image comes off the grid. The image files themselves are not touched." : "Remove all images from the grid?",
                    MessageBoxButton.OKCancel, MessageBoxImage.Question, "Remove all", danger: true) != MessageBoxResult.OK) return;
            ClearAllNow();
        }

        /// <summary>Empties the grid and cancels any load that is still running (its images are dropped when it ends).</summary>
        internal void ClearAllNow()
        {
            loadGeneration++;
            foreach (var it in items) LetGo(it.Thumb);
            items.Clear();
            selected = -1;
            Rebuild();
            statusText.Text = "Cleared.";
        }

        internal void ShowExport()
        {
            if (items.Count == 0)
            {
                Dialogs.Show(this, "Nothing to export", "Add some images first.", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }
            var win = new ExportWindow(this, S.ForExport(items.Count), items.ToList());
            if (win.ShowDialog() == true)
                statusText.Text = $"Saved {win.SavedSize} image to {win.SavedPath}";
        }

        void Window_PreviewKeyDown(object sender, KeyEventArgs e)
        {
            // Not with Alt: AltGr arrives as Ctrl+Alt, and AltGr+E or AltGr+O types a letter on many keyboards.
            bool ctrl = (Keyboard.Modifiers & (ModifierKeys.Control | ModifierKeys.Alt)) == ModifierKeys.Control;
            if (ctrl && e.Key == Key.O) { BrowseForImages(); e.Handled = true; return; }
            if (ctrl && e.Key == Key.E) { ShowExport(); e.Handled = true; return; }
            if (e.Key == Key.Escape && dragIndex >= 0) { EndDrag(); e.Handled = true; return; }
            if (ui.OnKey(e)) { e.Handled = true; return; }
            if (Keyboard.FocusedElement is TextBox) return;
            if (e.Key == Key.Delete)
            {
                if (dragIndex < 0) RemoveSelected(); // not while a tile is held down
                e.Handled = true;
            }
        }
    }

    /// <summary>Every file name under the tiles, drawn by the same code as the export so the two match.</summary>
    sealed class CaptionLayer : FrameworkElement
    {
        readonly GridLayout layout;
        readonly string[] names;
        readonly double size;
        readonly Brush brush;

        public CaptionLayer(GridLayout layout, string[] names, double size, Brush brush)
        {
            this.layout = layout;
            this.names = names;
            this.size = size;
            this.brush = brush;
            Width = layout.Width;
            Height = layout.Height;
            IsHitTestVisible = false;
        }

        protected override void OnRender(DrawingContext dc)
        {
            double ppd = VisualTreeHelper.GetDpi(this).PixelsPerDip;
            for (int i = 0; i < names.Length; i++) TextMetrics.DrawCaption(dc, layout, i, names[i], size, brush, ppd);
        }

        // Moving to a monitor with other scaling only re-measures elements, and this one's size never changes, so ask
        // for a redraw to lay the text out for the new monitor.
        protected override void OnDpiChanged(DpiScale oldDpi, DpiScale newDpi) => InvalidateVisual();
    }

    /// <summary>Sorts "img2" before "img10".</summary>
    class NaturalComparer : IComparer<string>
    {
        [System.Runtime.InteropServices.DllImport("shlwapi.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
        static extern int StrCmpLogicalW(string a, string b);
        public int Compare(string a, string b) => StrCmpLogicalW(a, b);
    }
}
