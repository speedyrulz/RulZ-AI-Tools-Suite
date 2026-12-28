using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;

namespace RulZImageGrid
{
    public class ExportWindow : Window
    {
        public const int JpegMaxSide = 65500; // the JPEG format allows 65,535, but Windows' encoder refuses more than 65,500
        const double MaxPixels = 500_000_000; // ~2 GB of 32-bit pixels: drawn whole, beyond this WPF can't allocate the bitmap

        readonly GridSettings S;
        readonly List<ImageItem> items;
        readonly GridLayout layout;

        readonly Slider scaleSlider;
        readonly TextBox scaleBox;
        readonly TextBlock resText, detailText, warnText, statusText, previewNote;
        readonly RadioButton pngRadio, jpgRadio;
        readonly Slider qualitySlider;
        readonly TextBlock qualityText;
        readonly FrameworkElement qualityRow;
        readonly Image previewImg;
        readonly Button saveBtn, copyBtn, cancelBtn;
        readonly Panel presets;
        readonly DispatcherTimer previewTimer;
        double percent = 100;
        bool busy, syncing, checking;

        // The preview only changes when its drawing scale (or, for a transparent background, the format) changes.
        string previewKey;               // what the preview shows, or is being rendered to show
        bool previewPending;
        CancellationTokenSource previewCancel;
        CancellationTokenSource saveCancel;  // the stop switch of the save or copy that is running

        public string SavedPath { get; private set; }
        public string SavedSize { get; private set; }

        public ExportWindow(Window owner, GridSettings settings, List<ImageItem> items)
        {
            S = settings;
            this.items = items;
            layout = GridLayout.Compute(S, items);

            Owner = owner;
            Title = "Export Image";
            Icon = owner.Icon;
            bool newLook = Theme.NewLook;
            Width = newLook ? 1080 : 960;
            Height = newLook ? 720 : 620;
            MinWidth = 760;
            MinHeight = 480;
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            ShowInTaskbar = false;
            Theme.Attach(this);
            Theme.LimitToScreen(this, owner);

            var root = new DockPanel();

            // ── left: options ──
            var opts = new StackPanel { Width = newLook ? 380 : 320, Margin = new Thickness(newLook ? 24 : 18, 4, newLook ? 24 : 18, 18) };

            opts.Children.Add(Ui.Section("Size"));
            opts.Children.Add(Ui.Dim(new TextBlock
            {
                Text = $"Full resolution (100%): {Px(layout.Width)} × {Px(layout.Height)} px",
                Margin = new Thickness(0, 0, 0, 8),
                TextWrapping = TextWrapping.Wrap,
            }));

            var scaleRow = new DockPanel();
            scaleBox = new TextBox { Width = 64, Padding = new Thickness(3, 2, 3, 2), Text = "100", HorizontalContentAlignment = HorizontalAlignment.Right };
            AutomationProperties.SetName(scaleBox, "Scale in percent");
            scaleBox.TextChanged += (s, e) =>
            {
                if (syncing) return;
                if (double.TryParse(scaleBox.Text, NumberStyles.Float, CultureInfo.CurrentCulture, out var v) && !double.IsNaN(v))
                    SetPercent(v, fromBox: true); // limited to 1-200%; the box is put right when it loses the focus
            };
            scaleBox.LostFocus += (s, e) => SyncBox();
            var pctLabel = new TextBlock { Text = " %", VerticalAlignment = VerticalAlignment.Center };
            DockPanel.SetDock(pctLabel, Dock.Right);
            DockPanel.SetDock(scaleBox, Dock.Right);
            scaleRow.Children.Add(pctLabel);
            scaleRow.Children.Add(scaleBox);
            scaleSlider = new Slider
            {
                Minimum = 1,
                Maximum = 100,
                Value = 100,
                TickFrequency = 1,
                IsSnapToTickEnabled = true,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0, 0, 10, 0),
            };
            AutomationProperties.SetName(scaleSlider, "Scale");
            scaleSlider.ValueChanged += (s, e) => { if (!syncing) SetPercent(scaleSlider.Value, fromBox: false); };
            scaleRow.Children.Add(scaleSlider);
            opts.Children.Add(Ui.Row("Scale (% of original)", new Border()));
            opts.Children.Add(scaleRow);

            presets = new WrapPanel { Margin = new Thickness(0, 8, 0, 0) };
            foreach (var p in new[] { 100, 75, 50, 25, 10 })
            {
                var b = Ui.Button(p + "%", (s, e) => SetPercent(p, false));
                b.Tag = "small"; // radius 6 in Theme.xaml
                b.MinWidth = 50;
                b.Padding = new Thickness(6, 3, 6, 3);
                presets.Children.Add(b);
            }
            opts.Children.Add(presets);

            var resBox = new Border
            {
                BorderThickness = new Thickness(3, 0, 0, 0),
                CornerRadius = new CornerRadius(6),
                Padding = new Thickness(12, 10, 12, 10),
                Margin = new Thickness(0, 14, 0, 0),
            };
            resBox.SetResourceReference(Border.BackgroundProperty, "Control");
            resBox.SetResourceReference(Border.BorderBrushProperty, "Accent");
            var resStack = new StackPanel();
            resStack.Children.Add(Ui.Dim(new TextBlock { Text = "Output resolution", FontSize = Ui.SmallText }));
            resText = new TextBlock { FontSize = newLook ? 28 : 22, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 2, 0, 2) };
            detailText = Ui.Dim(new TextBlock { FontSize = Ui.SmallText, TextWrapping = TextWrapping.Wrap }); // big sizes need two lines
            resStack.Children.Add(resText);
            resStack.Children.Add(detailText);
            resBox.Child = resStack;
            opts.Children.Add(resBox);

            opts.Children.Add(Ui.Section("Format"));
            var fmt = new StackPanel { Orientation = Orientation.Horizontal };
            pngRadio = new RadioButton { Content = "PNG (lossless)", IsChecked = true, Margin = new Thickness(0, 0, 18, 0) };
            jpgRadio = new RadioButton { Content = "JPG (smaller file)" };
            pngRadio.Checked += (s, e) => FormatChanged();
            jpgRadio.Checked += (s, e) => FormatChanged();
            fmt.Children.Add(pngRadio);
            fmt.Children.Add(jpgRadio);
            opts.Children.Add(fmt);

            var q = new DockPanel { Margin = new Thickness(0, 10, 0, 0) };
            qualityText = new TextBlock { Width = 36, TextAlignment = TextAlignment.Right, VerticalAlignment = VerticalAlignment.Center };
            DockPanel.SetDock(qualityText, Dock.Right);
            q.Children.Add(qualityText);
            q.Children.Add(new TextBlock { Text = "JPG quality", VerticalAlignment = VerticalAlignment.Center, Width = 80 });
            qualitySlider = new Slider { Minimum = 10, Maximum = 100, Value = 92, TickFrequency = 1, IsSnapToTickEnabled = true, VerticalAlignment = VerticalAlignment.Center };
            AutomationProperties.SetName(qualitySlider, "JPG quality");
            qualitySlider.ValueChanged += (s, e) => qualityText.Text = ((int)qualitySlider.Value).ToString();
            qualityText.Text = "92";
            q.Children.Add(qualitySlider);
            qualityRow = q;
            opts.Children.Add(q);

            warnText = Ui.Res(new TextBlock
            {
                TextWrapping = TextWrapping.Wrap,
                Margin = new Thickness(0, 14, 0, 0),
            }, TextBlock.ForegroundProperty, "WarnText");
            opts.Children.Add(warnText);

            // ── bottom buttons ──
            var bottom = new DockPanel { Margin = new Thickness(18, 10, 18, 14), LastChildFill = true };
            var btns = new StackPanel { Orientation = Orientation.Horizontal };
            saveBtn = Ui.Button("Save…", (s, e) => Save(), true);
            saveBtn.IsDefault = true;
            copyBtn = Ui.Button("Copy", (s, e) => Copy());
            copyBtn.ToolTip = "Copy the grid as one image at this scale, to paste in another app";
            cancelBtn = Ui.Button("Cancel", (s, e) => { if (busy) StopSave(); else Close(); }); // "Stop" while saving or copying
            cancelBtn.IsCancel = true;
            cancelBtn.Margin = new Thickness(0);
            btns.Children.Add(saveBtn);
            btns.Children.Add(copyBtn);
            btns.Children.Add(cancelBtn);
            DockPanel.SetDock(btns, Dock.Right);
            bottom.Children.Add(btns);
            statusText = Ui.Dim(new TextBlock { VerticalAlignment = VerticalAlignment.Center, TextTrimming = TextTrimming.CharacterEllipsis });
            bottom.Children.Add(statusText);
            DockPanel.SetDock(bottom, Dock.Bottom);
            root.Children.Add(bottom);

            var optsScroll = new ScrollViewer { Content = opts, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Width = newLook ? 428 : 356 };
            DockPanel.SetDock(optsScroll, Dock.Left);
            root.Children.Add(optsScroll);

            // ── right: preview ──
            var previewPanel = new DockPanel { Margin = new Thickness(0, 18, 18, 0) };
            previewNote = Ui.Dim(new TextBlock { FontSize = Ui.SmallText, Margin = new Thickness(0, 6, 0, 0) });
            DockPanel.SetDock(previewNote, Dock.Bottom);
            previewPanel.Children.Add(previewNote);
            previewImg = new Image { Stretch = Stretch.Uniform, StretchDirection = StretchDirection.DownOnly };
            RenderOptions.SetBitmapScalingMode(previewImg, BitmapScalingMode.HighQuality);
            previewPanel.Children.Add(Ui.Res(new Border
            {
                CornerRadius = new CornerRadius(6),
                Padding = new Thickness(12),
                Child = previewImg,
            }, Border.BackgroundProperty, "Workspace"));
            root.Children.Add(previewPanel);
            Content = root;

            previewTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(250) };
            previewTimer.Tick += (s, e) => { previewTimer.Stop(); RenderPreview(); };

            FormatChanged();
            Loaded += (s, e) => RenderPreview();
            // Closing mid-save would leave the save running with nowhere to report back to: ask it to stop instead, and
            // the window stays open until it has.
            Closing += (s, e) => { if (busy) { e.Cancel = true; StopSave(); } };
            Closed += (s, e) => { previewTimer.Stop(); previewCancel?.Cancel(); };
        }

        bool IsJpg => jpgRadio.IsChecked == true;
        double Scale => percent / 100.0;
        int OutW => Math.Max(1, (int)Math.Round(layout.Width * Scale));
        int OutH => Math.Max(1, (int)Math.Round(layout.Height * Scale));

        static string Px(double v) => Math.Round(v).ToString("N0");

        void SetPercent(double v, bool fromBox)
        {
            percent = Math.Max(1, Math.Min(200, v));
            syncing = true;
            scaleSlider.Value = Math.Min(100, Math.Round(percent));
            if (!fromBox) scaleBox.Text = percent.ToString("0.##");
            syncing = false;
            UpdateResolution();
            previewTimer.Stop();
            previewTimer.Start();
        }

        void SyncBox()
        {
            syncing = true;
            scaleBox.Text = percent.ToString("0.##");
            syncing = false;
        }

        void FormatChanged()
        {
            qualityRow.Visibility = IsJpg ? Visibility.Visible : Visibility.Collapsed;
            UpdateResolution();
            previewTimer.Stop();
            previewTimer.Start();
        }

        void UpdateResolution()
        {
            int w = OutW, h = OutH;
            double mp = (double)w * h / 1e6;
            resText.Text = $"{w:N0} × {h:N0} px";
            double bytes = Renderer.EstimateExportBytes(layout, items, Scale); // measured: within about a fifth
            detailText.Text = $"{mp:0.0} megapixels · about {bytes / 1048576:N0} MB in memory while saving";

            var warnings = new List<string>();
            bool blocked = false;
            if ((double)w * h > MaxPixels)
            {
                warnings.Add("This is too large to render. Lower the scale.");
                blocked = true;
            }
            else if (IsJpg && (w > JpegMaxSide || h > JpegMaxSide))
            {
                warnings.Add($"JPG can't be wider or taller than {JpegMaxSide:N0} px. Lower the scale or use PNG.");
                blocked = true;
            }
            else if (bytes > 1L << 30)
                warnings.Add("Very large image — saving may take a while and use a lot of memory.");
            else if ((double)w * h > 150_000_000)
                warnings.Add("Very large image — saving may take a while.");
            if (percent > 100)
                warnings.Add("Above 100% enlarges the images, so they'll look softer.");
            if (IsJpg && S.Transparent)
                warnings.Add("JPG doesn't support transparency; the background will be white.");
            bool copyBlocked = (double)w * h > ClipboardImages.MaxCopyPixels;
            if (copyBlocked) warnings.Add($"Copy works up to {ClipboardImages.MaxCopyPixels / 1_000_000:N0} megapixels. Lower the scale to copy the image.");
            warnText.Text = string.Join("\n\n", warnings);
            saveBtn.IsEnabled = !blocked && !busy;
            copyBtn.IsEnabled = !copyBlocked && !busy;
        }

        double PreviewScale => Math.Min(Scale, Math.Min(900 / layout.Width, 700 / layout.Height));

        string PreviewNoteText() => PreviewScale < Scale
            ? $"Preview (reduced to fit — the saved file will be {OutW:N0} × {OutH:N0} px)"
            : "Preview (actual size)";

        async void RenderPreview()
        {
            if (!IsLoaded || busy) return; // never alongside a save; SetBusy(false) catches up
            double pscale = PreviewScale;
            bool opaque = IsJpg && S.Transparent; // JPG only changes the picture when the background is transparent
            string key = pscale.ToString("R", CultureInfo.InvariantCulture) + (opaque ? "|opaque" : "");
            if (key == previewKey)
            {
                // Same picture as the one shown (e.g. any scale above the fit size): just refresh the size note.
                if (!previewPending) previewNote.Text = PreviewNoteText();
                return;
            }

            previewKey = key;
            previewCancel?.Cancel();
            var cts = previewCancel = new CancellationTokenSource();
            previewPending = true;
            previewNote.Text = "Rendering preview…";
            try
            {
                var bmp = await Renderer.RunSta(() =>
                    Renderer.Render(S, items, pscale, opaque, null, useThumbs: true, cancel: cts.Token));
                if (cts != previewCancel) return; // a newer preview has started
                previewPending = false;
                previewImg.Source = bmp;
                previewNote.Text = PreviewNoteText();
            }
            catch (OperationCanceledException) { }
            catch (Exception ex)
            {
                if (cts != previewCancel) return;
                previewPending = false;
                previewKey = null; // try again on the next change
                previewNote.Text = "Preview failed: " + ex.Message;
            }
        }

        async void Save()
        {
            if (busy || checking) return;
            SyncBox(); // Enter saves with the focus still in the box: show the scale that is used
            if (!await AllFound("saved")) return;

            bool jpg = IsJpg;
            string ext = jpg ? ".jpg" : ".png";
            var dlg = new SaveFileDialog
            {
                Title = "Save grid image",
                Filter = "PNG image (*.png)|*.png|JPEG image (*.jpg)|*.jpg;*.jpeg",
                FilterIndex = jpg ? 2 : 1,
                FileName = "RulZ Image Grid" + ext,
                DefaultExt = ext,
                AddExtension = true,
                OverwritePrompt = true,
            };
            if (dlg.ShowDialog(this) != true) return;

            string path = dlg.FileName;
            bool isSource;
            checking = true; // off the UI thread too: it looks at the files
            try { isSource = await Task.Run(() => IsSourceImage(path, items)); }
            finally { checking = false; }
            if (!IsVisible) return;
            if (isSource)
            {
                Dialogs.Show(this, "Choose another name",
                    "That file is one of the grid's images, so saving over it would replace the photo. Choose another name.",
                    MessageBoxButton.OK, MessageBoxImage.Warning, oldTitle: "Export");
                return;
            }
            // The name decides the format, so typing "grid.png" while JPG is picked saves a real PNG. Any other ending
            // (grid.bmp, grid.webp) is refused rather than writing PNG data under that name.
            bool? named = FormatOf(path);
            if (named == null)
            {
                Dialogs.Show(this, "PNG or JPG only",
                    $"RulZ Image Grid saves PNG and JPG images only, so it can't save \"{Path.GetFileName(path)}\".\n\n" +
                    "End the file name with .png or .jpg and try again.",
                    MessageBoxButton.OK, MessageBoxImage.Warning, oldTitle: "Export");
                return;
            }
            jpg = named.Value;
            if (IsJpg != jpg) (jpg ? jpgRadio : pngRadio).IsChecked = true; // shows what's saved and re-checks the size limits
            if (!saveBtn.IsEnabled)
            {
                Dialogs.Show(this, "Can't save at this size", warnText.Text, MessageBoxButton.OK, MessageBoxImage.Warning, oldTitle: "Export");
                return;
            }
            double scale = Scale;
            string size = $"{OutW:N0} × {OutH:N0}";
            int quality = (int)qualitySlider.Value;
            bool keepAlpha = S.Transparent && !jpg;
            var cts = saveCancel = new CancellationTokenSource();
            var cancel = cts.Token;
            SetBusy(true);
            try
            {
                await Renderer.Export(S, items, path, scale, jpg, quality, keepAlpha,
                    msg => { if (!cancel.IsCancellationRequested) Report(msg); }, cancel);
                SavedPath = path;
                SavedSize = size;
                busy = false; // let the window close
                DialogResult = true;
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested)
            {
                // Stopped by the user: nothing was written at the target, and the window stays open.
                SetBusy(false);
                statusText.Text = "Save stopped.";
            }
            catch (Exception ex)
            {
                SetBusy(false);
                statusText.Text = "";
                bool memory = ex is OutOfMemoryException || ex.InnerException is OutOfMemoryException;
                Dialogs.Show(this, "Couldn't save the image",
                    "Couldn't save the image:\n\n" + ex.Message + (memory ? "\n\nTry a lower scale." : ""),
                    MessageBoxButton.OK, MessageBoxImage.Error, oldTitle: "Export failed");
            }
        }

        /// <summary>
        /// Says up front which images are gone, rather than failing partway through a long save; false when any are, or the
        /// window was closed meanwhile.
        /// </summary>
        async Task<bool> AllFound(string done)
        {
            List<string> missing;
            checking = true;
            Cursor = System.Windows.Input.Cursors.Wait;
            statusText.Text = "Checking the images…";
            try { missing = await Task.Run(() => CantBeFound(items)); }
            finally
            {
                checking = false;
                Cursor = null;
                statusText.Text = "";
            }
            if (!IsVisible) return false; // the window was closed while checking
            if (missing.Count == 0) return true;
            ShowCantBeFound(this, missing, done);
            return false;
        }

        /// <summary>
        /// The images that a save or copy would stop at. Not for the UI thread: on a slow or unavailable network drive each
        /// check can take a while. The ones that may not be looked at are among them, and aren't looked for.
        /// </summary>
        internal static List<string> CantBeFound(IEnumerable<ImageItem> items) =>
            items.Where(i => !i.IsEmpty && !i.Refused).Select(i => i.Path).Distinct(StringComparer.OrdinalIgnoreCase).Where(p => !Disk.Exists(p))
                .Concat(items.Where(i => i.Refused).Select(i => i.Path).Distinct(StringComparer.OrdinalIgnoreCase)).ToList();

        /// <param name="done">What can't be done with the grid: "saved" or "copied".</param>
        internal static void ShowCantBeFound(Window owner, List<string> missing, string done) =>
            Dialogs.Show(owner, "Some images can't be found",
                $"These images can't be found, so the grid can't be {done}. They were moved, renamed or deleted " +
                "after they were added, or they're on a drive that isn't available right now:\n\n" +
                string.Join("\n", missing.Take(15)) + (missing.Count > 15 ? $"\n…and {missing.Count - 15} more" : "") +
                "\n\nPut them back (or reconnect the drive), or remove them from the grid, and try again.",
                MessageBoxButton.OK, MessageBoxImage.Warning, oldTitle: "Export");

        /// <summary>Puts the grid on the clipboard at the scale that is set. The format and quality are for files only. The window stays open.</summary>
        async void Copy()
        {
            if (busy || checking) return;
            SyncBox();
            if (!await AllFound("copied")) return;
            if (!copyBtn.IsEnabled) return; // the scale was changed while checking, and the window says why
            var cts = saveCancel = new CancellationTokenSource();
            var cancel = cts.Token;
            SetBusy(true);
            string result = "", error = null;
            bool memory = false;
            try
            {
                var (width, height) = await ClipboardImages.CopyGrid(S, items, Scale, msg => { if (!cancel.IsCancellationRequested) Report(msg); }, cancel);
                result = $"Copied as a {width:N0} × {height:N0} px image.";
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested) { result = "Copy stopped."; }
            catch (ClipboardException ex) { result = "Not copied: " + ex.Message; }
            catch (Exception ex)
            {
                error = ex.Message;
                memory = ex is OutOfMemoryException || ex.InnerException is OutOfMemoryException;
            }
            SetBusy(false);
            statusText.Text = result;
            if (error != null)
                Dialogs.Show(this, "Couldn't copy the image", "Couldn't copy the image:\n\n" + error + (memory ? "\n\nTry a lower scale." : ""),
                    MessageBoxButton.OK, MessageBoxImage.Error, oldTitle: "Export failed");
        }

        /// <summary>
        /// True when <paramref name="path"/> is one of the grid's own source images (saving there would replace the photo),
        /// also when it is reached another way: a mapped drive and its network path, a folder junction, a link.
        /// </summary>
        internal static bool IsSourceImage(string path, IEnumerable<ImageItem> items)
        {
            string full;
            try { full = Path.GetFullPath(path); }
            catch (Exception ex) when (ex is ArgumentException || ex is NotSupportedException || ex is PathTooLongException) { return false; }
            foreach (var it in items)
            {
                if (it.IsEmpty) continue;
                if (it.Refused) // compared as text: even GetFullPath can look at the disk
                {
                    if (string.Equals(it.Path, full, StringComparison.OrdinalIgnoreCase)) return true;
                    continue;
                }
                try { if (string.Equals(Path.GetFullPath(it.Path), full, StringComparison.OrdinalIgnoreCase)) return true; }
                catch (Exception ex) when (ex is ArgumentException || ex is NotSupportedException || ex is PathTooLongException) { }
            }
            var target = FileIdentity(full);
            return target != null && items.Any(it => !it.IsEmpty && !it.Refused && target.Equals(FileIdentity(it.Path)));
        }

        /// <summary>What tells a file from every other one, whatever its path; null when that can't be found out.</summary>
        static (uint volume, ulong index, long size)? FileIdentity(string path)
        {
            try
            {
                if (!Disk.Exists(path)) return null;
                using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                {
                    if (!GetFileInformationByHandle(fs.SafeFileHandle, out var info)) return null;
                    ulong index = (ulong)info.IndexHigh << 32 | info.IndexLow;
                    if (index == 0) return null; // some network drives don't number their files
                    return (info.Volume, index, (long)info.SizeHigh << 32 | info.SizeLow);
                }
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is ArgumentException
                                       || ex is NotSupportedException || ex is System.Security.SecurityException) { return null; }
        }

        [StructLayout(LayoutKind.Sequential)]
        struct FileInformation
        {
            public uint Attributes, CreatedLow, CreatedHigh, AccessedLow, AccessedHigh, WrittenLow, WrittenHigh;
            public uint Volume, SizeHigh, SizeLow, Links, IndexHigh, IndexLow;
        }

        [DllImport("kernel32.dll")]
        static extern bool GetFileInformationByHandle(Microsoft.Win32.SafeHandles.SafeFileHandle file, out FileInformation info);

        /// <summary>Asks the running save or copy to stop (the Stop button, Esc or the window's close button).</summary>
        void StopSave()
        {
            if (!busy || saveCancel == null || saveCancel.IsCancellationRequested) return;
            saveCancel.Cancel();
            statusText.Text = "Stopping…";
        }

        /// <summary>True for a JPEG file name, false for PNG, null for anything else (the picked format is kept).</summary>
        public static bool? FormatOf(string path)
        {
            switch (Path.GetExtension(path).ToLowerInvariant())
            {
                case ".jpg": case ".jpeg": case ".jpe": case ".jfif": return true;
                case ".png": return false;
                default: return null;
            }
        }

        // Checked again when it runs: a message queued just before Stop was pressed mustn't replace "Stopping…".
        void Report(string msg) => Dispatcher.BeginInvoke(new Action(() =>
        {
            if (saveCancel == null || !saveCancel.IsCancellationRequested) statusText.Text = msg;
        }));

        void SetBusy(bool on)
        {
            busy = on;
            Cursor = on ? System.Windows.Input.Cursors.Wait : null;
            cancelBtn.Content = on ? "Stop" : "Cancel"; // stays enabled: a long save can be stopped
            scaleSlider.IsEnabled = scaleBox.IsEnabled = pngRadio.IsEnabled = jpgRadio.IsEnabled = !on;
            presets.IsEnabled = qualitySlider.IsEnabled = !on;
            // No preview renders alongside a save (switching the format from the file name would start one): stop any
            // that's under way, and bring the preview up to date if the save fails and the window stays open.
            previewTimer.Stop();
            if (on && previewPending)
            {
                previewCancel?.Cancel();
                previewKey = null;
            }
            if (!on) previewTimer.Start();
            UpdateResolution();
        }
    }
}
