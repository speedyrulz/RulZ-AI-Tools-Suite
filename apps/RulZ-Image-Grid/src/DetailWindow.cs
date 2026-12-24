using System;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace RulZImageGrid
{
    /// <summary>Shows one image of the grid, to mark the area that is shown enlarged for all of them.</summary>
    sealed class DetailWindow : Window
    {
        internal readonly DetailSurface surface;
        internal readonly TextBlock areaText, warning, outlineWhy, message;
        internal readonly RadioButton underRadio, insteadRadio;
        internal readonly CheckBox outlineCheck;
        internal readonly Button okButton, cancelButton;
        readonly ImageRecord image;
        readonly Action<BitmapSource> letGo;
        bool closed, failed;

        // Loads the image as wide as asked for (its full width is asked for as such); a test swaps in a slow stand-in.
        internal static Func<ImageRecord, int, BitmapSource> PictureLoad = Load;

        /// <summary>What was marked and chosen.</summary>
        internal sealed class Choice
        {
            public Int32Rect Area;
            public bool Instead, Outline;
        }

        /// <summary>Shows the window; null when it was cancelled.</summary>
        /// <param name="preview">Shown until the image itself is loaded; can be null.</param>
        /// <param name="start">The area that is marked already, if any, and where a detail is shown.</param>
        /// <param name="mixed">The grid's images have different shapes.</param>
        /// <param name="letGo">Gets the loaded image when it isn't needed any more.</param>
        public static Choice Ask(Window owner, ImageRecord image, BitmapSource preview, GridSettings start, bool mixed, Action<BitmapSource> letGo)
        {
            var w = new DetailWindow(owner, image, preview, start, mixed, letGo);
            return w.ShowDialog() == true && w.surface.Box.Area is Int32Rect area
                ? new Choice { Area = area, Instead = w.insteadRadio.IsChecked == true, Outline = w.outlineCheck.IsChecked == true } : null;
        }

        DetailWindow(Window owner, ImageRecord image, BitmapSource preview, GridSettings start, bool mixed, Action<BitmapSource> letGo)
        {
            this.image = image;
            this.letGo = letGo;

            Theme.Attach(this);
            Owner = owner;
            Title = "Mark a detail";
            Width = 1100;
            Height = 840;
            MinWidth = 560;
            MinHeight = 520;
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            ShowInTaskbar = false;
            ShowActivated = owner.ShowActivated; // opened without taking the focus when the app was
            Theme.LimitToScreen(this, owner);
            bool newLook = Theme.NewLook;

            var root = new DockPanel { Margin = new Thickness(newLook ? 24 : 16, newLook ? 20 : 14, newLook ? 24 : 16, newLook ? 24 : 16) };
            void Place(UIElement el, Dock side)
            {
                DockPanel.SetDock(el, side);
                root.Children.Add(el);
            }

            if (newLook) Place(new TextBlock { Text = "Mark a detail", FontSize = 22, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 6) }, Dock.Top);
            Place(Ui.Dim(new TextBlock
            {
                Text = "Drag over the part to show enlarged. Drag the box to move it, and its edges to resize it. " +
                       "With the keyboard: arrow keys move it, with Shift they resize it, and with Ctrl they take bigger steps.",
                FontSize = newLook ? 15 : 12,
                TextWrapping = TextWrapping.Wrap,
                Margin = new Thickness(0, 0, 0, 12),
            }), Dock.Top);

            var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0) };
            okButton = Ui.Button("Show detail", (s, e) => DialogResult = true, true);
            okButton.IsDefault = true;
            cancelButton = Ui.Button("Cancel", (s, e) => DialogResult = false);
            cancelButton.IsCancel = true;
            cancelButton.Margin = new Thickness(0);
            buttons.Children.Add(okButton);
            buttons.Children.Add(cancelButton);
            var below = new StackPanel { Margin = new Thickness(0, 10, 0, 0) };
            areaText = new TextBlock { TextWrapping = TextWrapping.Wrap };
            AutomationProperties.SetLiveSetting(areaText, AutomationLiveSetting.Polite);
            below.Children.Add(areaText);
            warning = Ui.Res(new TextBlock
            {
                Text = "Your images have different shapes, so the area may not show the same spot in each.",
                FontSize = newLook ? 15 : 12,
                TextWrapping = TextWrapping.Wrap,
                Margin = new Thickness(0, 4, 0, 0),
                Visibility = mixed ? Visibility.Visible : Visibility.Collapsed,
            }, TextBlock.ForegroundProperty, "WarnText");
            below.Children.Add(warning);

            var place = new WrapPanel { Margin = new Thickness(0, newLook ? 6 : 8, 0, 0) }; // radio buttons in one panel switch each other off
            place.Children.Add(new TextBlock { Text = "Show it", FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 16, 0) });
            var gap = new Thickness(0, newLook ? 0 : 2, 20, newLook ? 0 : 2);
            underRadio = new RadioButton { Content = MainWindow.DetailPlaceNames[0], IsChecked = !start.DetailInstead, Margin = gap };
            insteadRadio = new RadioButton { Content = MainWindow.DetailPlaceNames[1], IsChecked = start.DetailInstead, Margin = gap };
            place.Children.Add(underRadio);
            place.Children.Add(insteadRadio);
            below.Children.Add(place);
            outlineCheck = new CheckBox { Content = MainWindow.DetailOutlineName, IsChecked = start.DetailOutline, Margin = gap };
            below.Children.Add(outlineCheck);
            // Hidden and not collapsed: the image keeps its size when it comes and goes.
            outlineWhy = Ui.Dim(new TextBlock { Text = MainWindow.NoOutlineWhy, FontSize = newLook ? 15 : 12, TextWrapping = TextWrapping.Wrap });
            below.Children.Add(outlineWhy);
            var bottom = new StackPanel(); // as one, so that Tab and a screen reader come to the choices before the buttons
            bottom.Children.Add(below);
            bottom.Children.Add(buttons);
            Place(bottom, Dock.Bottom);

            Int32Rect? marked = start.Detail is Rect share ? DetailArea.In(share, image.PixelW, image.PixelH) : (Int32Rect?)null;
            surface = new DetailSurface(new DetailBox(image.PixelW, image.PixelH, marked)) { Picture = preview };
            AutomationProperties.SetName(surface, "Image to mark the detail on");
            message = new TextBlock
            {
                Text = "Loading the image…",
                TextWrapping = TextWrapping.Wrap,
                TextAlignment = TextAlignment.Center,
                MaxWidth = 480,
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(16),
                IsHitTestVisible = false,
                Visibility = preview == null ? Visibility.Visible : Visibility.Collapsed,
            };
            var area = new Grid { ClipToBounds = true };
            area.Children.Add(surface);
            area.Children.Add(message);
            root.Children.Add(Ui.Res(new Border { CornerRadius = new CornerRadius(6), Child = area }, Border.BackgroundProperty, "Workspace"));
            Content = root;

            surface.BoxChanged += Refresh;
            underRadio.Checked += (s, e) => Refresh();
            insteadRadio.Checked += (s, e) => Refresh();
            Refresh();
            Loaded += (s, e) =>
            {
                surface.Focus();
                LoadPicture();
            };
            Closed += (s, e) =>
            {
                closed = true;
                if (surface.Picture != preview) this.letGo(surface.Picture);
            };
        }

        void Refresh()
        {
            areaText.Text = surface.Box.Area is Int32Rect a ? $"Area: {a.Width} × {a.Height} px of {image.PixelW} × {image.PixelH}" : "Area: nothing is marked yet";
            UIElementAutomationPeer.FromElement(areaText)?.RaiseAutomationEvent(AutomationEvents.LiveRegionChanged);
            okButton.IsEnabled = surface.Box.Area != null && !failed;
            bool under = underRadio.IsChecked == true;
            outlineCheck.IsEnabled = under;
            outlineWhy.Visibility = under ? Visibility.Hidden : Visibility.Visible;
        }

        /// <summary>Loads the image in the background, sharp enough for this window on all of its screen.</summary>
        void LoadPicture()
        {
            var room = Theme.RoomFor(Owner);
            double fit = Math.Min(room.Width / image.PixelW, room.Height / image.PixelH) * VisualTreeHelper.GetDpi(this).DpiScaleX;
            int width = (int)Math.Max(1, Math.Min(image.PixelW, Math.Ceiling(image.PixelW * fit)));
            var load = PictureLoad;
            Renderer.RunSta(() =>
            {
                BitmapSource bmp = null;
                string why = null;
                try { bmp = load(image, width); }
                catch (ShapeChangedException) { why = MainWindow.OtherShapeWhy + "."; }
                catch (Exception)
                {
                    why = Disk.Exists(image.Path) ? "This image can't be opened."
                        : "This image can't be found. It was moved, renamed or deleted after it was added, or it's on a drive that isn't available right now.";
                }
                Dispatcher.BeginInvoke(new Action(() => PictureLoaded(bmp, why)));
                return true;
            });
        }

        internal static BitmapSource Load(ImageRecord image, int width) =>
            ImageLoader.Load(image.Path, ImageLoader.CurrentOrientation(image.Path, image.PixelW, image.PixelH), width >= image.PixelW ? 0 : width);

        void PictureLoaded(BitmapSource bmp, string why)
        {
            if (closed) // before the image was there
            {
                letGo(bmp);
                return;
            }
            failed = bmp == null;
            surface.Picture = bmp; // no old preview of a file that can't be opened: nothing could be marked on it with any sense
            surface.IsEnabled = !failed;
            if (failed) cancelButton.Focus(); // all that is left to do
            message.Text = why;
            message.Visibility = failed ? Visibility.Visible : Visibility.Collapsed;
            Refresh();
        }
    }

    /// <summary>
    /// The image as large as fits, with the box on it. The mouse and the keyboard end up in <see cref="Press"/>,
    /// <see cref="DragTo"/>, <see cref="Release"/> and <see cref="Arrow"/>, in this element's coordinates; what they do to the box is
    /// <see cref="DetailBox"/>'s.
    /// </summary>
    sealed class DetailSurface : FrameworkElement
    {
        // Around the image, so that the box's edges can be taken hold of there too. In pixels on screen, as are the others.
        const double Edge = 12, Reach = 8, Least = 4, Handle = 9;

        public readonly DetailBox Box;
        readonly DrawingVisual pictureLayer = new DrawingVisual(), boxLayer = new DrawingVisual(); // apart: a drag draws only the box again
        BitmapSource picture;

        public event Action BoxChanged;

        public DetailSurface(DetailBox box)
        {
            Box = box;
            Focusable = true;
            if (Theme.NewLook) SetResourceReference(FocusVisualStyleProperty, "RingFocusSmall");
            RenderOptions.SetBitmapScalingMode(this, BitmapScalingMode.HighQuality); // of an element: on a visual that isn't one it does nothing
            AddVisualChild(pictureLayer);
            AddVisualChild(boxLayer);
        }

        /// <summary>The image, loaded in any size; null while there is none to show.</summary>
        public BitmapSource Picture
        {
            get => picture;
            set
            {
                picture = value;
                Draw();
            }
        }

        protected override int VisualChildrenCount => 2;
        protected override Visual GetVisualChild(int index) => index == 0 ? pictureLayer : boxLayer;
        protected override HitTestResult HitTestCore(PointHitTestParameters at) => new PointHitTestResult(this, at.HitPoint); // the margin too
        protected override AutomationPeer OnCreateAutomationPeer() => new FrameworkElementAutomationPeer(this);

        protected override void OnRenderSizeChanged(SizeChangedInfo info)
        {
            base.OnRenderSizeChanged(info);
            Draw();
        }

        /// <summary>Where the image is drawn, and how many pixels on screen one of its pixels takes.</summary>
        internal (Rect at, double scale) View()
        {
            double w = Math.Max(1, ActualWidth - 2 * Edge), h = Math.Max(1, ActualHeight - 2 * Edge);
            double scale = Math.Min(w / Box.ImageW, h / Box.ImageH);
            double iw = Box.ImageW * scale, ih = Box.ImageH * scale;
            return (new Rect((ActualWidth - iw) / 2, (ActualHeight - ih) / 2, iw, ih), scale);
        }

        Point OnImage(Point p)
        {
            var (at, scale) = View();
            return new Point((p.X - at.X) / scale, (p.Y - at.Y) / scale);
        }

        void Draw()
        {
            using (var dc = pictureLayer.RenderOpen())
                if (picture != null) dc.DrawImage(picture, View().at);
            DrawBox();
        }

        void DrawBox()
        {
            using (var dc = boxLayer.RenderOpen())
            {
                if (picture == null || !(Box.Area is Int32Rect a)) return;
                var (at, scale) = View();
                var box = new Rect(at.X + a.X * scale, at.Y + a.Y * scale, a.Width * scale, a.Height * scale);
                var outside = new GeometryGroup { FillRule = FillRule.EvenOdd };
                outside.Children.Add(new RectangleGeometry(at));
                outside.Children.Add(new RectangleGeometry(box));
                outside.Freeze();
                dc.DrawGeometry(Shade, null, outside);
                // White with black at both sides, so it can be seen on any image, and around the area, so it covers none of it.
                var line = box;
                line.Inflate(2, 2);
                dc.DrawRectangle(null, DarkLine, line);
                dc.DrawRectangle(null, LightLine, line);
                if (Math.Min(box.Width, box.Height) < 3 * Handle) return; // they would hide a small one
                foreach (double x in new[] { line.Left, line.Left + line.Width / 2, line.Right })
                    foreach (double y in new[] { line.Top, line.Top + line.Height / 2, line.Bottom })
                        if (x == line.Left || x == line.Right || y == line.Top || y == line.Bottom)
                            dc.DrawRectangle(Brushes.White, HandleLine, new Rect(x - Handle / 2, y - Handle / 2, Handle, Handle));
            }
        }

        static readonly Brush Shade = Ui.Frozen(Color.FromArgb(0x73, 0, 0, 0));
        static readonly Pen DarkLine = Line(Brushes.Black, 4), LightLine = Line(Brushes.White, 2), HandleLine = Line(Brushes.Black, 1);

        static Pen Line(Brush brush, double thickness)
        {
            var p = new Pen(brush, thickness);
            p.Freeze();
            return p;
        }

        void Changed()
        {
            DrawBox();
            BoxChanged?.Invoke();
        }

        internal void Press(Point p)
        {
            if (picture == null) return; // nothing to see where to mark
            double scale = View().scale;
            Box.Press(OnImage(p), Reach / scale, Least / scale);
            Changed();
        }

        internal void DragTo(Point p)
        {
            Box.DragTo(OnImage(p));
            Changed();
        }

        internal void Release() => Box.Release();

        /// <summary>An arrow key; false for any other key.</summary>
        internal bool Arrow(Key key, ModifierKeys with)
        {
            int dx = key == Key.Right ? 1 : key == Key.Left ? -1 : 0, dy = key == Key.Down ? 1 : key == Key.Up ? -1 : 0;
            if ((dx == 0 && dy == 0) || (with & ModifierKeys.Alt) != 0) return false;
            if (picture == null) return true;
            int step = (with & ModifierKeys.Control) != 0 ? 10 : 1;
            if ((with & ModifierKeys.Shift) != 0) Box.Resize(dx * step, dy * step);
            else Box.Move(dx * step, dy * step);
            Changed();
            return true;
        }

        protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
        {
            Focus();
            Press(e.GetPosition(this));
            CaptureMouse();
            e.Handled = true;
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            var p = e.GetPosition(this);
            if (IsMouseCaptured) DragTo(p);
            else Cursor = picture == null ? null : CursorFor(Box.GripAt(OnImage(p), Reach / View().scale));
        }

        protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e)
        {
            if (!IsMouseCaptured) return;
            DragTo(e.GetPosition(this));
            ReleaseMouseCapture();
            e.Handled = true;
        }

        protected override void OnLostMouseCapture(MouseEventArgs e) => Release(); // also when Windows takes it away

        protected override void OnKeyDown(KeyEventArgs e)
        {
            if (Arrow(e.Key, Keyboard.Modifiers)) e.Handled = true;
        }

        static Cursor CursorFor(BoxGrip grip)
        {
            switch (grip)
            {
                case BoxGrip.New: return Cursors.Cross;
                case BoxGrip.Move: return Cursors.SizeAll;
                case BoxGrip.Left: case BoxGrip.Right: return Cursors.SizeWE;
                case BoxGrip.Top: case BoxGrip.Bottom: return Cursors.SizeNS;
                case BoxGrip.Left | BoxGrip.Top: case BoxGrip.Right | BoxGrip.Bottom: return Cursors.SizeNWSE;
                default: return Cursors.SizeNESW;
            }
        }
    }
}
