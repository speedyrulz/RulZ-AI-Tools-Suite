using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Windows.Forms;
using Timer = System.Windows.Forms.Timer;

namespace RulZ.ImageTournament
{
    // Which images are out: a click changes one, a click with Shift everything from the last one to it.
    sealed class CullMarks
    {
        readonly bool[] _out;
        int _last = -1;

        public CullMarks(int count) { _out = new bool[count]; }

        public int Out { get; private set; }
        public int Stay { get { return _out.Length - Out; } }
        public bool this[int index] { get { return _out[index]; } }
        public bool CanRemove { get { return Out > 0 && Stay >= 2; } }

        // The range that may have changed is first to last.
        public void Click(int index, bool shift, out int first, out int last)
        {
            bool state = !_out[index];
            int from = shift && _last >= 0 ? _last : index;
            first = Math.Min(from, index);
            last = Math.Max(from, index);
            for (int i = first; i <= last; i++)
            {
                if (_out[i] == state) continue;
                _out[i] = state;
                Out += state ? 1 : -1;
            }
            _last = index;
        }

        public void Clear()
        {
            Array.Clear(_out, 0, _out.Length);
            Out = 0;
            _last = -1;
        }
    }

    // Quick cull: every image of the tournament at once, to take out the ones that are clearly not good enough.
    sealed class CullWindow : LookWindow
    {
        const string TwoMustStay = "At least two images must stay.";

        readonly IList<string> _images;
        internal readonly CullMarks Marks;
        internal readonly ThumbGrid Grid;
        internal readonly PreviewPane Preview;
        internal readonly NText Counter, Warning;
        internal readonly Button RemoveButton, ClearButton, CancelCull;

        // The images to take out of the tournament, or null when it was cancelled or none was marked.
        public static List<string> Show(IWin32Window owner, bool newLook, IList<string> images, bool hideNames, SemaphoreSlim decoding)
        {
            using (var w = new CullWindow(owner, newLook, images, hideNames, decoding))
                return w.ShowDialog(owner) == DialogResult.OK ? w.Rejected() : null;
        }

        internal CullWindow(IWin32Window owner, bool newLook, IList<string> images, bool hideNames, SemaphoreSlim decoding)
            : base(owner, newLook, "Quick cull", "Click the images that are clearly out. They only leave the tournament: their files stay where they are.")
        {
            _images = images;
            Marks = new CullMarks(images.Count);
            Grid = new ThumbGrid(Kit, decoding, 0) { MarkedText = "out", AccessibleName = "Images" };
            var all = new ThumbGroup();
            for (int i = 0; i < images.Count; i++)
                all.Items.Add(new ThumbItem
                {
                    Path = images[i],
                    Caption = hideNames ? "Image " + (i + 1).ToString(CultureInfo.InvariantCulture) : Path.GetFileName(images[i]),
                    Tip = hideNames ? null : images[i],
                });
            Grid.SetGroups(new[] { all });
            Preview = new PreviewPane(Kit, Grid.Loader);
            Grid.Pressed += Toggle;
            Grid.Pointed += i => Preview.Show(Grid.Items[i]);

            Counter = Kit.Label("", Kit.Strong, NTone.Text);
            Warning = Kit.Label("", Kit.Small, NTone.Muted);
            Warning.Color = Kit.DangerText;
            RemoveButton = Kit.Button("Remove images", null, NKind.Primary);
            RemoveButton.DialogResult = DialogResult.OK;
            ClearButton = Kit.Button("Clear marks", null, NKind.Secondary);
            ClearButton.Click += delegate { ClearMarks(); };
            CancelCull = Kit.Button("Cancel", null, NKind.Secondary);
            CancelCull.DialogResult = DialogResult.Cancel;
            CancelButton = CancelCull; // no AcceptButton: Enter in the grid mustn't remove anything

            Controls.AddRange(new Control[] { Grid, Preview, Counter, Warning, RemoveButton, ClearButton, CancelCull });
            ShowCount();
            Ready();
            ActiveControl = Grid;
            if (images.Count > 0) Preview.Show(Grid.Items[0]);
        }

        internal List<string> Rejected()
        {
            var list = new List<string>();
            for (int i = 0; i < _images.Count; i++)
                if (Marks[i]) list.Add(_images[i]);
            return list.Count > 0 ? list : null;
        }

        void Toggle(int index, bool shift)
        {
            int first, last;
            Marks.Click(index, shift, out first, out last);
            for (int i = first; i <= last; i++) Grid.Items[i].Marked = Marks[i];
            if (first == last) Grid.InvalidateTile(first);
            else Grid.Invalidate();
            Grid.AnnounceTile(index);
            ShowCount();
        }

        void ClearMarks()
        {
            Marks.Clear();
            foreach (ThumbItem item in Grid.Items) item.Marked = false;
            Grid.Invalidate();
            ShowCount();
            Grid.Focus(); // the button is disabled now
        }

        static string RemoveText(int n)
        {
            return n == 0 ? "Remove images" : n == 1 ? "Remove 1 image" : "Remove " + n.ToString(CultureInfo.InvariantCulture) + " images";
        }

        void ShowCount()
        {
            Counter.Text = Marks.Out.ToString(CultureInfo.InvariantCulture) + " out, " + Marks.Stay.ToString(CultureInfo.InvariantCulture) + (Marks.Stay == 1 ? " stays" : " stay");
            Counter.AccessibleName = Counter.Text;
            Warning.Text = Marks.Stay < 2 ? TwoMustStay : "";
            Warning.AccessibleName = Warning.Text;
            RemoveButton.Text = RemoveText(Marks.Out);
            RemoveButton.Enabled = Marks.CanRemove;
            ClearButton.Enabled = Marks.Out > 0;
            PerformLayout(); // the counter makes room for the warning
        }

        protected override int ArrangeFoot(int y, bool place)
        {
            var buttons = new[] { RemoveButton, ClearButton, CancelCull };
            var widths = new[]
            {
                // As wide as it can get, so nothing moves while images are marked.
                Math.Max(Kit.ButtonSize(RemoveButton, RemoveText(_images.Count)).Width, Kit.ButtonSize(RemoveButton, RemoveText(0)).Width),
                Kit.ButtonSize(ClearButton, null).Width, Kit.ButtonSize(CancelCull, null).Width,
            };
            int button = Kit.ButtonSize(CancelCull, null).Height;
            int counter = TextRenderer.MeasureText("Ag", Counter.Font).Height, warning = TextRenderer.MeasureText("Ag", Warning.Font).Height;
            int text = counter + warning;
            int textWidth = Math.Max(TextRenderer.MeasureText("8888 out, 8888 stay", Counter.Font).Width, TextRenderer.MeasureText(TwoMustStay, Warning.Font).Width) + Kit.Px(4);
            int right = RowRight(y, false, buttons, widths);
            bool oneRow = Pad + textWidth + Kit.Px(16) <= right;
            int row = Math.Max(button, text);
            if (place)
            {
                bool warn = Warning.Text.Length > 0;
                int line = oneRow ? row : text;
                Counter.Bounds = new Rectangle(Pad, y + (line - (warn ? text : counter)) / 2, textWidth, counter);
                Warning.Bounds = new Rectangle(Pad, Counter.Bottom, textWidth, warn ? warning : 0);
                RowRight(oneRow ? y + (row - button) / 2 : y + text + Kit.Px(8), true, buttons, widths);
            }
            return oneRow ? row : text + Kit.Px(8) + button;
        }

        protected override void ArrangeMiddle(Rectangle area)
        {
            bool wide = ClientSize.Width >= Kit.Px(900);
            int preview = wide ? area.Width / 3 : 0;
            Grid.Bounds = new Rectangle(area.X, area.Y, area.Width - preview, area.Height);
            Preview.Bounds = new Rectangle(Grid.Right, area.Y, preview, area.Height);
            Preview.Visible = wide;
        }

        // The image under the mouse, large. Until it is decoded its thumbnail is shown in its place.
        internal sealed class PreviewPane : Control
        {
            readonly LookKit _kit;
            readonly ThumbLoader _loader;
            readonly Timer _rest = new Timer { Interval = 120 };
            ThumbItem _item;  // what is shown
            ThumbItem _next;  // what will be, once the mouse rests
            Bitmap _image;    // the only large one
            bool _failed;

            public PreviewPane(LookKit kit, ThumbLoader loader)
            {
                _kit = kit;
                _loader = loader;
                SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
                SetStyle(ControlStyles.Selectable, false);
                TabStop = false;
                BackColor = Theme.Panel;
                AccessibleRole = AccessibleRole.Graphic;
                AccessibleName = "Preview";
                _rest.Tick += delegate { _rest.Stop(); Load(); };
                _loader.LargeLoaded += OnLoaded;
                _loader.Loaded += OnThumb;
            }

            internal Bitmap Image { get { return _image; } }
            internal ThumbItem Item { get { return _item; } }

            public void Show(ThumbItem item)
            {
                _next = item;
                _rest.Stop();
                _rest.Start();
            }

            Rectangle ImageBox
            {
                get
                {
                    int pad = _kit.Px(16, 24);
                    return new Rectangle(pad, pad, Math.Max(1, Width - 2 * pad), Math.Max(1, Height - 2 * pad - CaptionHeight));
                }
            }

            int CaptionHeight { get { return TextRenderer.MeasureText("Ag", _kit.Small).Height + _kit.Px(8); } }

            void Load()
            {
                if (_next == null || !Visible) return;
                if (_next != _item)
                {
                    _item = _next;
                    Drop();
                    AccessibleName = "Preview of " + _item.Caption;
                    Invalidate();
                }
                _loader.WantLarge(_item.Path, ImageBox.Size);
            }

            void Drop()
            {
                if (_image != null) _image.Dispose();
                _image = null;
                _failed = false;
            }

            void OnLoaded(string path, Bitmap image)
            {
                if (_item == null || path != _item.Path || !Visible)
                {
                    if (image != null) image.Dispose();
                    return;
                }
                Drop();
                _image = image;
                _failed = image == null;
                Invalidate();
            }

            void OnThumb(string path) { if (_item != null && path == _item.Path && _image == null) Invalidate(); }

            // Decoded again for another size; hidden, it holds nothing.
            protected override void OnSizeChanged(EventArgs e) { base.OnSizeChanged(e); if (_next != null) Show(_next); }

            protected override void OnVisibleChanged(EventArgs e)
            {
                base.OnVisibleChanged(e);
                if (Visible) { if (_next != null) Show(_next); return; }
                _rest.Stop();
                _loader.WantLarge(null, Size.Empty);
                Drop();
            }

            protected override void OnPaint(PaintEventArgs e)
            {
                Graphics g = e.Graphics;
                g.Clear(BackColor);
                using (var b = new SolidBrush(Theme.Border)) g.FillRectangle(b, 0, 0, Math.Max(1, (int)_kit.Dpi), Height);
                if (_item == null) return;
                Rectangle box = ImageBox;
                Bitmap image = _image;
                const TextFormatFlags centered = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis
                    | TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter;
                if (image == null && !_failed) _loader.TryGet(_item.Path, out image);
                if (image != null)
                {
                    g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                    g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                    g.DrawImage(image, ThumbLoader.Fit(image.Size, box, true));
                }
                else if (_failed) TextRenderer.DrawText(g, "Can't be shown", _kit.Body, box, Theme.Dim, centered);
                TextRenderer.DrawText(g, _item.Caption, _kit.Small, new Rectangle(box.X, Height - box.Y - CaptionHeight + _kit.Px(8), box.Width, CaptionHeight - _kit.Px(8)),
                    Theme.Dim, centered);
            }

            protected override void Dispose(bool disposing)
            {
                if (disposing)
                {
                    _rest.Dispose();
                    _loader.LargeLoaded -= OnLoaded;
                    _loader.Loaded -= OnThumb;
                    Drop();
                }
                base.Dispose(disposing);
            }
        }
    }
}
