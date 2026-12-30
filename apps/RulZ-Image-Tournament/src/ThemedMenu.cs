using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // A drop-down menu in the current theme's colors (the design guide's Menu): 13px text in the old look, 16px in the new.
    sealed class ThemedMenu : ContextMenuStrip
    {
        readonly Font _font; // the old look's own; the new look's fonts are kept by NM
        readonly Padding _itemPadding;

        public ThemedMenu(bool newLook)
        {
            Renderer = new MenuRenderer();
            BackColor = Theme.Control;
            ForeColor = Theme.Text;
            Font = newLook ? NM.Text(16) : _font = Theme.Font(9.75f);
            int pad = newLook ? NM.Px(8) : (int)(4 * DeviceDpi / 96f);
            _itemPadding = new Padding(pad, pad, pad, pad);
            ShowImageMargin = false;
            ShowCheckMargin = false;
            MinimumSize = new Size(newLook ? NM.Px(260) : 220 * DeviceDpi / 96, 0);
        }

        // keys: shown at the right, for actions that have a key; the key itself is MainForm's.
        public ToolStripMenuItem Add(string text, string keys, EventHandler click)
        {
            var item = new Item(text.Replace("&", "&&")) { ShortcutKeyDisplayString = keys, ForeColor = Theme.Text, Padding = _itemPadding };
            item.Click += click;
            Items.Add(item);
            return item;
        }

        // An item of the menu itself, or of the submenu `under` it.
        public ToolStripMenuItem Add(ToolStripMenuItem under, string text, EventHandler click)
        {
            if (under == null) return Add(text, null, click);
            var item = new Item(text.Replace("&", "&&")) { ForeColor = Theme.Text, Padding = _itemPadding };
            item.Click += click;
            under.DropDownItems.Add(item);
            return item;
        }

        // An item that opens a menu of its own (Right arrow or Enter), drawn as this one is.
        public ToolStripMenuItem AddSubmenu(string text)
        {
            var item = Add(text, null, null);
            var down = (ToolStripDropDownMenu)item.DropDown;
            down.Renderer = Renderer;
            down.BackColor = BackColor;
            down.Font = Font;
            down.ShowImageMargin = false;
            return item;
        }

        public ToolStripMenuItem AddOption(string text, string keys, bool on, EventHandler click)
        {
            ShowCheckMargin = true;
            var item = Add(text, keys, click);
            item.Checked = on;
            return item;
        }

        public void AddLine() { Items.Add(new ToolStripSeparator()); }

        protected override void Dispose(bool disposing)
        {
            base.Dispose(disposing);
            if (disposing && _font != null) _font.Dispose();
        }

        // The menu's MinimumSize widens the menu but not its items, so the highlight (and what a click hits) ended after
        // the longest text. An item is at least as wide as its menu is made to be.
        sealed class Item : ToolStripMenuItem
        {
            public Item(string text) : base(text) { }

            public override Size GetPreferredSize(Size constrainingSize)
            {
                Size size = base.GetPreferredSize(constrainingSize);
                if (Owner != null) size.Width = Math.Max(size.Width, Owner.MinimumSize.Width);
                return size;
            }
        }

        sealed class MenuRenderer : ToolStripProfessionalRenderer
        {
            public MenuRenderer() : base(new Colors()) { RoundedEdges = false; }

            // Black by default, like the check mark below: the arrow of a submenu in the theme's text colour.
            protected override void OnRenderArrow(ToolStripArrowRenderEventArgs e)
            {
                e.ArrowColor = Theme.Text;
                base.OnRenderArrow(e);
            }

            // Windows draws a black mark, which can't be seen on the dark theme: a white one on red, as the checkboxes have.
            protected override void OnRenderItemCheck(ToolStripItemImageRenderEventArgs e)
            {
                var g = e.Graphics;
                float s = Math.Min(e.ImageRectangle.Width, e.ImageRectangle.Height);
                var r = new RectangleF(e.ImageRectangle.X + (e.ImageRectangle.Width - s) / 2, e.ImageRectangle.Y + (e.ImageRectangle.Height - s) / 2, s, s);
                var before = g.SmoothingMode;
                g.SmoothingMode = SmoothingMode.AntiAlias;
                using (var path = RoundPaint.Path(r, s * 0.22f))
                using (var fill = new SolidBrush(Theme.Accent)) g.FillPath(fill, path);
                using (var pen = new Pen(Theme.OnAccent, Math.Max(1.5f, s / 9)) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round })
                    g.DrawLines(pen, new[] { new PointF(r.X + s * 0.25f, r.Y + s * 0.52f), new PointF(r.X + s * 0.43f, r.Y + s * 0.7f), new PointF(r.X + s * 0.76f, r.Y + s * 0.32f) });
                g.SmoothingMode = before;
            }
        }

        sealed class Colors : ProfessionalColorTable
        {
            public override Color ToolStripDropDownBackground { get { return Theme.Control; } }
            public override Color ImageMarginGradientBegin { get { return Theme.Control; } }
            public override Color ImageMarginGradientMiddle { get { return Theme.Control; } }
            public override Color ImageMarginGradientEnd { get { return Theme.Control; } }
            public override Color MenuBorder { get { return Theme.Border; } }
            public override Color MenuItemBorder { get { return Theme.Hover; } }
            public override Color MenuItemSelected { get { return Theme.Hover; } }
            public override Color MenuItemSelectedGradientBegin { get { return Theme.Hover; } }
            public override Color MenuItemSelectedGradientEnd { get { return Theme.Hover; } }
            public override Color SeparatorDark { get { return Theme.Border; } }
            public override Color SeparatorLight { get { return Theme.Control; } }
        }
    }
}
