using System;
using System.Drawing;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // The new look's questions and notices (the guide's Dialog): a 560px card on the panel colour with radius 16, a
    // 22px title with a status icon, the text (selectable, so a path can be copied), and the buttons at the bottom
    // right with the main one last. Esc and the close button give no answer (Cancel, never No: a No can delete something),
    // or OK in a notice; Enter presses the default button.
    sealed class NewDialog : Form
    {
        readonly Notice _n;
        readonly NText _title;
        readonly TextBox _body;
        readonly NButton _close, _yes, _no;
        Point _dragFrom;

        public static DialogResult Show(IWin32Window owner, Notice n)
        {
            using (var d = new NewDialog(n)) return d.ShowDialog(owner);
        }

        NewDialog(Notice n)
        {
            _n = n;
            var p = Theme.Current;
            FormBorderStyle = FormBorderStyle.None;
            StartPosition = FormStartPosition.CenterParent;
            ShowInTaskbar = false;
            KeyPreview = true;
            AutoScaleMode = AutoScaleMode.None;
            BackColor = p.Panel;
            Text = n.Title ?? "RulZ Image Tournament";
            Font = NM.Text(16);

            _title = new NText { Text = n.Title ?? "RulZ Image Tournament", Font = NM.Title(22), Tone = NTone.Text, BackColor = p.Panel };
            _body = new TextBox
            {
                Text = (n.Body ?? n.Text ?? "").Replace("\r\n", "\n").Replace("\n", "\r\n"),
                Multiline = true,
                ReadOnly = true,
                BorderStyle = BorderStyle.None,
                BackColor = p.Panel,
                ForeColor = p.Body,
                Font = NM.Text(16),
                TabStop = false,
                WordWrap = true,
                ScrollBars = ScrollBars.None,
            };
            _close = new NButton { Kind = NKind.Ghost, Size96 = 40, Icon = "x", IconOnly = true, Tip = "Close" };

            bool yesNo = n.Buttons == MessageBoxButtons.YesNo;
            _yes = new NButton
            {
                Text = yesNo ? (n.YesText ?? "Yes") : "OK",
                Kind = n.Dangerous ? NKind.Danger : NKind.Primary,
                Size96 = 48,
                Font = NM.Semi(16),
                DialogResult = yesNo ? DialogResult.Yes : DialogResult.OK,
            };
            if (yesNo)
                _no = new NButton { Text = n.NoText ?? "No", Kind = NKind.Secondary, Size96 = 48, Font = NM.Semi(16), DialogResult = DialogResult.No };
            CancelButton = yesNo ? _close : _yes;
            AcceptButton = yesNo && n.Default == MessageBoxDefaultButton.Button2 ? (IButtonControl)_no : _yes;
            _close.DialogResult = yesNo ? DialogResult.Cancel : DialogResult.OK;

            // The title covers most of the top area the dialog is dragged by.
            _title.MouseDown += (s, e) => { if (e.Button == MouseButtons.Left) _dragFrom = e.Location; };
            _title.MouseMove += (s, e) => DragTo(e);
            _title.MouseUp += delegate { _dragFrom = Point.Empty; };

            Controls.Add(_title);
            Controls.Add(_body);
            Controls.Add(_close);
            if (_no != null) Controls.Add(_no);
            Controls.Add(_yes);
            LayoutDialog();
        }

        int IconPx { get { return NM.Px(24); } }

        void LayoutDialog()
        {
            int w = NM.Px(560), padX = NM.Px(24), padY = NM.Px(20);
            int inner = w - 2 * padX;
            int iconSpace = IconPx + NM.Px(12);
            int titleW = inner - iconSpace - NM.Px(48);
            Size ts = _title.GetPreferredSize(new Size(titleW, 0));
            _title.Bounds = new Rectangle(padX + iconSpace, padY, titleW, Math.Max(ts.Height, IconPx));
            _close.Bounds = new Rectangle(w - NM.Px(12) - NM.Px(40), NM.Px(12), NM.Px(40), NM.Px(40));

            int y = _title.Bottom + NM.Px(12);
            int bodyH = TextRenderer.MeasureText(_body.Text, _body.Font, new Size(inner - NM.Px(4), int.MaxValue),
                TextFormatFlags.WordBreak | TextFormatFlags.TextBoxControl | TextFormatFlags.NoPrefix).Height + NM.Px(6);
            Rectangle screen = Screen.FromPoint(Cursor.Position).WorkingArea;
            int maxBody = (int)(screen.Height * 0.86) - y - NM.Px(48 + 20 + 24 + 20);
            if (bodyH > maxBody)
            {
                bodyH = Math.Max(NM.Px(60), maxBody);
                _body.ScrollBars = ScrollBars.Vertical;
                _body.TabStop = true; // to scroll it by keys
                _body.AccessibleName = _title.Text;
                _body.HandleCreated += delegate { NM.ThemeScrollBars(_body); };
                _body.Select(0, 0); // or coming to it selects the whole text
                _body.GotFocus += delegate { Invalidate(); };
                _body.LostFocus += delegate { Invalidate(); };
            }
            _body.Bounds = new Rectangle(padX, y, inner, bodyH);
            y = _body.Bottom + NM.Px(24);

            // Footer: the default answer last (at the right), Secondary before it.
            int x = w - padX;
            Size yesSize = _yes.GetPreferredSize(Size.Empty);
            x -= yesSize.Width;
            _yes.Bounds = new Rectangle(x, y, yesSize.Width, yesSize.Height);
            if (_no != null)
            {
                Size noSize = _no.GetPreferredSize(Size.Empty);
                x -= NM.Px(8) + noSize.Width;
                _no.Bounds = new Rectangle(x, y, noSize.Width, noSize.Height);
            }
            ClientSize = new Size(w, y + yesSize.Height + padY);
        }

        protected override CreateParams CreateParams
        {
            get
            {
                const int CS_DROPSHADOW = 0x20000;
                var cp = base.CreateParams;
                cp.ClassStyle |= CS_DROPSHADOW;
                return cp;
            }
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            NativeMethods.RoundCorners(Handle);
        }

        protected override void OnShown(EventArgs e)
        {
            base.OnShown(e);
            ((Control)AcceptButton).Focus();
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var p = Theme.Current;
            var g = e.Graphics;
            g.Clear(p.Panel);
            using (var pen = new Pen(p.Border, Math.Max(1f, NM.Dpi))) g.DrawRectangle(pen, 0, 0, Width - 1, Height - 1);
            string icon; Color color;
            switch (_n.Icon)
            {
                case MessageBoxIcon.Warning: icon = "triangle-alert"; color = p.Warn; break;
                case MessageBoxIcon.Question: icon = "circle-help"; color = p.Dim; break;
                default: icon = "info"; color = p.Dim; break;
            }
            if (_n.Dangerous) color = p.DangerText;
            int titleLine = TextRenderer.MeasureText("Ag", _title.Font).Height;
            Icons.Draw(g, icon, new RectangleF(NM.Px(24), _title.Top + (titleLine - IconPx) / 2f, IconPx, IconPx), color);
            if (_body.TabStop && _body.Focused)
                using (var ring = new Pen(p.Accent, 2f * NM.Dpi))
                {
                    Rectangle r = Rectangle.Inflate(_body.Bounds, NM.Px(4), NM.Px(4));
                    g.DrawRectangle(ring, r);
                }
        }

        // Dragged by its top area, as a title bar would be.
        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            if (e.Button == MouseButtons.Left && e.Y < _body.Top) _dragFrom = e.Location;
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            DragTo(e);
        }

        void DragTo(MouseEventArgs e)
        {
            if (e.Button == MouseButtons.Left && _dragFrom != Point.Empty)
                Location = new Point(Location.X + e.X - _dragFrom.X, Location.Y + e.Y - _dragFrom.Y);
        }

        protected override void OnMouseUp(MouseEventArgs e) { base.OnMouseUp(e); _dragFrom = Point.Empty; }
    }
}
