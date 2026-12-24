using System;
using System.Windows;

namespace RulZImageGrid
{
    /// <summary>What a press of the mouse takes hold of in <see cref="DetailBox"/>: sides (two for a corner), the whole box, or nothing yet.</summary>
    [Flags]
    enum BoxGrip { New = 0, Left = 1, Top = 2, Right = 4, Bottom = 8, Move = 16 }

    /// <summary>
    /// The box that is drawn on an image to mark a detail, in the image's own pixels: drawing, moving and resizing it, always on
    /// whole pixels and inside the image. It knows nothing of the window, the mouse or the keyboard (<see cref="DetailSurface"/>).
    /// </summary>
    sealed class DetailBox
    {
        public readonly int ImageW, ImageH;

        /// <summary>The marked pixels; null while there is no box.</summary>
        public Int32Rect? Area { get; private set; }

        bool held;
        BoxGrip grip;
        Point from;          // where the mouse went down
        Int32Rect before;    // the box of then, so that a drag adds up from there without rounding on the way
        double least;

        public DetailBox(int imageW, int imageH, Int32Rect? area = null)
        {
            ImageW = imageW;
            ImageH = imageH;
            Area = area;
        }

        /// <summary>What is under a point.</summary>
        /// <param name="reach">How far from an edge still takes hold of it. Less inside a small box, so that it can always be moved too.</param>
        public BoxGrip GripAt(Point p, double reach)
        {
            if (!(Area is Int32Rect a)) return BoxGrip.New;
            BoxGrip Along(double at, double start, double length, BoxGrip near, BoxGrip far)
            {
                double inside = Math.Min(reach, length / 4);
                if (at < start - reach || at > start + length + reach) return BoxGrip.New;
                return at <= start + inside ? near : at >= start + length - inside ? far : BoxGrip.Move;
            }
            BoxGrip x = Along(p.X, a.X, a.Width, BoxGrip.Left, BoxGrip.Right), y = Along(p.Y, a.Y, a.Height, BoxGrip.Top, BoxGrip.Bottom);
            if (x == BoxGrip.New || y == BoxGrip.New) return BoxGrip.New;
            if (x == BoxGrip.Move) return y; // an edge above or below, or the inside
            return y == BoxGrip.Move ? x : x | y;
        }

        /// <summary>The mouse goes down: on the box to move or resize it, elsewhere to draw a new one.</summary>
        /// <param name="least">A new box smaller than this is a click, and that marks nothing.</param>
        public void Press(Point p, double reach, double least)
        {
            grip = GripAt(p, reach);
            this.least = least;
            from = Inside(p);
            before = Area ?? default;
            held = true;
            if (grip == BoxGrip.New) Area = null;
        }

        public void DragTo(Point p)
        {
            if (!held) return;
            p = Inside(p);
            if (grip == BoxGrip.New)
            {
                Area = Math.Abs(p.X - from.X) < least || Math.Abs(p.Y - from.Y) < least ? (Int32Rect?)null : Around(from, p);
                return;
            }
            int dx = Whole(p.X - from.X), dy = Whole(p.Y - from.Y);
            if (grip == BoxGrip.Move) Area = Moved(before, dx, dy);
            else Area = Edges(
                before.X + (grip.HasFlag(BoxGrip.Left) ? dx : 0), before.Y + (grip.HasFlag(BoxGrip.Top) ? dy : 0),
                before.X + before.Width + (grip.HasFlag(BoxGrip.Right) ? dx : 0), before.Y + before.Height + (grip.HasFlag(BoxGrip.Bottom) ? dy : 0));
        }

        public void Release() => held = false;

        /// <summary>Moves the box by whole pixels; it stops at the edges of the image.</summary>
        public void Move(int dx, int dy)
        {
            if (Area is Int32Rect a) Area = Moved(a, dx, dy);
            else Start();
        }

        /// <summary>Makes the box larger or smaller at its right and bottom edges.</summary>
        public void Resize(int dx, int dy)
        {
            if (Area is Int32Rect a) Area = new Int32Rect(a.X, a.Y, Clamp(a.Width + dx, 1, ImageW - a.X), Clamp(a.Height + dy, 1, ImageH - a.Y));
            else Start();
        }

        /// <summary>Without a mouse there has to be a box to begin with: a quarter of the image's sides, in its middle.</summary>
        void Start()
        {
            int w = Math.Max(1, ImageW / 4), h = Math.Max(1, ImageH / 4);
            Area = new Int32Rect((ImageW - w) / 2, (ImageH - h) / 2, w, h);
        }

        Int32Rect Moved(Int32Rect a, int dx, int dy) =>
            new Int32Rect(Clamp(a.X + dx, 0, ImageW - a.Width), Clamp(a.Y + dy, 0, ImageH - a.Height), a.Width, a.Height);

        /// <summary>The held edges stop at the image's edges and one pixel before the box's other side.</summary>
        Int32Rect Edges(int left, int top, int right, int bottom)
        {
            left = Clamp(left, 0, before.X + before.Width - 1);
            top = Clamp(top, 0, before.Y + before.Height - 1);
            right = Clamp(right, before.X + 1, ImageW);
            bottom = Clamp(bottom, before.Y + 1, ImageH);
            return new Int32Rect(left, top, right - left, bottom - top);
        }

        /// <summary>Every pixel that is touched between two points.</summary>
        Int32Rect Around(Point a, Point b)
        {
            int left = Clamp((int)Math.Floor(Math.Min(a.X, b.X)), 0, ImageW - 1), top = Clamp((int)Math.Floor(Math.Min(a.Y, b.Y)), 0, ImageH - 1);
            int right = Clamp((int)Math.Ceiling(Math.Max(a.X, b.X)), left + 1, ImageW), bottom = Clamp((int)Math.Ceiling(Math.Max(a.Y, b.Y)), top + 1, ImageH);
            return new Int32Rect(left, top, right - left, bottom - top);
        }

        Point Inside(Point p) => new Point(Math.Max(0, Math.Min(ImageW, p.X)), Math.Max(0, Math.Min(ImageH, p.Y)));
        static int Whole(double v) => (int)Math.Round(v, MidpointRounding.AwayFromZero);
        static int Clamp(int v, int min, int max) => Math.Max(min, Math.Min(max, v));
    }
}
