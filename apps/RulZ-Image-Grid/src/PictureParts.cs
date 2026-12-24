using System;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace RulZImageGrid
{
    /// <summary>The shapes that images can be cropped to. The files stay as they are: a crop only chooses what is shown.</summary>
    static class CropShapes
    {
        /// <summary>In the order of <see cref="GridSettings.CropShape"/>, with the names that settings.ini and grid files have for them.</summary>
        public static readonly (string Name, int W, int H)[] All =
        {
            ("off", 0, 0), ("1:1", 1, 1), ("4:5", 4, 5), ("3:4", 3, 4), ("2:3", 2, 3), ("3:2", 3, 2), ("4:3", 4, 3), ("16:9", 16, 9), ("9:16", 9, 16),
        };

        /// <summary>The number of the shape with this name, or -1.</summary>
        public static int Find(string name) => Array.FindIndex(All, s => s.Name == name);

        public static string NameOf(int shape) => All[Known(shape)].Name;

        /// <summary>The shape itself, or off for a number that is none.</summary>
        public static int Known(int shape) => shape > 0 && shape < All.Length ? shape : 0;

        /// <summary>
        /// The part of an image that is shown, in its pixels as displayed: all of it, or the largest area of the shape around
        /// its middle. Everything that has to do with a crop starts here. Two of its sides are the image's own, and the other
        /// two are on the whole pixels that come closest to the shape.
        /// </summary>
        /// <param name="w">The size of the whole image, after its EXIF orientation.</param>
        public static Int32Rect Area(int w, int h, int shape)
        {
            var (_, a, b) = All[Known(shape)];
            if (a == 0 || w <= 0 || h <= 0) return new Int32Rect(0, 0, w, h);
            int cw = w, ch = h;
            if ((long)w * b > (long)h * a) cw = Part(h, a, b); // wider than the shape
            else ch = Part(w, b, a);
            return new Int32Rect((w - cw) / 2, (h - ch) / 2, cw, ch);
        }

        /// <summary>side * a / b to the nearest whole number, and at least 1.</summary>
        static int Part(int side, int a, int b) => (int)Math.Max(1, (2L * side * a + b) / (2L * b));
    }

    /// <summary>
    /// The area that is shown enlarged as a detail. It is kept as shares of the whole image, as displayed and before any crop:
    /// x, y, width and height from 0 to 1. So it is the same spot in the same picture at another size.
    /// </summary>
    static class DetailArea
    {
        /// <summary>The shares for an area of an image, in its pixels.</summary>
        public static Rect Share(Int32Rect area, int w, int h) =>
            new Rect((double)area.X / w, (double)area.Y / h, (double)area.Width / w, (double)area.Height / h);

        /// <summary>
        /// The area in an image of this size: its edges on the nearest whole pixels, inside the image and at least one pixel. For
        /// the image it was marked on these are the marked pixels. Everything that shows a detail starts here.
        /// </summary>
        public static Int32Rect In(Rect share, int w, int h)
        {
            var (x, width) = Along(share.X, share.Width, w);
            var (y, height) = Along(share.Y, share.Height, h);
            return new Int32Rect(x, y, width, height);
        }

        static (int start, int length) Along(double start, double length, int side)
        {
            // The far edge is rounded by itself, not the length: then two areas that touch in one image do so in every size.
            int Edge(double share, int min, int max) => (int)Math.Max(min, Math.Min(max, Math.Floor(share * side + 0.5)));
            int first = Edge(start, 0, side - 1);
            return (first, Edge(start + length, first + 1, side) - first);
        }

        /// <summary>These numbers are an area inside an image, but for the last digits of a sum.</summary>
        public static bool IsValid(double x, double y, double width, double height)
        {
            bool Side(double start, double length) => start >= 0 && start < 1 && length > 0 && start + length <= 1 + 1e-9; // false for NaN
            return Side(x, width) && Side(y, height);
        }

        /// <summary>
        /// Draws the line around the area on the image in slot <paramref name="i"/>, if there is one to draw. For the editor and the
        /// export alike. It is part of the picture, so its color is the same in every theme.
        /// </summary>
        public static void DrawOutline(DrawingContext dc, GridLayout layout, int i, int w, int h)
        {
            if (!(layout.Outline(i, w, h) is (Rect outer, Rect inner))) return;
            // One shape rather than four lines, which would show where they meet.
            var ring = new GeometryGroup { FillRule = FillRule.EvenOdd };
            ring.Children.Add(new RectangleGeometry(outer));
            ring.Children.Add(new RectangleGeometry(inner));
            ring.Freeze();
            dc.DrawGeometry(Ui.Red, null, ring);
        }
    }

    /// <summary>
    /// One piece of a tile's picture: which area of the image it shows, and where that goes. The editor and the export both
    /// take their pieces from <see cref="GridLayout.Parts"/> and their pixels from <see cref="From"/>, so they match.
    /// </summary>
    public struct PicturePart
    {
        /// <summary>Where it goes in the grid.</summary>
        public readonly Rect At;
        /// <summary>What it shows, in pixels of the image as displayed at its full size.</summary>
        public readonly Int32Rect Area;
        readonly int imageW, imageH;

        public PicturePart(Rect at, Int32Rect area, int imageW, int imageH)
        {
            At = at;
            Area = area;
            this.imageW = imageW;
            this.imageH = imageH;
        }

        /// <summary>It shows all of the image.</summary>
        public bool IsWhole => Area.Width == imageW && Area.Height == imageH;

        /// <summary>
        /// The width to load the image in when this part is drawn <paramref name="drawn"/> pixels wide: images are loaded
        /// whole, so a part of one needs more. Never more than the image has.
        /// </summary>
        public int WidthToLoad(double drawn)
        {
            double whole = Area.Width == imageW ? drawn : drawn * imageW / Area.Width;
            return (int)Math.Max(1, Math.Min(imageW, Math.Ceiling(whole)));
        }

        /// <summary>
        /// The pixels to draw at <see cref="At"/>, from the image loaded in any size. A <see cref="CroppedBitmap"/> and not a
        /// clip: nothing outside the area can blend into its edges, at full size it is exactly the file's pixels, and it only
        /// refers to the loaded bitmap, so it takes next to no memory and another crop needs no new load. In a smaller copy the area
        /// ends on the pixels of that copy, at most half of one off.
        /// </summary>
        /// <param name="now">What is shown at the moment: given back when it is the same, so nothing is drawn again.</param>
        public BitmapSource From(BitmapSource loaded, ImageSource now = null)
        {
            if (IsWhole) return loaded;
            var area = AreaIn(loaded.PixelWidth, loaded.PixelHeight);
            if (now is CroppedBitmap c && c.Source == loaded && c.SourceRect == area) return c;
            var part = new CroppedBitmap(loaded, area);
            part.Freeze();
            return part;
        }

        /// <summary>The area in a copy of the image that has this size; at least one pixel of it.</summary>
        internal Int32Rect AreaIn(int w, int h)
        {
            var (x, width) = Scaled(Area.X, Area.Width, imageW, w);
            var (y, height) = Scaled(Area.Y, Area.Height, imageH, h);
            return new Int32Rect(x, y, width, height);
        }

        static (int start, int length) Scaled(int start, int length, int of, int to)
        {
            int Edge(int v) => (int)((2L * v * to + of) / (2L * of));
            int first = Math.Min(Edge(start), to - 1);
            return (first, Math.Max(1, Edge(start + length) - first));
        }
    }
}
