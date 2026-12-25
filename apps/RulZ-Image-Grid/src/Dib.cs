using System;

namespace RulZImageGrid
{
    /// <summary>
    /// Reads the bitmap that Windows programs put on the clipboard (CF_DIB and CF_DIBV5): a header and the pixels, without a
    /// file around it. Its bytes come from another program, so every size and place in them is checked before it is used.
    /// </summary>
    sealed class Dib
    {
        public int Width, Height;
        public byte[] Pixels; // blue, green, red, alpha; the top line first
        /// <summary>False: every pixel is opaque, and the fourth bytes mean nothing.</summary>
        public bool HasAlpha;

        const int Rgb = 0, BitFields = 3, AlphaBitFields = 6; // compression

        /// <summary>The width and height that the header gives; the height is negative when the top line comes first.</summary>
        public static (long width, long height) Size(byte[] d)
        {
            long header = d.Length < 16 ? 0 : U32(d, 0);
            if (header == 12) return (U16(d, 4), U16(d, 6)); // the oldest header has shorter numbers
            if (header < 40 || header > 1024 || header > d.Length) throw new FormatException("not a bitmap header");
            return (S32(d, 4), S32(d, 8));
        }

        /// <summary>Throws a FormatException for data that is broken or in a form that isn't read here. Check <see cref="Size"/> first: this takes 4 bytes a pixel.</summary>
        public static Dib Read(byte[] d)
        {
            var (width, high) = Size(d);
            bool topDown = high < 0;
            long height = Math.Abs(high);
            if (width <= 0 || height == 0 || width * height > int.MaxValue / 4) throw new FormatException("no size a picture can have");
            int header = (int)U32(d, 0);
            bool old = header == 12;
            int bits = U16(d, old ? 10 : 14);
            long compression = old ? Rgb : U32(d, 16), colors = old ? 0 : U32(d, 32);
            bool masks = compression == BitFields || compression == AlphaBitFields;
            if (compression != Rgb && !(masks && (bits == 16 || bits == 32))) throw new FormatException("compressed");

            uint red = 0, green = 0, blue = 0, alpha = 0;
            long at = header;
            if (masks)
            {
                int count = compression == AlphaBitFields ? 4 : 3;
                if (header == 40) at += count * 4; // they come after the header, and are part of the newer ones
                if (d.Length < 40 + count * 4) throw new FormatException("cut short");
                red = U32(d, 40);
                green = U32(d, 44);
                blue = U32(d, 48);
                if (header >= 56 || (header == 40 && count == 4)) alpha = U32(d, 52);
                else if (bits == 32 && ((red | green | blue) & 0xFF000000) == 0) alpha = 0xFF000000; // nothing is said about the fourth byte
            }
            else if (bits == 16) { red = 0x7C00; green = 0x3E0; blue = 0x1F; }
            else if (bits == 32) { red = 0xFF0000; green = 0xFF00; blue = 0xFF; alpha = 0xFF000000; }

            byte[] palette = null;
            int entry = old ? 3 : 4, used = 0;
            if (bits == 1 || bits == 4 || bits == 8)
            {
                if (colors > 1 << bits) throw new FormatException("too many colors");
                used = colors == 0 ? 1 << bits : (int)colors;
                palette = new byte[256 * 4]; // a pixel past the last color is black
                if (at + used * entry > d.Length) throw new FormatException("cut short");
                for (int i = 0; i < used; i++) Buffer.BlockCopy(d, (int)at + i * entry, palette, i * 4, 3);
            }
            else if (bits != 16 && bits != 24 && bits != 32) throw new FormatException("not a number of bits a pixel can have");
            at += palette != null ? used * entry : colors * entry; // with more bits the colors are only a hint, but still there

            long stride = (width * bits + 31) / 32 * 4, size = stride * height;
            // Some programs write the masks after a newer header too, where they don't belong.
            if (masks && header > 40 && at + 12 + size <= d.Length && U32(d, (int)at) == red && U32(d, (int)at + 4) == green && U32(d, (int)at + 8) == blue) at += 12;
            if (at + size > d.Length) throw new FormatException("cut short");

            int w = (int)width, h = (int)height;
            var dib = new Dib { Width = w, Height = h, Pixels = new byte[w * h * 4] };
            var px = dib.Pixels;
            bool plain = bits == 32 && red == 0xFF0000 && green == 0xFF00 && blue == 0xFF && (alpha == 0xFF000000 || alpha == 0);
            Channel r = default, g = default, b = default, a = default;
            if (bits == 16 || (bits == 32 && !plain)) (r, g, b, a) = (new Channel(red), new Channel(green), new Channel(blue), new Channel(alpha));
            for (int y = 0; y < h; y++)
            {
                int from = (int)(at + (topDown ? y : h - 1 - y) * stride), to = y * w * 4;
                if (plain) Buffer.BlockCopy(d, from, px, to, w * 4);
                else if (bits == 24)
                    for (int x = 0; x < w; x++, from += 3, to += 4)
                    {
                        px[to] = d[from];
                        px[to + 1] = d[from + 1];
                        px[to + 2] = d[from + 2];
                    }
                else if (palette != null)
                    for (int x = 0; x < w; x++, to += 4)
                    {
                        int bit = x * bits, color = d[from + (bit >> 3)] >> (8 - bits - (bit & 7)) & ((1 << bits) - 1);
                        Buffer.BlockCopy(palette, color * 4, px, to, 3);
                    }
                else
                    for (int x = 0; x < w; x++, from += bits / 8, to += 4)
                    {
                        uint v = bits == 16 ? U16(d, from) : U32(d, from);
                        px[to] = b.Of(v);
                        px[to + 1] = g.Of(v);
                        px[to + 2] = r.Of(v);
                        px[to + 3] = a.Of(v);
                    }
            }
            dib.HasAlpha = alpha != 0 && MeansAlpha(px);
            return dib;
        }

        /// <summary>
        /// Whether the fourth bytes are transparency. Most programs leave them all at zero in a picture that is opaque, so
        /// that is never an invisible picture; and when all are at the top there is nothing see-through.
        /// </summary>
        public static bool MeansAlpha(byte[] pixels)
        {
            bool some = false, all = true;
            for (int i = 3; i < pixels.Length; i += 4)
            {
                if (pixels[i] != 0) some = true;
                if (pixels[i] != 255) all = false;
                if (some && !all) return true;
            }
            return false;
        }

        /// <summary>One color's bits in a pixel, made into a byte.</summary>
        struct Channel
        {
            readonly uint mask, max;
            readonly int shift;

            public Channel(uint mask)
            {
                this.mask = mask;
                shift = 0;
                if (mask != 0) while ((mask >> shift & 1) == 0) shift++;
                max = mask >> shift;
                if ((max & unchecked(max + 1)) != 0) throw new FormatException("a color in pieces");
            }

            public byte Of(uint pixel) => mask == 0 ? (byte)0 : (byte)(((ulong)((pixel & mask) >> shift) * 255 + max / 2) / max);
        }

        static ushort U16(byte[] d, int at) => (ushort)(d[at] | d[at + 1] << 8);
        static uint U32(byte[] d, int at) => (uint)(d[at] | d[at + 1] << 8 | d[at + 2] << 16 | d[at + 3] << 24);
        static int S32(byte[] d, int at) => (int)U32(d, at);

        /// <summary>
        /// A picture as a 24-bit bitmap for the clipboard, the bottom line first: every program can read that.
        /// </summary>
        /// <param name="line">Gives a line from the top: blue, green, red and alpha, with the colors already multiplied by the alpha.</param>
        public static byte[] OnWhite(int width, int height, Func<int, byte[]> line)
        {
            int stride = (width * 3 + 3) / 4 * 4;
            var d = new byte[checked(40 + stride * height)];
            void Put(int at, int value, int bytes) { for (int i = 0; i < bytes; i++) d[at + i] = (byte)(value >> i * 8); }
            Put(0, 40, 4);
            Put(4, width, 4);
            Put(8, height, 4);
            Put(12, 1, 2);
            Put(14, 24, 2);
            Put(20, stride * height, 4);
            Put(24, 3780, 4); // 96 dots per inch, in dots per meter
            Put(28, 3780, 4);
            for (int y = 0; y < height; y++)
            {
                var from = line(y);
                int to = 40 + (height - 1 - y) * stride;
                for (int x = 0; x < width * 4; x += 4)
                {
                    int white = 255 - from[x + 3];
                    d[to++] = (byte)Math.Min(255, from[x] + white);
                    d[to++] = (byte)Math.Min(255, from[x + 1] + white);
                    d[to++] = (byte)Math.Min(255, from[x + 2] + white);
                }
            }
            return d;
        }
    }
}
