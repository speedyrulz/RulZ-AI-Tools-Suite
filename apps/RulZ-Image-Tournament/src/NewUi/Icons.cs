using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Globalization;

namespace RulZ.ImageTournament
{
    // Lucide icons (lucide-react 0.544.0, the version the RulZ Design Guide names), drawn from their SVG shapes so they
    // are sharp at every size and DPI: 24-unit view box, 2-unit outline with round ends and joins.
    //
    // The shapes below are copied from Lucide (https://lucide.dev), ISC License:
    //   Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2023 as part of Feather (MIT). All other
    //   copyright (c) for Lucide are held by Lucide Contributors 2025.
    //   Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is
    //   hereby granted, provided that the above copyright notice and this permission notice appear in all copies.
    //   THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE
    //   INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
    //   ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE,
    //   DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN
    //   CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
    //
    //   The MIT License (MIT) (for portions derived from Feather)
    //   Copyright (c) 2013-2023 Cole Bemis
    //   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    //   documentation files (the "Software"), to deal in the Software without restriction, including without
    //   limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
    //   Software, and to permit persons to whom the Software is furnished to do so, subject to the following
    //   conditions:
    //   The above copyright notice and this permission notice shall be included in all copies or substantial portions
    //   of the Software.
    //   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
    //   TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
    //   THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
    //   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    //   DEALINGS IN THE SOFTWARE.
    static class Icons
    {
        // Each icon is a list of elements: "P:<path data>", "C:cx cy r", "R:x y w h rx", "L:x1 y1 x2 y2".
        static readonly Dictionary<string, string[]> Shapes = new Dictionary<string, string[]>
        {
            { "image-plus", new[] { "P:M16 5h6", "P:M19 2v6", "P:M21 11.5V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7.5",
                "P:m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21", "C:9 9 2" } },
            { "folder-plus", new[] { "P:M12 10v6", "P:M9 13h6",
                "P:M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z" } },
            { "check", new[] { "P:M20 6 9 17l-5-5" } },
            { "columns-2", new[] { "R:3 3 18 18 2", "P:M12 3v18" } },
            { "square-split-horizontal", new[] { "P:M8 19H5c-1 0-2-1-2-2V7c0-1 1-2 2-2h3", "P:M16 5h3c1 0 2 1 2 2v10c0 1-1 2-2 2h-3",
                "L:12 4 12 20" } },
            { "list-ordered", new[] { "P:M10 12h11", "P:M10 18h11", "P:M10 6h11", "P:M4 10h2", "P:M4 6h1v4", "P:M6 18H4c0-1 2-2 2-3s-1-1.5-2-1" } },
            { "list-x", new[] { "P:M11 12H3", "P:M16 6H3", "P:M16 18H3", "P:m19 10-4 4", "P:m15 10 4 4" } },
            { "clock", new[] { "C:12 12 10", "P:M12 6v6l4 2" } },
            { "check-check", new[] { "P:M18 6 7 17l-5-5", "P:m22 10-7.5 7.5L13 16" } },
            { "arrow-left-right", new[] { "P:M8 3 4 7l4 4", "P:M4 7h16", "P:m16 21 4-4-4-4", "P:M20 17H4" } },
            { "maximize", new[] { "P:M8 3H5a2 2 0 0 0-2 2v3", "P:M21 8V5a2 2 0 0 0-2-2h-3", "P:M3 16v3a2 2 0 0 0 2 2h3",
                "P:M16 21h3a2 2 0 0 0 2-2v-3" } },
            { "undo-2", new[] { "P:M9 14 4 9l5-5", "P:M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5a5.5 5.5 0 0 1-5.5 5.5H11" } },
            { "rotate-ccw", new[] { "P:M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8", "P:M3 3v5h5" } },
            { "sun", new[] { "C:12 12 4", "P:M12 2v2", "P:M12 20v2", "P:m4.93 4.93 1.41 1.41", "P:m17.66 17.66 1.41 1.41",
                "P:M2 12h2", "P:M20 12h2", "P:m6.34 17.66-1.41 1.41", "P:m19.07 4.93-1.41 1.41" } },
            { "moon", new[] { "P:M20.985 12.486a9 9 0 1 1-9.473-9.472c.405-.022.617.46.402.803a6 6 0 0 0 8.268 8.268c.344-.215.825-.004.803.401" } },
            { "settings", new[] { "P:M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915",
                "C:12 12 3" } },
            { "circle-help", new[] { "C:12 12 10", "P:M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3", "P:M12 17h.01" } },
            { "folder-open", new[] { "P:m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2" } },
            { "chevron-left", new[] { "P:m15 18-6-6 6-6" } },
            { "chevron-right", new[] { "P:m9 18 6-6-6-6" } },
            { "x", new[] { "P:M18 6 6 18", "P:m6 6 12 12" } },
            { "send", new[] { "P:M14.536 21.686a.5.5 0 0 0 .937-.024l6.5-19a.496.496 0 0 0-.635-.635l-19 6.5a.5.5 0 0 0-.024.937l7.93 3.18a2 2 0 0 1 1.112 1.11z",
                "P:m21.854 2.147-10.94 10.939" } },
            { "info", new[] { "C:12 12 10", "P:M12 16v-4", "P:M12 8h.01" } },
            { "triangle-alert", new[] { "P:m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3", "P:M12 9v4", "P:M12 17h.01" } },
            { "folder-input", new[] { "P:M2 9V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H20a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-1",
                "P:M2 13h10", "P:m9 16 3-3-3-3" } },
            { "trash-2", new[] { "P:M10 11v6", "P:M14 11v6", "P:M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6", "P:M3 6h18",
                "P:M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" } },
            { "file-x", new[] { "P:M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z", "P:M14 2v4a2 2 0 0 0 2 2h4",
                "P:m14.5 12.5-5 5", "P:m9.5 12.5 5 5" } },
            { "map-pin", new[] { "P:M20 10c0 4.993-5.539 10.193-7.399 11.799a1 1 0 0 1-1.202 0C9.539 20.193 4 14.993 4 10a8 8 0 0 1 16 0",
                "C:12 10 3" } },
        };

        static readonly Dictionary<string, GraphicsPath> Cache = new Dictionary<string, GraphicsPath>();

        // Draws the icon to fill box (square) in color. stroke is in view-box units (Lucide's default is 2).
        public static void Draw(Graphics g, string name, RectangleF box, Color color, float stroke = 2f)
        {
            GraphicsPath shape = Get(name);
            if (shape == null || box.Width <= 0) return;
            float s = box.Width / 24f;
            using (var path = (GraphicsPath)shape.Clone())
            using (var m = new Matrix(s, 0, 0, s, box.X, box.Y))
            using (var pen = new Pen(color, stroke * s) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round })
            {
                path.Transform(m);
                var oldSmoothing = g.SmoothingMode;
                var oldOffset = g.PixelOffsetMode;
                g.SmoothingMode = SmoothingMode.AntiAlias;
                g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                g.DrawPath(pen, path);
                g.SmoothingMode = oldSmoothing;
                g.PixelOffsetMode = oldOffset;
            }
        }

        static GraphicsPath Get(string name)
        {
            GraphicsPath path;
            if (Cache.TryGetValue(name, out path)) return path;
            string[] parts;
            if (!Shapes.TryGetValue(name, out parts)) return null;
            path = new GraphicsPath();
            foreach (var part in parts)
            {
                string data = part.Substring(2);
                float[] n;
                switch (part[0])
                {
                    case 'P': SvgPath.Append(path, data); break;
                    case 'C':
                        n = Numbers(data);
                        path.StartFigure();
                        path.AddEllipse(n[0] - n[2], n[1] - n[2], 2 * n[2], 2 * n[2]);
                        break;
                    case 'R':
                        n = Numbers(data);
                        path.StartFigure();
                        using (var r = RoundPaint.Path(new RectangleF(n[0], n[1], n[2], n[3]), n[4])) path.AddPath(r, false);
                        break;
                    case 'L':
                        n = Numbers(data);
                        path.StartFigure();
                        path.AddLine(n[0], n[1], n[2], n[3]);
                        break;
                }
            }
            Cache[name] = path;
            return path;
        }

        static float[] Numbers(string s)
        {
            var parts = s.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            var n = new float[parts.Length];
            for (int i = 0; i < parts.Length; i++) n[i] = float.Parse(parts[i], CultureInfo.InvariantCulture);
            return n;
        }
    }

    // Reads SVG path data (M L H V C S Q T A Z, absolute and relative) into a GraphicsPath. Open subpaths stay open.
    static class SvgPath
    {
        public static void Append(GraphicsPath path, string d)
        {
            int i = 0;
            char cmd = ' ';
            PointF cur = PointF.Empty, start = PointF.Empty, lastCtrl = PointF.Empty;
            char lastCmd = ' ';
            bool figureOpen = false;

            while (true)
            {
                SkipSeparators(d, ref i);
                if (i >= d.Length) break;
                char c = d[i];
                if (char.IsLetter(c)) { cmd = c; i++; }
                else if (cmd == ' ') throw new FormatException("Path data must start with a command: " + d);
                // After a moveto, further pairs are lineto (relative if the moveto was).
                bool rel = char.IsLower(cmd);
                char up = char.ToUpperInvariant(cmd);
                PointF basePt = rel ? cur : PointF.Empty;

                switch (up)
                {
                    case 'M':
                    {
                        var p = Add(basePt, Num(d, ref i), Num(d, ref i));
                        path.StartFigure();
                        figureOpen = true;
                        cur = start = p;
                        cmd = rel ? 'l' : 'L';
                        lastCmd = 'M';
                        continue;
                    }
                    case 'L':
                    {
                        var p = Add(basePt, Num(d, ref i), Num(d, ref i));
                        path.AddLine(cur, p);
                        cur = p;
                        break;
                    }
                    case 'H':
                    {
                        float x = Num(d, ref i) + (rel ? cur.X : 0);
                        var p = new PointF(x, cur.Y);
                        path.AddLine(cur, p);
                        cur = p;
                        break;
                    }
                    case 'V':
                    {
                        float y = Num(d, ref i) + (rel ? cur.Y : 0);
                        var p = new PointF(cur.X, y);
                        path.AddLine(cur, p);
                        cur = p;
                        break;
                    }
                    case 'C':
                    {
                        var c1 = Add(basePt, Num(d, ref i), Num(d, ref i));
                        var c2 = Add(basePt, Num(d, ref i), Num(d, ref i));
                        var p = Add(basePt, Num(d, ref i), Num(d, ref i));
                        path.AddBezier(cur, c1, c2, p);
                        lastCtrl = c2;
                        cur = p;
                        break;
                    }
                    case 'S':
                    {
                        var c1 = lastCmd == 'C' || lastCmd == 'S' ? Reflect(lastCtrl, cur) : cur;
                        var c2 = Add(basePt, Num(d, ref i), Num(d, ref i));
                        var p = Add(basePt, Num(d, ref i), Num(d, ref i));
                        path.AddBezier(cur, c1, c2, p);
                        lastCtrl = c2;
                        cur = p;
                        break;
                    }
                    case 'Q':
                    {
                        var q = Add(basePt, Num(d, ref i), Num(d, ref i));
                        var p = Add(basePt, Num(d, ref i), Num(d, ref i));
                        AddQuad(path, cur, q, p);
                        lastCtrl = q;
                        cur = p;
                        break;
                    }
                    case 'T':
                    {
                        var q = lastCmd == 'Q' || lastCmd == 'T' ? Reflect(lastCtrl, cur) : cur;
                        var p = Add(basePt, Num(d, ref i), Num(d, ref i));
                        AddQuad(path, cur, q, p);
                        lastCtrl = q;
                        cur = p;
                        break;
                    }
                    case 'A':
                    {
                        float rx = Num(d, ref i), ry = Num(d, ref i), rot = Num(d, ref i);
                        bool large = Flag(d, ref i), sweep = Flag(d, ref i);
                        var p = Add(basePt, Num(d, ref i), Num(d, ref i));
                        AddArc(path, cur, rx, ry, rot, large, sweep, p);
                        cur = p;
                        break;
                    }
                    case 'Z':
                        if (figureOpen) path.CloseFigure();
                        figureOpen = false;
                        cur = start;
                        lastCmd = 'Z';
                        continue;
                    default:
                        throw new FormatException("Unknown path command " + cmd);
                }
                lastCmd = up;
            }
        }

        static PointF Add(PointF b, float x, float y) { return new PointF(b.X + x, b.Y + y); }
        static PointF Reflect(PointF ctrl, PointF about) { return new PointF(2 * about.X - ctrl.X, 2 * about.Y - ctrl.Y); }

        static void AddQuad(GraphicsPath path, PointF p0, PointF q, PointF p)
        {
            var c1 = new PointF(p0.X + 2f / 3 * (q.X - p0.X), p0.Y + 2f / 3 * (q.Y - p0.Y));
            var c2 = new PointF(p.X + 2f / 3 * (q.X - p.X), p.Y + 2f / 3 * (q.Y - p.Y));
            path.AddBezier(p0, c1, c2, p);
        }

        // SVG's endpoint arc, turned into its centre form and drawn as Béziers of at most 90 degrees each
        // (SVG 1.1, appendix F.6.5).
        static void AddArc(GraphicsPath path, PointF p0, float rx, float ry, float rotDeg, bool large, bool sweep, PointF p1)
        {
            if (rx == 0 || ry == 0 || (p0.X == p1.X && p0.Y == p1.Y)) { if (p0 != p1) path.AddLine(p0, p1); return; }
            double phi = rotDeg * Math.PI / 180, cos = Math.Cos(phi), sin = Math.Sin(phi);
            double dx = (p0.X - p1.X) / 2.0, dy = (p0.Y - p1.Y) / 2.0;
            double x1 = cos * dx + sin * dy, y1 = -sin * dx + cos * dy;
            double a = Math.Abs(rx), b = Math.Abs(ry);
            double lambda = x1 * x1 / (a * a) + y1 * y1 / (b * b);
            if (lambda > 1) { double s = Math.Sqrt(lambda); a *= s; b *= s; }
            double num = a * a * b * b - a * a * y1 * y1 - b * b * x1 * x1;
            double den = a * a * y1 * y1 + b * b * x1 * x1;
            double coef = Math.Sqrt(Math.Max(0, num / den)) * (large == sweep ? -1 : 1);
            double cx1 = coef * a * y1 / b, cy1 = -coef * b * x1 / a;
            double cx = cos * cx1 - sin * cy1 + (p0.X + p1.X) / 2.0, cy = sin * cx1 + cos * cy1 + (p0.Y + p1.Y) / 2.0;
            double t1 = Angle(1, 0, (x1 - cx1) / a, (y1 - cy1) / b);
            double dt = Angle((x1 - cx1) / a, (y1 - cy1) / b, (-x1 - cx1) / a, (-y1 - cy1) / b);
            if (!sweep && dt > 0) dt -= 2 * Math.PI;
            else if (sweep && dt < 0) dt += 2 * Math.PI;

            int segs = (int)Math.Ceiling(Math.Abs(dt) / (Math.PI / 2) - 1e-9);
            double step = dt / segs, k = 4.0 / 3 * Math.Tan(step / 4);
            PointF from = p0;
            for (int s = 0; s < segs; s++)
            {
                double ta = t1 + s * step, tb = ta + step;
                double ca = Math.Cos(ta), sa = Math.Sin(ta), cb = Math.Cos(tb), sb = Math.Sin(tb);
                var c1 = Point(cx, cy, a, b, cos, sin, ca - k * sa, sa + k * ca);
                var c2 = Point(cx, cy, a, b, cos, sin, cb + k * sb, sb - k * cb);
                var to = s == segs - 1 ? p1 : Point(cx, cy, a, b, cos, sin, cb, sb);
                path.AddBezier(from, c1, c2, to);
                from = to;
            }
        }

        static PointF Point(double cx, double cy, double a, double b, double cos, double sin, double ux, double uy)
        {
            double x = a * ux, y = b * uy;
            return new PointF((float)(cos * x - sin * y + cx), (float)(sin * x + cos * y + cy));
        }

        static double Angle(double ux, double uy, double vx, double vy)
        {
            return Math.Atan2(ux * vy - uy * vx, ux * vx + uy * vy);
        }

        static void SkipSeparators(string d, ref int i)
        {
            while (i < d.Length && (d[i] == ' ' || d[i] == ',' || d[i] == '\t' || d[i] == '\n' || d[i] == '\r')) i++;
        }

        // A number: optional sign, digits, a point, digits, an exponent. "1-2" is two numbers, ".5.5" too.
        static float Num(string d, ref int i)
        {
            SkipSeparators(d, ref i);
            int start = i;
            if (i < d.Length && (d[i] == '-' || d[i] == '+')) i++;
            bool dot = false;
            while (i < d.Length && (char.IsDigit(d[i]) || (d[i] == '.' && !dot)))
            {
                if (d[i] == '.') dot = true;
                i++;
            }
            if (i < d.Length && (d[i] == 'e' || d[i] == 'E'))
            {
                i++;
                if (i < d.Length && (d[i] == '-' || d[i] == '+')) i++;
                while (i < d.Length && char.IsDigit(d[i])) i++;
            }
            if (i == start) throw new FormatException("Expected a number at " + start + " in " + d);
            return float.Parse(d.Substring(start, i - start), NumberStyles.Float, CultureInfo.InvariantCulture);
        }

        // Arc flags are one digit and may touch the next number ("0 01" or "1-2").
        static bool Flag(string d, ref int i)
        {
            SkipSeparators(d, ref i);
            if (i >= d.Length || (d[i] != '0' && d[i] != '1')) throw new FormatException("Expected an arc flag at " + i + " in " + d);
            return d[i++] == '1';
        }
    }
}
