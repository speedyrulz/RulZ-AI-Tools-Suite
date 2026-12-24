using System.Collections.Generic;
using System.Globalization;
using System.Windows;
using System.Windows.Data;
using System.Windows.Documents;
using System.Windows.Media;
using System.Windows.Shapes;

namespace RulZImageGrid
{
    // Lucide icons (lucide-react 0.544.0, the version the RulZ Design Guide names), drawn from their SVG shapes so they
    // are sharp at every size and DPI: 24-unit view box, 2-unit outline with round ends and joins. WPF's path markup
    // reads SVG path data as it is.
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
        // Each icon is a list of elements: "P:<path data>" or "C:cx cy r".
        internal static readonly Dictionary<string, string[]> Shapes = new Dictionary<string, string[]>
        {
            { "image-plus", new[] { "P:M16 5h6", "P:M19 2v6", "P:M21 11.5V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7.5",
                "P:m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21", "C:9 9 2" } },
            { "image-minus", new[] { "P:M21 9v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7", "P:M16 5h6", "C:9 9 2",
                "P:m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21" } },
            { "arrow-down-a-z", new[] { "P:m3 16 4 4 4-4", "P:M7 20V4", "P:M20 8h-5", "P:M15 10V6.5a2.5 2.5 0 0 1 5 0V10",
                "P:M15 14h5l-5 6h5" } },
            { "trash-2", new[] { "P:M10 11v6", "P:M14 11v6", "P:M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6", "P:M3 6h18",
                "P:M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" } },
            { "download", new[] { "P:M12 15V3", "P:M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4", "P:m7 10 5 5 5-5" } },
            { "maximize", new[] { "P:M8 3H5a2 2 0 0 0-2 2v3", "P:M21 8V5a2 2 0 0 0-2-2h-3", "P:M3 16v3a2 2 0 0 0 2 2h3",
                "P:M16 21h3a2 2 0 0 0 2-2v-3" } },
            { "sun", new[] { "C:12 12 4", "P:M12 2v2", "P:M12 20v2", "P:m4.93 4.93 1.41 1.41", "P:m17.66 17.66 1.41 1.41",
                "P:M2 12h2", "P:M20 12h2", "P:m6.34 17.66-1.41 1.41", "P:m19.07 4.93-1.41 1.41" } },
            { "moon", new[] { "P:M20.985 12.486a9 9 0 1 1-9.473-9.472c.405-.022.617.46.402.803a6 6 0 0 0 8.268 8.268c.344-.215.825-.004.803.401" } },
            { "settings", new[] { "P:M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915",
                "C:12 12 3" } },
            { "circle-help", new[] { "C:12 12 10", "P:M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3", "P:M12 17h.01" } },
            { "x", new[] { "P:M18 6 6 18", "P:m6 6 12 12" } },
            { "minus", new[] { "P:M5 12h14" } },
            { "plus", new[] { "P:M5 12h14", "P:M12 5v14" } },
            { "info", new[] { "C:12 12 10", "P:M12 16v-4", "P:M12 8h.01" } },
            { "triangle-alert", new[] { "P:m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3", "P:M12 9v4", "P:M12 17h.01" } },
            // Lucide draws the outer square as a rect (3 3 18 18, radius 2); this path is that rect.
            { "grid-3x3", new[] { "P:M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z", "P:M3 9h18", "P:M3 15h18",
                "P:M9 3v18", "P:M15 3v18" } },
            { "circle-x", new[] { "C:12 12 10", "P:m15 9-6 6", "P:m9 9 6 6" } },
        };

        static readonly Dictionary<string, Geometry> cache = new Dictionary<string, Geometry>();

        /// <summary>The icon's outline in its 24-unit box.</summary>
        internal static Geometry Geometry(string name)
        {
            if (cache.TryGetValue(name, out var g)) return g;
            var group = new GeometryGroup { FillRule = FillRule.Nonzero };
            foreach (var part in Shapes[name])
            {
                string data = part.Substring(2);
                double[] n = null;
                if (part[0] != 'P')
                {
                    var bits = data.Split(' ');
                    n = new double[bits.Length];
                    for (int i = 0; i < bits.Length; i++) n[i] = double.Parse(bits[i], CultureInfo.InvariantCulture);
                }
                switch (part[0])
                {
                    case 'P': group.Children.Add(System.Windows.Media.Geometry.Parse(data)); break;
                    case 'C': group.Children.Add(new EllipseGeometry(new Point(n[0], n[1]), n[2], n[2])); break;
                }
            }
            group.Freeze();
            cache[name] = group;
            return group;
        }

        /// <summary>
        /// The icon at <paramref name="size"/> pixels, outlined in the text colour around it (a button's foreground), so
        /// it follows hover, disabled and the theme the way the button's words do.
        /// </summary>
        public static Path Make(string name, double size)
        {
            double k = size / 24;
            var geo = Geometry(name).Clone();
            geo.Transform = new ScaleTransform(k, k);
            var p = new Path
            {
                Data = geo,
                Width = size,
                Height = size,
                StrokeThickness = 2 * k,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round,
                StrokeLineJoin = PenLineJoin.Round,
                SnapsToDevicePixels = false,
                VerticalAlignment = VerticalAlignment.Center,
                HorizontalAlignment = HorizontalAlignment.Center,
            };
            p.SetBinding(Shape.StrokeProperty, new Binding { Path = new PropertyPath(TextElement.ForegroundProperty), RelativeSource = RelativeSource.Self });
            return p;
        }
    }
}
