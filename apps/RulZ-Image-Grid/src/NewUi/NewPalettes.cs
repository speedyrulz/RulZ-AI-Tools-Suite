using System.Windows.Media;

namespace RulZImageGrid
{
    // The new look's colours: the comfortable tokens of the RulZ Design Guide (tokens.json, 2026-12-19), both themes,
    // the same values as RulZ Image Tournament's new look. They fill the brush keys the old look uses, so Theme.xaml's
    // keys keep their meaning: Back = comfortable-bg, Panel = comfortable-panel, Control = comfortable-panel-2,
    // Dim = comfortable-muted. Workspace (behind the grid) is comfortable-rail in dark and comfortable-hover in light.
    static class NewPalettes
    {
        static Color Hex(int rgb) => Color.FromRgb((byte)(rgb >> 16), (byte)(rgb >> 8), (byte)rgb);

        // accent at 86% over the page: the dark theme's primary hover gets darker, because white on accent-hover is
        // only 3.8:1 there.
        static Color Over(Color top, Color under, double amount) => Color.FromRgb(
            (byte)(top.R * amount + under.R * (1 - amount) + 0.5),
            (byte)(top.G * amount + under.G * (1 - amount) + 0.5),
            (byte)(top.B * amount + under.B * (1 - amount) + 0.5));

        public static readonly Palette Dark = new Palette
        {
            Rail = Hex(0x0a0a0c),
            Back = Hex(0x111114),
            Panel = Hex(0x1a1a1e),
            Control = Hex(0x242429),
            Hover = Hex(0x2e2e35),
            Border = Hex(0x33333b),
            BorderStrong = Hex(0x6e6e79),
            Text = Hex(0xf5f5f6),
            Body = Hex(0xd6d6dc),
            Dim = Hex(0xbcbcc4),
            Faint = Hex(0x9a9aa5),
            Accent = Hex(0xed000d),
            AccentText = Hex(0xff6b72),
            AccentFill = Hex(0xed000d),
            AccentFillHover = Over(Hex(0xed000d), Hex(0x111114), 0.86),
            AccentPressed = Over(Hex(0xed000d), Hex(0x111114), 0.74),
            AccentSoft = Color.FromArgb(33, 237, 0, 13), // accent at 13%
            AccentDisabledBg = Hex(0x5c0a0f),
            AccentDisabledFg = Hex(0xf0b4b7),
            OnAccent = Colors.White,
            Workspace = Hex(0x0a0a0c),
            Ok = Hex(0x4ade80),
            WarnText = Hex(0xfcd679),
            DangerBg = Hex(0x3a0c0f),
            DangerText = Hex(0xff8a8e),
            DangerBorder = Hex(0x6b1418),
            DangerHover = Hex(0x4a1014),
            LogoResource = "RulZ.ImageGrid.logo.png",
            MarkResource = "RulZ.ImageGrid.mark.png",
        };

        public static readonly Palette Light = new Palette
        {
            IsLight = true,
            Rail = Hex(0xe8e8ed),
            Back = Hex(0xf3f3f6),
            Panel = Hex(0xffffff),
            Control = Hex(0xeeeef2),
            Hover = Hex(0xe2e2e8),
            Border = Hex(0xd5d5dc),
            BorderStrong = Hex(0x85858f),
            Text = Hex(0x111114),
            Body = Hex(0x2a2a30),
            Dim = Hex(0x55565e),
            Faint = Hex(0x64656d),
            Accent = Hex(0xed000d),
            AccentText = Hex(0xc8000b),
            AccentFill = Hex(0xed000d),
            AccentFillHover = Hex(0xc8000b), // accent-hover
            AccentPressed = Hex(0xa8000a),
            AccentSoft = Color.FromArgb(20, 237, 0, 13), // accent at 8%
            AccentDisabledBg = Hex(0xf7c1c4),
            AccentDisabledFg = Hex(0x7d1017),
            OnAccent = Colors.White,
            Workspace = Hex(0xe2e2e8),
            Ok = Hex(0x15803d),
            WarnText = Hex(0x8a5300),
            DangerBg = Hex(0xfdecec),
            DangerText = Hex(0xb4000a),
            DangerBorder = Hex(0xf5b8bb),
            DangerHover = Hex(0xfbd8da),
            LogoResource = "RulZ.ImageGrid.logo-light.png",
            MarkResource = "RulZ.ImageGrid.mark-light.png",
        };
    }
}
