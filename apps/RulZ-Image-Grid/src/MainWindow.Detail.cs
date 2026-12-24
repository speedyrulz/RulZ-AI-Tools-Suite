using System.Linq;
using System.Windows;

namespace RulZImageGrid
{
    // The detail: an area that is marked on one image and shown enlarged for every image of the grid.
    public partial class MainWindow
    {
        internal static readonly string[] DetailPlaceNames = { "Under each image", "Instead of the image" };
        internal const string DetailOutlineName = "Red outline on the whole image";
        internal const string NoOutlineWhy = "With the detail instead of the image, there is no whole image to draw it on.";
        internal const string DetailHint = "Right-click an image and choose Mark a detail… to show the same area of every image enlarged.";
        internal const string OtherShapeWhy = "This image has another shape than when it was added. Remove it from the grid and add it again";
        const string OnNetworkWhy = "This image is on the network, and you chose not to look for it there";

        /// <summary>Why a detail can't be marked on an image, or null when it can.</summary>
        string WhyNoMarking(Cell cell)
        {
            if (cell.Image.Refused) return OnNetworkWhy;
            if (!unreadable.TryGetValue(cell.Id, out string why)) return null;
            if (why == ShapeChanged) return OtherShapeWhy;
            return why == NotFound ? "This image can't be found, so nothing can be marked on it" : "This image can't be opened, so nothing can be marked on it";
        }

        /// <summary>Asks for the area on one image, and shows it for all of them.</summary>
        void MarkDetail(int id)
        {
            int i = IndexOf(id);
            if (i < 0 || cells[i].IsEmpty) return;
            var image = cells[i].Image;
            bool mixed = cells.Any(c => !c.IsEmpty && !ImageLoader.SameShape(c.Image.PixelW, c.Image.PixelH, image.PixelW, image.PixelH));
            var chosen = DetailWindow.Ask(this, image, thumbs.TryGetValue(id, out var thumb) ? thumb : null, S, mixed, LetGo);
            if (chosen == null || closed) return;
            // Folders that were still loading may have made another grid while the window was open.
            if (IndexOf(id) < 0)
            {
                statusText.Text = "The grid changed meanwhile. Try again.";
                return;
            }
            // An area marked on another image can have come out between this one's pixels: left alone, it stays as it was.
            bool same = S.Detail is Rect was && DetailArea.In(was, image.PixelW, image.PixelH) == chosen.Area;
            if (!same) S.Detail = DetailArea.Share(chosen.Area, image.PixelW, image.PixelH);
            S.DetailInstead = chosen.Instead;
            S.DetailOutline = chosen.Outline;
            Record("marking a detail");
            ShowSettings();
            Rebuild();
            statusText.Text = $"Showing a detail of every image {(S.DetailInstead ? "instead of the image" : "under it")}. To go back, choose Clear detail.";
        }

        internal void ClearDetail()
        {
            if (S.Detail == null) return;
            S.Detail = null;
            Record("clearing the detail");
            Rebuild();
            statusText.Text = "Cleared the detail.";
        }

        /// <summary>The detail's options do something only while there is one.</summary>
        void ShowDetailState()
        {
            bool on = S.Detail != null;
            detailCombo.IsEnabled = clearDetailButton.IsEnabled = on;
            detailOutlineCheck.IsEnabled = on && !S.DetailInstead;
            string none = on ? null : "There is no detail. " + DetailHint;
            detailCombo.ToolTip = clearDetailButton.ToolTip = none;
            detailOutlineCheck.ToolTip = none ?? (S.DetailInstead ? NoOutlineWhy : null);
        }
    }
}
