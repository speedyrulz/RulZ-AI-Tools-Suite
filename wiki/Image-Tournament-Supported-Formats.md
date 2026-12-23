# Supported Formats

| Format | Extensions | Notes |
|---|---|---|
| JPEG | `.jpg` `.jpeg` `.jpe` `.jfif` | |
| PNG | `.png` | |
| BMP | `.bmp` `.dib` | |
| GIF | `.gif` | Shows the first frame only |
| TIFF | `.tif` `.tiff` | |
| WebP | `.webp` | |
| Icons | `.ico` | |
| JPEG XR | `.jxr` `.wdp` | |
| HEIC / HEIF | `.heic` `.heif` | Needs the matching Windows codec extension |
| AVIF | `.avif` | Needs the matching Windows codec extension |

## Notes

- **Camera rotation** (the EXIF orientation setting) is applied automatically, so phone photos show the right way up.
- **HEIC/HEIF and AVIF** only open if Windows can already open them. If they don't, the app says so. Install the matching extension from the Microsoft Store: *HEIF Image Extensions* (free) for HEIF, plus *HEVC Video Extensions* (a small charge) for iPhone HEIC photos, and *AV1 Video Extension* (free) for AVIF.
- **Hidden files** are skipped when you add a folder.
- Very large images, such as 6000 × 4000 photos, work fine. The app keeps smaller copies for fast drawing when zoomed out.
- Images are loaded into memory, so the files themselves are never locked. That's what lets the app move or delete them while the tournament is running.

If a file can't be opened, the app shows "Couldn't open this image" in its place. You can still pick the other image, and the broken one is treated like any other loser.
