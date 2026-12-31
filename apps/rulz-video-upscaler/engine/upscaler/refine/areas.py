"""Boxes: cut one part of a clip so it fills a single window of the Refine Details LoRA (1024x576), and lay the refined
part back over its place with a soft edge."""
import cv2
import numpy as np

from .. import media
from . import faithful

TILE_W, TILE_H = 1024, 576
REFERENCE_WIDTH = 380  # widest a photo is laid inside a box's window (it is never enlarged)


def area_box(w, h, cx, cy, size):
    """16:9 box inside a w x h frame: size = its width as a share of the frame width, (cx, cy) = its centre."""
    box_w = int(np.clip(round(w * float(size) / 2) * 2, 32, w // 2 * 2))
    box_h = int(round(box_w * 9 / 16 / 2) * 2)
    if box_h > h:
        box_h = h // 2 * 2
        box_w = int(box_h * 16 / 9) // 2 * 2
    x0 = int(np.clip(round(cx - box_w / 2), 0, w - box_w))
    y0 = int(np.clip(round(cy - box_h / 2), 0, h - box_h))
    return x0, y0, box_w, box_h


def enlarge(crop):
    shrink = crop.shape[1] > TILE_W
    return cv2.resize(crop, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LANCZOS4)


def place_reference(photo, ref_x=TILE_W / 2, ref_y=TILE_H / 2, ref_w=REFERENCE_WIDTH):
    """Lay the photo on a grey canvas of one window, centred at (ref_x, ref_y), ref_w pixels wide.
    A photo is never enlarged: the reference has to carry real detail."""
    image = media.read_image(photo)
    out = np.full((TILE_H, TILE_W, 3), 128, np.uint8)
    scale = min(1.0, float(ref_w) / image.shape[1], TILE_H / image.shape[0], TILE_W / image.shape[1])
    if scale < 1:
        image = cv2.resize(image, (max(int(image.shape[1] * scale), 2), max(int(image.shape[0] * scale), 2)), interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    x = int(np.clip(round(ref_x - w / 2), 0, TILE_W - w))
    y = int(np.clip(round(ref_y - h / 2), 0, TILE_H - h))
    out[y:y + h, x:x + w] = image
    return out


def box_at(box, index):
    """A box is (x0, y0, w, h), or one such box per frame of the clip when it follows something (same w and h throughout)."""
    if box and isinstance(box[0], (list, tuple)):
        return tuple(box[min(max(int(index), 0), len(box) - 1)])
    return tuple(box)


def cut_area(clip, box, target, on_frame=lambda index: None):
    """The boxed part of every frame, enlarged to one window, as a near-lossless clip. -> number of frames"""
    with media.Writer(target, TILE_W, TILE_H, clip.fps, crf=4) as writer:
        for index, frame in enumerate(media.frames_of(clip)):
            x0, y0, box_w, box_h = box_at(box, index)
            writer.write(enlarge(frame[y0:y0 + box_h, x0:x0 + box_w]))
            on_frame(index + 1)
        return writer.count


def soft_mask(h, w, touches):
    """1 in the middle, fading to 0 at the box edge; a side lying on the frame border stays solid."""
    edge = max(int(round(min(h, w) * 0.115)), 2)
    left, top, right, bottom = [0 if touch else edge for touch in touches]
    mask = np.zeros((h, w), np.float32)
    mask[top:h - bottom, left:w - right] = 1
    return cv2.GaussianBlur(mask, (0, 0), edge / 2, borderType=cv2.BORDER_REPLICATE)[..., None]


class Layer:
    """Lays refined boxes over a picture of any size. The boxes are in pixels of the source (source_w x source_h)."""

    def __init__(self, source_w, source_h, width, height):
        self.source_w, self.source_h, self.width, self.height = source_w, source_h, width, height
        self.masks = {}

    def lay(self, out, box, index, piece):
        """out: the picture as float32, changed in place."""
        width, height = self.width, self.height
        x0, y0, box_w, box_h = box_at(box, index)
        w, h = int(round(box_w * width / self.source_w)), int(round(box_h * height / self.source_h))
        left = min(max(int(round(x0 * width / self.source_w)), 0), width - w)
        top = min(max(int(round(y0 * height / self.source_h)), 0), height - h)
        touches = (x0 <= 0, y0 <= 0, x0 + box_w >= self.source_w, y0 + box_h >= self.source_h)
        mask = self.masks.get((w, h, touches))
        if mask is None:
            mask = self.masks[(w, h, touches)] = soft_mask(h, w, touches)
        right, bottom = left + w, top + h
        piece = cv2.resize(piece, (w, h), interpolation=cv2.INTER_AREA if w < piece.shape[1] else cv2.INTER_LANCZOS4)
        out[top:bottom, left:right] = piece.astype(np.float32) * mask + out[top:bottom, left:right] * (1 - mask)


def _held(reader):
    """The frames of a reader, and past its end the last one again and again."""
    last = None
    try:
        for last in reader:
            yield last
        while last is not None:
            yield last
    finally:
        reader.close()


def _laid(clip, base, refined):
    """The frames of the base with the boxes over them."""
    layer = Layer(clip.width, clip.height, base.width, base.height)
    readers = [(box, _held(media.frames_of(piece))) for box, piece in refined]
    try:
        for index, frame in enumerate(media.frames_of(base)):
            if readers:
                out = frame.astype(np.float32)
                for box, reader in readers:
                    piece = next(reader, None)
                    if piece is not None:
                        layer.lay(out, box, index, piece)
                frame = out.round().clip(0, 255).astype(np.uint8)
            yield frame
    finally:
        for _, reader in readers:
            reader.close()


def paste_back(clip, base, refined, target, on_frame=lambda index: None, on_kept=None):
    """clip: what the boxes were cut from. base: the clip itself, or a finished version of it at any size.
    refined: [(box in the clip's pixels, refined area clip)]. on_kept: stay true to the clip (faithful.py), and tell for
    every frame where it is the clip's. -> the finished clip, without sound, at the base's size."""
    laid, own = _laid(clip, base, refined), _held(media.frames_of(clip))
    try:
        with media.Writer(target, base.width, base.height, clip.fps) as writer:
            for index, (frame, kept) in enumerate(faithful.film(zip(laid, own)) if on_kept else ((frame, None) for frame in laid)):
                writer.write(frame)
                if on_kept:
                    on_kept(index, kept)
                on_frame(index + 1)
    finally:
        laid.close()
        own.close()
    return str(target)
