#!/usr/bin/env python3
"""Draw the dictation pill to a PNG, so a change to its look can be seen without dictating.

    .venv/bin/python scripts/render-overlay.py /tmp/pill.png [aurora|ember|mint|mono] [hero]

Rows: silence, soft speech, loud speech, a word just ended, finishing (two moments).
Left half on a light page, right half on a dark one.

    .venv/bin/python scripts/render-overlay.py /tmp/caption.png [theme] caption [top]

draws the caption rows instead: the pill listening with a short and a long caption beside it, and
an auto-learn toast, which shows between dictations while the pill is hidden (its spot outlined).
With `top` the pill sits at the top of the screen ([ui] pill_position) and both go below it.
"""
import sys
from pathlib import Path

from AppKit import (NSAffineTransform, NSBitmapImageRep, NSCalibratedRGBColorSpace, NSColor,
                    NSGraphicsContext, NSMakeRect, NSPNGFileType, NSRectFill)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dictum import overlay as ov  # noqa: E402

SCALE, CELL_W, CELL_H = 4, 190, 64


def history(levels):
    h = []
    for level in reversed(levels):
        h = ov.push(h, level)
    return h


ROWS = [
    ("silence", ov.LISTENING, history([0.0] * 9), 0.3),
    ("soft", ov.LISTENING, history([0.35, 0.3, 0.38, 0.22, 0.3, 0.18, 0.25, 0.12, 0.1]), 0.9),
    ("loud", ov.LISTENING, history([1.0, 0.85, 0.95, 0.7, 0.8, 0.55, 0.6, 0.4, 0.3]), 1.4),
    ("word just ended", ov.LISTENING, history([0.05, 0.1, 0.3, 0.7, 0.9, 0.6, 0.3, 0.1, 0.0]), 2.2),
    ("finishing a", ov.FINISHING, [], 0.25),
    ("finishing b", ov.FINISHING, [], 0.55),
]


HERO = [ROWS[0], ROWS[2], ROWS[3], ROWS[4]]     # silence, speaking, a word just ended, finishing


def hero(out, theme=ov.DEFAULT_THEME):
    """One dark strip of four pills, for the README."""
    cell_w, cell_h = 150, 58
    w, h = len(HERO) * cell_w * SCALE, cell_h * SCALE
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, w, h, 8, 4, True, False, NSCalibratedRGBColorSpace, 0, 0)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))
    scale = NSAffineTransform.transform()
    scale.scaleBy_(SCALE)
    scale.concat()
    NSColor.colorWithCalibratedWhite_alpha_(0.09, 1).set()
    NSRectFill(NSMakeRect(0, 0, len(HERO) * cell_w, cell_h))
    for col, (_name, mode, hist, t) in enumerate(HERO):
        move = NSAffineTransform.transform()
        move.translateXBy_yBy_(col * cell_w + (cell_w - ov.PILL_W) / 2, (cell_h - ov.PILL_H) / 2)
        move.concat()
        ov.draw_pill(ov.PILL_W, ov.PILL_H, ov.bar_heights(mode, hist, t), ov.bar_alphas(mode, hist, t),
                     ov.bar_colors(theme, mode, hist, t))
        move.invert()
        move.concat()
    NSGraphicsContext.restoreGraphicsState()
    rep.representationUsingType_properties_(NSPNGFileType, None).writeToFile_atomically_(out, True)
    print(out, f"{w}x{h}")


CAPTIONS = [
    ("caption", "so I think we should meet"),
    ("caption", "um so I think we should like meet on Tuesday no wait Wednesday at three to go over the launch "
                "and then send the notes to everyone"),
    ("toast", ov.toast_text(["Kestrolon"])),
]


def ghost(x, y):
    """The hidden pill's spot, outlined, so the toast's place beside it can be judged."""
    from AppKit import NSBezierPath

    outline = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
        NSMakeRect(x + 0.5, y + 0.5, ov.PILL_W - 1, ov.PILL_H - 1), ov.PILL_H / 2, ov.PILL_H / 2)
    outline.setLineWidth_(1.0)
    outline.setLineDash_count_phase_([3.0, 3.0], 2, 0.0)
    NSColor.colorWithCalibratedWhite_alpha_(0.5, 0.6).set()
    outline.stroke()


def captions(out, theme=ov.DEFAULT_THEME, position=ov.DEFAULT_POSITION):
    """The pill listening with the words heard so far beside it, and a toast with the pill hidden,
    on a light and a dark page, with the pill at the bottom of its cell or (top) at the top."""
    cell_w, cell_h = 500, 84
    w, h = 2 * cell_w * SCALE, len(CAPTIONS) * cell_h * SCALE
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, w, h, 8, 4, True, False, NSCalibratedRGBColorSpace, 0, 0)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))
    scale = NSAffineTransform.transform()
    scale.scaleBy_(SCALE)
    scale.concat()
    hist = history([0.35, 0.3, 0.38, 0.22, 0.3, 0.18, 0.25, 0.12, 0.1])
    for col, page in enumerate((NSColor.colorWithCalibratedWhite_alpha_(0.97, 1),
                                NSColor.colorWithCalibratedWhite_alpha_(0.11, 1))):
        page.set()
        NSRectFill(NSMakeRect(col * cell_w, 0, cell_w, len(CAPTIONS) * cell_h))
        for row, (kind, raw) in enumerate(CAPTIONS):
            text = ov.caption_tail(raw, ov.CAP_MAX_W - 2 * ov.CAP_PAD_X, ov.measure_text)
            cw, ch = ov.caption_size(text, ov.measure_text)
            cell_y = (len(CAPTIONS) - 1 - row) * cell_h
            # the pill's spot in this cell: the bottom margin, or the top one, as on a real screen
            base_y = ov.pill_origin(position, 0, cell_y, 0, cell_h)[1] if position != ov.DEFAULT_POSITION else cell_y + 10
            cx = col * cell_w + cell_w / 2
            if kind == "toast":          # between dictations: the pill is hidden, the toast is not
                ghost(cx - ov.PILL_W / 2, base_y)
            else:
                move = NSAffineTransform.transform()
                move.translateXBy_yBy_(cx - ov.PILL_W / 2, base_y)
                move.concat()
                ov.draw_pill(ov.PILL_W, ov.PILL_H, ov.bar_heights(ov.LISTENING, hist, 0.9),
                             ov.bar_alphas(ov.LISTENING, hist, 0.9), ov.bar_colors(theme, ov.LISTENING, hist, 0.9))
                move.invert()
                move.concat()
            move = NSAffineTransform.transform()
            move.translateXBy_yBy_(*ov.caption_origin(position, cx - ov.PILL_W / 2, base_y, cw, ch))
            move.concat()
            ov.draw_caption(cw, ch, text)
            move.invert()
            move.concat()
    NSGraphicsContext.restoreGraphicsState()
    rep.representationUsingType_properties_(NSPNGFileType, None).writeToFile_atomically_(out, True)
    print(out, f"{w}x{h}")


def main(out, theme=ov.DEFAULT_THEME):
    w, h = 2 * CELL_W * SCALE, len(ROWS) * CELL_H * SCALE
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, w, h, 8, 4, True, False, NSCalibratedRGBColorSpace, 0, 0)
    ctx = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(ctx)
    scale = NSAffineTransform.transform()
    scale.scaleBy_(SCALE)
    scale.concat()
    for col, page in enumerate((NSColor.colorWithCalibratedWhite_alpha_(0.97, 1), NSColor.colorWithCalibratedWhite_alpha_(0.11, 1))):
        page.set()
        NSRectFill(NSMakeRect(col * CELL_W, 0, CELL_W, len(ROWS) * CELL_H))
        for row, (_name, mode, hist, t) in enumerate(ROWS):
            move = NSAffineTransform.transform()
            x = col * CELL_W + (CELL_W - ov.PILL_W) / 2
            y = (len(ROWS) - 1 - row) * CELL_H + (CELL_H - ov.PILL_H) / 2
            move.translateXBy_yBy_(x, y)
            move.concat()
            ov.draw_pill(ov.PILL_W, ov.PILL_H, ov.bar_heights(mode, hist, t), ov.bar_alphas(mode, hist, t),
                         ov.bar_colors(theme, mode, hist, t))
            move.invert()
            move.concat()
    NSGraphicsContext.restoreGraphicsState()
    rep.representationUsingType_properties_(NSPNGFileType, None).writeToFile_atomically_(out, True)
    print(out, f"{w}x{h}")


if __name__ == "__main__":
    if "caption" in sys.argv[2:]:
        captions(sys.argv[1], next((a for a in sys.argv[2:] if a in ov.THEMES), ov.DEFAULT_THEME),
                 next((a for a in sys.argv[2:] if a in ov.POSITIONS), ov.DEFAULT_POSITION))
    elif "hero" in sys.argv[3:]:
        hero(sys.argv[1], sys.argv[2])
    else:
        out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dictum-pill.png"
        main(out, *sys.argv[2:3])
        captions(str(Path(out).with_name(Path(out).stem + "-captions.png")), *sys.argv[2:3])
