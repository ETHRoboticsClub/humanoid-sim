"""The printed marker board a phone capture stands the object on: a ChArUco board on A4, its frame the world frame.

A phone has no LiDAR and its video no scale. The board gives both: OpenCV finds its corners in every frame, so each
frame's camera pose comes out in metres in the board's frame (z up out of the paper, origin at the board's first
corner), the camera's intrinsics are calibrated from the same frames, and the paper is the surface the object rests on
(z = 0).

    uv run --no-project --python 3.12 --with opencv-python-headless --with pillow python real2sim/board.py board.pdf

Print the PDF at 100 % ("actual size", not "fit to page") and measure one square with a ruler: ``phone_ingest.py
--square-mm`` takes the measured size when the printer scaled it. Shown on a flat screen instead of printed, measure a
square on the screen the same way.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SQUARES = (5, 7)  # squares across, down
SQUARE_MM = 38.0  # printed size of one square
MARKER_MM = 28.0  # the ArUco marker inside a white square
DICTIONARY = "DICT_4X4_50"
A4_MM = (210.0, 297.0)


def board(square_m: float = SQUARE_MM / 1000.0):
    """The OpenCV ChArUco board, its squares ``square_m`` wide (the marker keeps its printed proportion)."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    return cv2.aruco.CharucoBoard(SQUARES, square_m, square_m * MARKER_MM / SQUARE_MM, d)


def write_pdf(path: Path, dpi: int = 300) -> dict:
    """The board centred on an A4 page at ``dpi``, as a PDF that prints at true size."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    px = lambda mm: int(round(mm / 25.4 * dpi))  # noqa: E731
    w, h = px(SQUARES[0] * SQUARE_MM), px(SQUARES[1] * SQUARE_MM)
    img = board().generateImage((w, h), marginSize=0, borderBits=1)
    page = np.full((px(A4_MM[1]), px(A4_MM[0])), 255, np.uint8)
    y0, x0 = (page.shape[0] - h) // 2, (page.shape[1] - w) // 2
    page[y0:y0 + h, x0:x0 + w] = img
    pil = Image.fromarray(page)
    ImageDraw.Draw(pil).text((x0, y0 + h + px(4)), f"ChArUco {SQUARES[0]}x{SQUARES[1]} {DICTIONARY}, square "
                             f"{SQUARE_MM:g} mm, marker {MARKER_MM:g} mm: print at 100 %", fill=0)
    pil.save(path, "PDF", resolution=dpi)
    return {"pdf": str(path), "board_mm": [SQUARES[0] * SQUARE_MM, SQUARES[1] * SQUARE_MM], "square_mm": SQUARE_MM}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pdf", type=Path)
    print(write_pdf(ap.parse_args().pdf))


if __name__ == "__main__":
    main()
