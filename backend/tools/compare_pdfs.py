"""Render-and-compare two PDFs for visual preservation evidence.

This is a review tool, not part of automatic conversion.  Translated text
necessarily changes pixels, so the useful signal is the change measured
*outside* translated text regions when a layout JSON is supplied.  Images,
stamps, logos, rules, and page geometry in those masked areas should stay
close to the original.

Usage::

    python -m tools.compare_pdfs original.pdf translated.pdf \
        --layout layout.json --diff-dir diffs --report report.json

The report never claims exact visual preservation.  It records measured
geometry and pixel differences so a human can inspect the diff images.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops, ImageDraw, ImageStat


def _render(page: pymupdf.Page, dpi: int) -> Image.Image:
    zoom = max(0.2, dpi / 72.0)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    image = Image.frombytes(
        "RGB", (pixmap.width, pixmap.height), pixmap.samples
    )
    return image


def _mask_text_regions(
    image: Image.Image, page: pymupdf.Page, elements: list[dict]
) -> int:
    """Paint translated text boxes black; return how many boxes were masked."""
    if not elements:
        return 0
    page_width = float(page.rect.width) or 1.0
    page_height = float(page.rect.height) or 1.0
    scale_x = image.width / page_width
    scale_y = image.height / page_height
    draw = ImageDraw.Draw(image)
    masked = 0
    for element in elements:
        if element.get("translation_status") not in {"success", "skipped"}:
            continue
        bbox = element.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = (
            float(bbox[0]) * scale_x,
            float(bbox[1]) * scale_y,
            float(bbox[2]) * scale_x,
            float(bbox[3]) * scale_y,
        )
        draw.rectangle(
            (x0, y0, x1, y1),
            fill=(255, 255, 255),
        )
        masked += 1
    return masked


def _mean_absolute_difference(first: Image.Image, second: Image.Image) -> float:
    diff = ImageChops.difference(first, second).convert("L")
    return round(ImageStat.Stat(diff).mean[0] / 255.0, 6)


def compare_pdfs(
    original_path: Path,
    translated_path: Path,
    *,
    layout_path: Path | None = None,
    diff_dir: Path | None = None,
    dpi: int = 72,
) -> dict:
    original = pymupdf.open(original_path)
    translated = pymupdf.open(translated_path)
    try:
        layout_pages: list[dict] = []
        if layout_path:
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            layout_pages = layout.get("pages", [])
        if diff_dir:
            diff_dir.mkdir(parents=True, exist_ok=True)

        page_reports = []
        for index in range(min(original.page_count, translated.page_count)):
            before = original.load_page(index)
            after = translated.load_page(index)
            before_image = _render(before, dpi)
            after_image = _render(after, dpi)
            geometry_match = (
                abs(before.rect.width - after.rect.width) < 1.0
                and abs(before.rect.height - after.rect.height) < 1.0
                and before.rotation == after.rotation
            )
            if before_image.size != after_image.size:
                page_reports.append(
                    {
                        "page_number": index + 1,
                        "geometry_match": geometry_match,
                        "compared": False,
                        "reason": "Rendered page sizes differ.",
                    }
                )
                continue

            overall = _mean_absolute_difference(before_image, after_image)
            masked_boxes = 0
            non_text = None
            elements = []
            if index < len(layout_pages):
                elements = layout_pages[index].get("elements", [])
            if elements and before.rotation == 0:
                before_masked = before_image.copy()
                after_masked = after_image.copy()
                masked_boxes = _mask_text_regions(
                    before_masked, before, elements
                )
                _mask_text_regions(after_masked, after, elements)
                if masked_boxes:
                    non_text = _mean_absolute_difference(
                        before_masked, after_masked
                    )

            if diff_dir:
                diff = ImageChops.difference(before_image, after_image)
                diff.save(diff_dir / f"page-{index + 1:03d}-diff.png")
                before_image.save(
                    diff_dir / f"page-{index + 1:03d}-original.png"
                )
                after_image.save(
                    diff_dir / f"page-{index + 1:03d}-translated.png"
                )

            page_reports.append(
                {
                    "page_number": index + 1,
                    "geometry_match": geometry_match,
                    "compared": True,
                    "overall_mean_absolute_difference": overall,
                    "non_text_boxes_masked": masked_boxes,
                    "non_text_mean_absolute_difference": non_text,
                }
            )

        return {
            "original_page_count": original.page_count,
            "translated_page_count": translated.page_count,
            "page_count_match": original.page_count == translated.page_count,
            "dpi": dpi,
            "page_reports": page_reports,
            "note": (
                "Translated text changes pixels. Use the non-text difference "
                "and the saved diff images as review evidence; do not read this "
                "report as a claim of exact visual preservation."
            ),
        }
    finally:
        original.close()
        translated.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("translated", type=Path)
    parser.add_argument("--layout", type=Path, default=None)
    parser.add_argument("--diff-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=72)
    args = parser.parse_args(argv)

    report = compare_pdfs(
        args.original,
        args.translated,
        layout_path=args.layout,
        diff_dir=args.diff_dir,
        dpi=args.dpi,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
        print(f"Wrote {args.report}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
