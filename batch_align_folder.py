#!/usr/bin/env python3
import argparse
import csv
import mimetypes
import os
import sys
import time
from typing import Iterable, Tuple

import requests

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(input_dir: str) -> Iterable[str]:
    for root, _, files in os.walk(input_dir):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in SUPPORTED_EXTS:
                yield os.path.join(root, f)


def open_image_as_file(image_path: str) -> Tuple[str, Tuple[str, any, str]]:
    mime, _ = mimetypes.guess_type(image_path)
    if mime is None:
        # default to jpeg if unknown
        mime = "image/jpeg"
    return ("file", (os.path.basename(image_path), open(image_path, "rb"), mime))


def call_align(base_url: str, image_path: str, target_size: int, timeout: int = 60) -> Tuple[int, bytes, str]:
    """Returns (status_code, content_bytes, content_type)."""
    url = f"{base_url.rstrip('/')}/align"
    params = {"target_size": target_size}
    files = {"file": open_image_as_file(image_path)}
    try:
        resp = requests.post(url, params=params, files=files, timeout=timeout)
        return resp.status_code, resp.content, resp.headers.get("Content-Type", "")
    finally:
        # close file handle
        fobj = files["file"][1][1] if isinstance(files["file"], tuple) else None
        try:
            if fobj and not fobj.closed:
                fobj.close()
        except Exception:
            pass


def save_bytes_jpeg(content: bytes, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(content)


def main():
    ap = argparse.ArgumentParser(description="Batch test /align endpoint over all images in a folder.")
    ap.add_argument("--base-url", default="https://demo-ooru.psnb.de", help="Base URL for the API")
    ap.add_argument("--input-dir", required=True, help="Folder containing input images")
    ap.add_argument("--output-dir", default="aligned_outputs", help="Folder to save aligned JPEGs")
    ap.add_argument("--target-size", type=int, default=224, help="Alignment target size")
    ap.add_argument("--csv-path", default=None, help="CSV output path (default: <output-dir>/align_timings.csv)")
    ap.add_argument("--timeout", type=int, default=60, help="Request timeout (seconds)")
    args = ap.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"[ERROR] Input directory not found: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = args.csv_path or os.path.join(args.output_dir, "align_timings.csv")

    images = list(iter_images(args.input_dir))
    if not images:
        print(f"[WARN] No supported images found in: {args.input_dir}")
        # Still write an empty CSV header for consistency
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_name", "elapsed_seconds", "status_code", "output_path", "error"])
        print(f"[INFO] Wrote empty CSV header to: {csv_path}")
        sys.exit(0)

    print(f"[INFO] Found {len(images)} images. Starting...")
    rows = []
    ok_count = 0

    for idx, img_path in enumerate(images, 1):
        rel_name = os.path.relpath(img_path, args.input_dir)
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        out_file = os.path.join(args.output_dir, f"{base_name}_aligned_{args.target_size}.jpg")

        print(f"[{idx}/{len(images)}] Aligning: {rel_name} -> {out_file}")
        t0 = time.perf_counter()
        status_code, content, ctype = call_align(args.base_url, img_path, args.target_size, timeout=args.timeout)
        elapsed = time.perf_counter() - t0

        error_msg = ""
        if status_code == 200 and "image/jpeg" in ctype:
            # Basic JPEG SOI check
            if len(content) >= 2 and content[0] == 0xFF and content[1] == 0xD8:
                save_bytes_jpeg(content, out_file)
                ok_count += 1
            else:
                error_msg = "Invalid JPEG header"
                out_file = ""
        else:
            # likely JSON error; keep some of it
            try:
                error_msg = content.decode("utf-8")[:300]
            except Exception:
                error_msg = f"Unexpected content-type: {ctype}"
            out_file = ""

        rows.append([rel_name, f"{elapsed:.6f}", status_code, out_file, error_msg])

    # Write CSV: image_name + elapsed_seconds (as you asked), plus status, output path, error
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "elapsed_seconds", "status_code", "output_path", "error"])
        writer.writerows(rows)

    print(f"\n[SUMMARY] Success: {ok_count}/{len(images)}")
    print(f"[SUMMARY] CSV saved to: {csv_path}")
    print(f"[SUMMARY] Outputs in: {args.output_dir}")


if __name__ == "__main__":
    main()
