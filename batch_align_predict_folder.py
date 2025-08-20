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
        mime = "image/jpeg"
    return ("file", (os.path.basename(image_path), open(image_path, "rb"), mime))


def call_predict_debug(
    base_url: str,
    image_path: str,
    raw_thr: float,
    norm_thr: float,
    temp: float,
    target_size: int,
    debug: bool,
    timeout: int = 60,
):
    url = f"{base_url.rstrip('/')}/align_predict"
    params = {
        "raw_thr": raw_thr,
        "norm_thr": norm_thr,
        "temp": temp,
        "target_size": target_size,
        "debug": str(debug).lower(),
    }
    files = {"file": open_image_as_file(image_path)}
    try:
        t0 = time.perf_counter()
        resp = requests.post(url, params=params, files=files, timeout=timeout)
        elapsed = time.perf_counter() - t0
        return resp, elapsed
    finally:
        # close file handle
        try:
            files["file"][1][1].close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Batch call /align_predict over images in a folder and save results to CSV.")
    ap.add_argument("--base-url", default="https://demo-ooru.psnb.de", help="Base URL of the running API")
    ap.add_argument("--input-dir", required=True, help="Folder containing input images")
    ap.add_argument("--csv-path", default="scores.csv", help="Path to output CSV file")
    ap.add_argument("--raw-thr", type=float, default=0.0, help="Raw threshold")
    ap.add_argument("--norm-thr", type=float, default=0.5, help="Normalized threshold")
    ap.add_argument("--temp", type=float, default=1.0, help="Sigmoid temperature")
    ap.add_argument("--target-size", type=int, default=224, help="Alignment target size used by endpoint")
    ap.add_argument("--debug", type=lambda s: s.lower() in ("1", "true", "yes"), default=True,
                    help="Request per-model details (endpoint param); not saved here")
    ap.add_argument("--timeout", type=int, default=60, help="Request timeout (seconds)")
    args = ap.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"[ERROR] Input directory not found: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    images = list(iter_images(args.input_dir))
    if not images:
        print(f"[WARN] No supported images found in: {args.input_dir}")
        # still create CSV header
        with open(args.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "image_name", "status_code", "label",
                "combined_normalized_score", "avg_raw_score", "avg_normalized_score",
                "models_used", "meets_raw_threshold", "meets_normalized_threshold",
                "elapsed_seconds", "error"
            ])
        print(f"[INFO] Wrote empty CSV header to: {args.csv_path}")
        sys.exit(0)

    print(f"[INFO] Found {len(images)} images. Writing CSV to: {args.csv_path}")

    with open(args.csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_name", "status_code", "label",
            "combined_normalized_score", "avg_raw_score", "avg_normalized_score",
            "models_used", "meets_raw_threshold", "meets_normalized_threshold",
            "elapsed_seconds", "error"
        ])

        ok = 0
        for i, img in enumerate(images, 1):
            rel = os.path.relpath(img, args.input_dir)
            print(f"[{i}/{len(images)}] {rel}")
            try:
                resp, elapsed = call_predict_debug(
                    base_url=args.base_url,
                    image_path=img,
                    raw_thr=args.raw_thr,
                    norm_thr=args.norm_thr,
                    temp=args.temp,
                    target_size=args.target_size,
                    debug=args.debug,
                    timeout=args.timeout,
                )
                status = resp.status_code
                error_text = ""

                if status == 200:
                    try:
                        data = resp.json()
                        raw = data.get("Raw", {})
                        label = raw.get("label", "")
                        cns = raw.get("combined_normalized_score", raw.get("normalized_score", ""))
                        avg_raw = raw.get("avg_raw_score", "")
                        avg_norm = raw.get("avg_normalized_score", "")
                        models_used = raw.get("models_used", "")
                        td = raw.get("threshold_decisions", {})
                        meets_raw = td.get("meets_raw_threshold", "")
                        meets_norm = td.get("meets_normalized_threshold", "")

                        writer.writerow([
                            rel, status, label,
                            cns, avg_raw, avg_norm,
                            models_used, meets_raw, meets_norm,
                            f"{elapsed:.6f}", error_text
                        ])
                        ok += 1
                    except Exception as e:
                        error_text = f"JSON parse error: {e}"
                        writer.writerow([rel, status, "", "", "", "", "", "", "", f"{elapsed:.6f}", error_text])
                else:
                    # Try to capture short error
                    try:
                        error_text = resp.text[:300]
                    except Exception:
                        error_text = "Non-200 response"
                    writer.writerow([rel, status, "", "", "", "", "", "", "", f"{elapsed:.6f}", error_text])

            except Exception as e:
                writer.writerow([rel, "", "", "", "", "", "", "", "", "", f"Request error: {e}"])

    print(f"[DONE] Completed. Successful: {ok}/{len(images)}")
    print(f"[CSV] Results saved to: {args.csv_path}")


if __name__ == "__main__":
    main()
