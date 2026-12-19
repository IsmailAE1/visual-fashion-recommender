#!/usr/bin/env python3
"""
Clean fashion dataset: verify images exist and are valid, save clean metadata.
"""
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Clean fashion dataset metadata")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/styles.csv"),
        help="Path to styles.csv",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/images"),
        help="Directory containing images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/metadata_clean.parquet"),
        help="Output parquet file",
    )
    return parser.parse_args()


def is_valid_image(image_path: Path) -> bool:
    """Check if image exists and can be opened by Pillow."""
    if not image_path.exists():
        return False
    try:
        with Image.open(image_path) as img:
            img.verify()  # Verify integrity
        return True
    except Exception:
        return False


def main():
    args = parse_args()

    # Create output directory
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.input_csv}...")
    df = pd.read_csv(args.input_csv, on_bad_lines="skip")
    print(f"Loaded {len(df)} rows")

    # Verify images
    print("Verifying images...")
    valid_mask = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Checking images"):
        img_path = args.images_dir / f"{row['id']}.jpg"
        valid_mask.append(is_valid_image(img_path))

    df["image_valid"] = valid_mask
    df_clean = df[df["image_valid"]].copy().reset_index(drop=True)

    print(f"Valid images: {len(df_clean)} / {len(df)}")
    print(f"Saving to {args.output}...")
    df_clean.to_parquet(args.output, index=False)
    print("Done!")


if __name__ == "__main__":
    main()