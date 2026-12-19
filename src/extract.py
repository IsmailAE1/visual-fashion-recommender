#!/usr/bin/env python3
"""
Extract CLIP embeddings for fashion images, build FAISS index.
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import faiss
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Extract CLIP embeddings and build FAISS index")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("artifacts/metadata_clean.parquet"),
        help="Path to clean metadata parquet",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/images"),
        help="Directory containing images",
    )
    parser.add_argument(
        "--index-output",
        type=Path,
        default=Path("artifacts/fashion_clip.index"),
        help="Output FAISS index file",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=Path("artifacts/metadata.parquet"),
        help="Output metadata parquet (aligned with index)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="CLIP model name",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for encoding",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of images to process (for testing)",
    )
    return parser.parse_args()


def load_image(image_path: Path) -> Image.Image:
    """Load and convert image to RGB."""
    with Image.open(image_path) as img:
        return img.convert("RGB")


def main():
    args = parse_args()

    # Create output directory
    args.index_output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading metadata from {args.metadata}...")
    df = pd.read_parquet(args.metadata)
    print(f"Loaded {len(df)} rows")

    if args.limit:
        df = df.head(args.limit).copy()
        print(f"Limited to {len(df)} rows")

    # Load CLIP model
    print(f"Loading CLIP model: {args.model_name}...")
    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.model_name).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_name)
    model.eval()

    # Process images in batches
    embeddings = []
    valid_indices = []

    print("Encoding images...")
    for i in tqdm(range(0, len(df), args.batch_size), desc="Batches"):
        batch_df = df.iloc[i : i + args.batch_size]
        images = []
        batch_valid_indices = []

        for idx, row in batch_df.iterrows():
            img_path = args.images_dir / f"{row['id']}.jpg"
            try:
                img = load_image(img_path)
                images.append(img)
                batch_valid_indices.append(idx)
            except Exception as e:
                print(f"Warning: Failed to load {img_path}: {e}")

        if not images:
            continue

        # Process batch
        inputs = processor(images=images, return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
            if not isinstance(image_features, torch.Tensor):
                image_features = image_features.pooler_output

        # L2 normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        embeddings.append(image_features.cpu().numpy())
        valid_indices.extend(batch_valid_indices)
    if not embeddings:
        print("No valid images found!")
        return

    embeddings = np.vstack(embeddings).astype(np.float32)
    print(f"Generated embeddings shape: {embeddings.shape}")

    # Build FAISS index (IndexFlatIP for cosine similarity with normalized vectors)
    print("Building FAISS index...")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    print(f"Index size: {index.ntotal}")

    # Save index
    print(f"Saving index to {args.index_output}...")
    faiss.write_index(index, str(args.index_output))

    # Save aligned metadata
    df_aligned = df.loc[valid_indices].reset_index(drop=True)
    print(f"Saving aligned metadata to {args.metadata_output}...")
    df_aligned.to_parquet(args.metadata_output, index=False)

    print("Done!")


if __name__ == "__main__":
    main()
