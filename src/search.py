import os
import faiss
import torch
import numpy as np
import pandas as pd
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


class FashionSearchEngine:
    def __init__(
        self,
        index_path: str = "artifacts/fashion_clip.index",
        metadata_path: str = "artifacts/metadata.parquet",
        model_name: str = "openai/clip-vit-base-patch32",
        images_dir: str = "data/images",
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.images_dir = images_dir

        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

        self.index = faiss.read_index(index_path)
        self.metadata = pd.read_parquet(metadata_path).reset_index(drop=True)

    def _to_tensor(self, features):
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return features

    def encode_image(self, pil_image: Image.Image) -> np.ndarray:
        image = pil_image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            features = self._to_tensor(self.model.get_image_features(**inputs))
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype("float32")

    def encode_text(self, text: str) -> np.ndarray:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            features = self._to_tensor(self.model.get_text_features(**inputs))
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype("float32")

    def get_image_path(self, row) -> str:
        if "image_path" in row and pd.notna(row["image_path"]) and os.path.exists(str(row["image_path"])):
            return str(row["image_path"])
        return os.path.join(self.images_dir, f"{int(row['id'])}.jpg")

    def search(
        self,
        image: Image.Image = None,
        text: str = None,
        alpha: float = 0.6,
        top_k: int = 10,
        filters: dict = None,
    ) -> pd.DataFrame:
        has_img = image is not None
        has_txt = text is not None and text.strip() != ""

        if not has_img and not has_txt:
            raise ValueError("Fournis au moins une image ou un texte.")

        if has_img and has_txt:
            img_emb = self.encode_image(image)
            txt_emb = self.encode_text(text.strip())
            query_vec = alpha * img_emb + (1.0 - alpha) * txt_emb
            query_vec = query_vec / np.linalg.norm(query_vec, axis=-1, keepdims=True)
        elif has_img:
            query_vec = self.encode_image(image)
        else:
            query_vec = self.encode_text(text.strip())

        query_vec = query_vec.astype("float32")

        # Récupère plus de candidats si des filtres sont actifs
        fetch_k = 300 if filters else top_k
        fetch_k = min(fetch_k, self.index.ntotal)

        scores, indices = self.index.search(query_vec, fetch_k)
        results = self.metadata.iloc[indices[0]].copy()
        results["score"] = scores[0]

        if filters:
            for col, val in filters.items():
                if val and val != "Tous" and col in results.columns:
                    results = results[results[col] == val]

        return results.head(top_k).reset_index(drop=True)
