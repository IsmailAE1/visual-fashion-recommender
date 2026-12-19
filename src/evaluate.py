import json
import time
import faiss
import numpy as np
import pandas as pd


def evaluate(
    index_path: str = "artifacts/fashion_clip.index",
    metadata_path: str = "artifacts/metadata.parquet",
    n_samples: int = 500,
    seed: int = 42,
):
    print("Chargement de l'index et des métadonnées...")
    index = faiss.read_index(index_path)
    df = pd.read_parquet(metadata_path).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(df), size=min(n_samples, len(df)), replace=False)

    # Reconstruit les vecteurs des échantillons directement depuis FAISS (rapide)
    query_vectors = np.vstack([index.reconstruct(int(i)) for i in sample_indices]).astype("float32")

    # k=11 pour exclure l'image requête elle-même (rang 0)
    t0 = time.perf_counter()
    _, neighbors = index.search(query_vectors, 11)
    total_time_ms = (time.perf_counter() - t0) * 1000.0
    avg_latency_ms = total_time_ms / len(sample_indices)

    metrics = {
        "articleType": {5: [], 10: []},
        "subCategory": {5: [], 10: []},
    }

    for idx_pos, query_idx in enumerate(sample_indices):
        retrieved = [n for n in neighbors[idx_pos] if n != query_idx][:10]

        for col in ["articleType", "subCategory"]:
            true_label = df.loc[query_idx, col]
            if pd.isna(true_label):
                continue
            retrieved_labels = df.loc[retrieved, col].values
            for k in [5, 10]:
                precision_k = float(np.mean(retrieved_labels[:k] == true_label))
                metrics[col][k].append(precision_k)

    results = {
        "n_samples": int(len(sample_indices)),
        "index_size": int(index.ntotal),
        "avg_search_latency_ms": round(avg_latency_ms, 3),
        "precision_at_5_articleType": round(float(np.mean(metrics["articleType"][5])), 4),
        "precision_at_10_articleType": round(float(np.mean(metrics["articleType"][10])), 4),
        "precision_at_5_subCategory": round(float(np.mean(metrics["subCategory"][5])), 4),
        "precision_at_10_subCategory": round(float(np.mean(metrics["subCategory"][10])), 4),
    }

    print("\n=== Résultats d'évaluation ===")
    for k, v in results.items():
        print(f"  {k}: {v}")

    with open("artifacts/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSauvegardé dans artifacts/eval_results.json")


if __name__ == "__main__":
    evaluate()
