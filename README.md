# Visual Fashion Recommender (CLIP + FAISS)

Moteur de recommandation multimodal (Image, Texte et Hybride) basé sur **CLIP (`openai/clip-vit-base-patch32`)** et **FAISS (`IndexFlatIP`)**, indexant **44 419 articles** du dataset *Fashion Product Images (Small)*.

## Fonctionnalités
- **Recherche visuelle** : upload d'une photo produit ou clic sur *Similaires* depuis le catalogue.
- **Recherche textuelle zero-shot** : requêtes en langage naturel sans réentraînement.
- **Recherche hybride** : combinaison pondérée Image + Texte via un paramètre $\alpha \in [0, 1]$.
- **Filtrage dynamique** : genre, catégorie principale et couleur.

## Résultats d'évaluation (500 requêtes aléatoires)
| Métrique | Score |
| :--- | :---: |
| Precision@5 (`subCategory`) | **93.12 %** |
| Precision@10 (`subCategory`) | **92.22 %** |
| Precision@5 (`articleType`) | **79.92 %** |
| Precision@10 (`articleType`) | **77.98 %** |
| Latence moyenne FAISS | **0.271 ms** |

## Installation & Exécution
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Nettoyage et extraction des embeddings
python src/clean_data.py
python src/extract.py

# 2. Évaluation quantitative
python src/evaluate.py

# 3. Lancer l'interface Streamlit
streamlit run app.py
