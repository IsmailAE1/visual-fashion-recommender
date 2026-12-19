import json
import os
import time
import streamlit as st
from PIL import Image
from src.search import FashionSearchEngine

st.set_page_config(
    page_title="Catalogue — Recherche Visuelle",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Masquer les éléments Streamlit superflus */
    #MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden; height: 0;}
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1360px;}

    /* Typographie éditoriale */
    h1, h2, h3 {
        letter-spacing: -0.02em;
        font-weight: 600;
        color: #111111;
    }

    /* En-tête minimaliste */
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        border-bottom: 1px solid #e5e5e5;
        padding-bottom: 14px;
        margin-bottom: 24px;
    }
    .brand {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #111111;
    }
    .catalog-meta {
        font-size: 0.82rem;
        color: #666666;
    }

    /* Boutons sobres */
    .stButton > button[kind="primary"] {
        background-color: #111111;
        color: #ffffff;
        border: 1px solid #111111;
        border-radius: 4px;
        font-weight: 500;
        padding: 0.5rem 1.2rem;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #333333;
        border-color: #333333;
    }
    .stButton > button[kind="secondary"] {
        background-color: #ffffff;
        color: #111111;
        border: 1px solid #d4d4d4;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #111111;
        background-color: #fafafa;
    }

    /* Fiche produit épurée */
    .item-name {
        font-size: 0.85rem;
        font-weight: 500;
        color: #111111;
        margin-top: 10px;
        line-height: 1.35;
        height: 2.7em;
        overflow: hidden;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
    }
    .item-sub {
        font-size: 0.76rem;
        color: #737373;
        margin: 2px 0 8px 0;
        display: flex;
        justify-content: space-between;
    }
    .item-score {
        color: #111111;
        font-weight: 600;
    }

    /* Tableau KPI sobre */
    .stat-box {
        border: 1px solid #e5e5e5;
        padding: 16px 18px;
        border-radius: 4px;
        background: #ffffff;
    }
    .stat-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #737373;
    }
    .stat-val {
        font-size: 1.5rem;
        font-weight: 600;
        color: #111111;
        margin-top: 4px;
    }
    .stat-note {
        font-size: 0.78rem;
        color: #737373;
        margin-top: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine():
    return FashionSearchEngine()


engine = load_engine()
df = engine.metadata

if "query_text" not in st.session_state:
    st.session_state.query_text = ""
if "selected_item_path" not in st.session_state:
    st.session_state.selected_item_path = None
if "selected_item_name" not in st.session_state:
    st.session_state.selected_item_name = None

# --- Barre latérale : Filtres ---
with st.sidebar:
    st.markdown("**FILTRES**")
    genders = ["Tous"] + sorted(df["gender"].dropna().unique().tolist())
    categories = ["Tous"] + sorted(df["masterCategory"].dropna().unique().tolist())
    colours = ["Tous"] + sorted(df["baseColour"].dropna().unique().tolist())

    selected_gender = st.selectbox("Genre", genders)
    selected_category = st.selectbox("Catégorie", categories)
    selected_colour = st.selectbox("Couleur", colours)

    st.divider()
    st.markdown("**PARAMÈTRES**")
    top_k = st.slider("Résultats affichés", min_value=5, max_value=20, value=10, step=5)
    alpha = st.slider(
        "Pondération Image / Texte (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        help="Actif uniquement si une image et un texte sont fournis ensemble.",
    )

    st.write("")
    if st.button("Réinitialiser", use_container_width=True):
        st.session_state.query_text = ""
        st.session_state.selected_item_path = None
        st.session_state.selected_item_name = None
        st.rerun()

# --- En-tête sobre ---
st.markdown(
    f"""
    <div class="topbar">
        <div class="brand">Fashion Index</div>
        <div class="catalog-meta">{len(df):,} articles · CLIP ViT-B/32 · FAISS</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_search, tab_eval = st.tabs(["Recherche", "Évaluation & Données"])

with tab_search:
    col_img, col_txt = st.columns([1, 2.2], gap="large")

    with col_img:
        uploaded_file = st.file_uploader(
            "Image de référence",
            type=["jpg", "jpeg", "png", "webp"],
        )
        query_image = None
        if uploaded_file is not None:
            query_image = Image.open(uploaded_file)
            st.session_state.selected_item_path = None
            st.image(query_image, width=180)
        elif st.session_state.selected_item_path:
            query_image = Image.open(st.session_state.selected_item_path)
            st.image(query_image, caption=st.session_state.selected_item_name, width=180)

    with col_txt:
        query_text = st.text_input(
            "Recherche par description (anglais)",
            value=st.session_state.query_text,
            placeholder="Ex: red running shoes, black leather jacket, white formal shirt...",
        )
        st.session_state.query_text = query_text

        # Suggestions discrètes
        sug_cols = st.columns(4)
        suggestions = ["red running shoes", "black leather jacket", "silver watch", "blue denim jeans"]
        for i, sug in enumerate(suggestions):
            if sug_cols[i].button(sug, key=f"sug_{i}", use_container_width=True):
                st.session_state.query_text = sug
                st.session_state.selected_item_path = None
                st.session_state.selected_item_name = None
                st.rerun()

        st.write("")
        search_clicked = st.button("Rechercher", type="primary")

    has_query = query_image is not None or bool(query_text.strip())
    if search_clicked or has_query:
        if not has_query:
            st.info("Importez une image ou saisissez une description pour lancer la recherche.")
        else:
            filters = {
                "gender": selected_gender,
                "masterCategory": selected_category,
                "baseColour": selected_colour,
            }

            t0 = time.perf_counter()
            results = engine.search(
                image=query_image,
                text=query_text,
                alpha=alpha,
                top_k=top_k,
                filters=filters,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            st.divider()
            mode = (
                f"Hybride (α={alpha:.2f})" if (query_image is not None and query_text.strip())
                else "Visuel" if query_image is not None
                else "Texte"
            )
            st.caption(f"{len(results)} résultats · Mode : {mode} · {elapsed_ms:.1f} ms")

            if results.empty:
                st.warning("Aucun article ne correspond aux filtres sélectionnés.")
            else:
                cols = st.columns(5, gap="medium")
                for idx, row in results.iterrows():
                    with cols[idx % 5]:
                        img_path = engine.get_image_path(row)
                        st.image(img_path, use_container_width=True)

                        name = str(row.get("productDisplayName", "Article"))
                        art_type = str(row.get("articleType", ""))
                        score_pct = float(row["score"]) * 100.0

                        st.markdown(
                            f"""
                            <div class="item-name" title="{name}">{name}</div>
                            <div class="item-sub">
                                <span>{art_type}</span>
                                <span class="item-score">{score_pct:.1f}%</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        if st.button("Similaires", key=f"sim_{idx}_{row['id']}", use_container_width=True):
                            st.session_state.selected_item_path = img_path
                            st.session_state.selected_item_name = name
                            st.session_state.query_text = ""
                            st.rerun()

with tab_eval:
    eval_path = "artifacts/eval_results.json"
    if os.path.exists(eval_path):
        with open(eval_path, "r") as f:
            m = json.load(f)

        k1, k2, k3, k4 = st.columns(4)
        stats = [
            ("Precision@5 (subCategory)", f"{m['precision_at_5_subCategory']*100:.2f}%", f"P@10 : {m['precision_at_10_subCategory']*100:.2f}%"),
            ("Precision@5 (articleType)", f"{m['precision_at_5_articleType']*100:.2f}%", f"P@10 : {m['precision_at_10_articleType']*100:.2f}%"),
            ("Latence FAISS", f"{m['avg_search_latency_ms']:.3f} ms", f"{m['index_size']:,} vecteurs (512-d)"),
            ("Échantillon", f"{m['n_samples']}", "Requêtes aléatoires"),
        ]
        for col, (label, val, note) in zip([k1, k2, k3, k4], stats):
            with col:
                st.markdown(
                    f"""
                    <div class="stat-box">
                        <div class="stat-label">{label}</div>
                        <div class="stat-val">{val}</div>
                        <div class="stat-note">{note}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.info("Exécutez `python src/evaluate.py` pour générer les métriques.")

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Top 10 types d'articles**")
        st.bar_chart(df["articleType"].value_counts().head(10), color="#111111")
    with c2:
        st.markdown("**Répartition par genre**")
        st.bar_chart(df["gender"].value_counts(), color="#525252")
