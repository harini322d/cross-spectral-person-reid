import streamlit as st
import numpy as np
from PIL import Image
import os
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG ----------------
TOP_K = 5
MATCH_THRESHOLD = 0.7  # similarity threshold to show green match badge
GALLERY_PATH = r"C:\Users\harini\OneDrive\Desktop\organized_sysu_manual\saved_models\extracted_embeddings\gallery_embeddings.npz"
QUERY_PATH = r"C:\Users\harini\OneDrive\Desktop\organized_sysu_manual\saved_models\extracted_embeddings\query_embeddings.npz"

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Person Re-ID Viewer", layout="wide")

# --- FANCY CSS ---
st.markdown(
    """
    <style>
    /* Page background and font */
    .main {
        background: linear-gradient(135deg, #ece9e6, #ffffff);
        padding: 25px 30px;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #333333;
    }

    /* Header styling */
    header.css-18e3th9 {
        background-color: #4CAF50 !important;
        color: white !important;
        font-weight: 700 !important;
        font-size: 28px !important;
        padding: 18px 25px !important;
        border-radius: 0 0 20px 20px !important;
        box-shadow: 0 4px 25px rgba(0, 128, 0, 0.45);
        letter-spacing: 1px;
    }

    /* Rounded and shadowed images with fade-in animation */
    .stImage img {
        border-radius: 18px !important;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.18) !important;
        transition: transform 0.35s ease-in-out, box-shadow 0.35s ease-in-out !important;
        opacity: 0;
        animation: fadeInUp 0.7s forwards;
    }
    .stImage img:hover {
        transform: scale(1.08) !important;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.30) !important;
    }

    @keyframes fadeInUp {
        0% {
            opacity: 0;
            transform: translateY(10px);
        }
        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Match badge with glow */
    .match-badge {
        display: inline-block;
        padding: 6px 14px;
        background-color: #28a745;
        color: white;
        font-weight: 700;
        border-radius: 20px;
        font-size: 15px;
        margin-top: 8px;
        user-select: none;
        box-shadow: 0 0 12px #28a745cc;
        text-align: center;
    }

    /* Stylish green gradient similarity bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #3cd36d 0%, #2a9d43 50%, #1b6b29 100%) !important;
        border-radius: 12px !important;
        height: 20px !important;
    }

    /* Responsive columns container with gap */
    .css-1d391kg {  /* Streamlit columns wrapper */
        display: flex !important;
        gap: 22px !important;
        flex-wrap: wrap !important;
        justify-content: center !important;
    }

    /* Each column style */
    .css-1offfwp > div { /* individual column wrapper */
        flex: 1 1 140px !important;
        max-width: 160px !important;
        min-width: 140px !important;
        text-align: center;
    }

    /* Subheader and headings */
    h2, h3, h4 {
        font-weight: 700;
        color: #2a7a2a;
        margin-bottom: 15px;
        letter-spacing: 0.8px;
    }

    /* Selectbox styling */
    div[role="combobox"] > div {
        border-radius: 12px !important;
        border: 1.8px solid #4CAF50 !important;
        padding: 6px 12px !important;
        font-size: 16px !important;
        font-weight: 600 !important;
        color: #2f662f !important;
        background-color: #e6f2e6 !important;
        transition: border-color 0.3s ease;
    }
    div[role="combobox"]:hover > div {
        border-color: #248424 !important;
    }

    /* Scrollbar styling for long galleries */
    div[data-testid="stVerticalBlock"] > div {
        max-height: 520px;
        overflow-y: auto;
        padding-right: 10px;
    }
    div[data-testid="stVerticalBlock"] > div::-webkit-scrollbar {
        width: 9px;
    }
    div[data-testid="stVerticalBlock"] > div::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    div[data-testid="stVerticalBlock"] > div::-webkit-scrollbar-thumb {
        background: #4CAF50;
        border-radius: 10px;
    }
    div[data-testid="stVerticalBlock"] > div::-webkit-scrollbar-thumb:hover {
        background: #397d39;
    }

    /* Button hover effect */
    button[kind="primary"]:hover {
        background-color: #3ca63c !important;
        box-shadow: 0 0 12px #3ca63caa !important;
        transition: all 0.3s ease;
    }

    /* Hide footer */
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- LOAD DATA ----------------
st.title("🚶‍♂️ Person Re-Identification Viewer (SYSU-MM01)")

if not (os.path.exists(GALLERY_PATH) and os.path.exists(QUERY_PATH)):
    st.error("Embedding files not found. Please check the paths.")
    st.stop()

gallery_data = np.load(GALLERY_PATH, allow_pickle=True)
query_data = np.load(QUERY_PATH, allow_pickle=True)

gallery_embeddings = gallery_data["embeddings"]
gallery_labels = gallery_data["labels"]
gallery_paths = gallery_data["paths"]

query_embeddings = query_data["embeddings"]
query_labels = query_data["labels"]
query_paths = query_data["paths"]

# ---------------- UI: Select Query ----------------
st.subheader("📌 Select a Query Image")

query_options = ["-- Select Query Image --"] + [os.path.basename(p) for p in query_paths]
selected_option = st.selectbox("Choose a query image:", query_options)

if selected_option != "-- Select Query Image --":
    query_idx = query_options.index(selected_option) - 1
    query_img_path = query_paths[query_idx]
    query_label = query_labels[query_idx]

    if os.path.exists(query_img_path):
        st.image(Image.open(query_img_path), caption="🕵️ Query Image", width=250)

        # Compute cosine similarity
        query_vector = query_embeddings[query_idx].reshape(1, -1)
        similarities = cosine_similarity(query_vector, gallery_embeddings)[0]

        # Get top-K results
        top_k_idx = similarities.argsort()[::-1][:TOP_K]

        # Show results
        st.subheader(f"🏆 Top {TOP_K} Matches from Gallery")
        cols = st.columns(TOP_K)

        for rank, idx in enumerate(top_k_idx):
            img_path = gallery_paths[idx]
            score = similarities[idx]
            is_match = (gallery_labels[idx] == query_label)

            if os.path.exists(img_path):
                with cols[rank]:
                    st.image(Image.open(img_path), caption=f"Rank {rank+1}", width=150)
                    st.progress(float(score))  # similarity bar
                    if is_match and score >= MATCH_THRESHOLD:
                        st.markdown('<div class="match-badge">MATCH ✔</div>', unsafe_allow_html=True)
                    else:
                        st.caption(f"Similarity: {score:.2f}")
            else:
                st.write(f"Missing: {img_path}")

    else:
        st.error(f"Query image not found: {query_img_path}")
else:
    st.info("Please select a query image to begin.")
