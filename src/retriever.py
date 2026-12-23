import faiss
from pathlib import Path
import json
import re
import numpy as np
from rank_bm25 import BM25Okapi

from sentence_transformers import SentenceTransformer


CHEMIN_INDEX = Path("/home/bang/mon-rag-obsidian/data/index")

# Lecture du fichier qui contient l'index des chunks
index = faiss.read_index(str(CHEMIN_INDEX / "index.faiss"))

# Ouverture du fichier json qui contient la liste de chunk
with open(CHEMIN_INDEX / "chunks.json", "r", encoding='utf-8') as f:
    chunks = json.load(f)

# Création du model embedding
embedding_model = SentenceTransformer(
        "intfloat/multilingual-e5-base"
    )

STOPWORDS_FR = {
    "le", "la", "les", "un", "une", "des", "du", "de",
    "et", "ou", "est", "sont", "ce", "cet", "cette", "ces",
    "qui", "que", "quoi", "quel", "quelle", "quels", "quelles",
    "dans", "sur", "pour", "par", "avec", "sans", "en", "au", "aux",
    "ne", "pas", "plus", "comment", "pourquoi", "quand", "où", "il", "elle",
}

def tokeniser(texte: str) -> list[str]:
    mots = re.findall(r"[a-zA-ZÀ-ÿ0-9_-]+", texte.lower())
    return [m for m in mots if m not in STOPWORDS_FR and len(m) > 1]


# Construction de l'index BM25 en mémoire (quasi instantané sur quelques milliers de chunks)
corpus_tokens = [
    tokeniser(f"{c['fichier']} {c['titre']} {c['texte']}")
    for c in chunks
]
bm25 = BM25Okapi(corpus_tokens)

def rechercher(question: str, 
               k: int = 5, 
               k_candidats: int = 20,
               k_rrf: int = 60) -> list[dict]:
    

    # --- A. Recherche sémantique (FAISS) ---
    # Encodage de la question avec le même model que l'index
    query_embedding = embedding_model.encode(
        [f"query: {question}"],
        convert_to_numpy=True,
        normalize_embeddings=True
    )


    scores_faiss, indices_faiss = index.search(
        query_embedding.astype("float32"),
        min(k_candidats, len(chunks))
    )
    map_score_faiss = {}
    rang_faiss = []
    for score, idx in zip(scores_faiss[0], indices_faiss[0]):
        if idx == -1:
            continue
        
        idx = int(idx)
        map_score_faiss[idx] = float(score)
        rang_faiss.append(idx)
        
        # --- B. Recherche lexicale (BM25) ---
    tokens_question = tokeniser(question)
    scores_bm25 = bm25.get_scores(tokens_question)

    # Top k_candidats uniquement si le score BM25 est > 0 (évite le bruit quand aucun mot ne matche)
    indices_bm25_tries = np.argsort(scores_bm25)[::-1]
    rang_bm25 = [
        int(idx)
        for idx in indices_bm25_tries[:k_candidats]
        if scores_bm25[idx] > 0
    ]

    # --- C. Fusion RRF ---
    scores_rrf = {}
    for rang, idx in enumerate(rang_faiss):
        scores_rrf[idx] = scores_rrf.get(idx, 0.0) + 1.0 / (k_rrf + rang + 1)

    for rang, idx in enumerate(rang_bm25):
        scores_rrf[idx] = scores_rrf.get(idx, 0.0) + 1.0 / (k_rrf + rang + 1)

    # Tri final par score RRF décroissant
    indices_finaux = sorted(
        scores_rrf.keys(),
        key=lambda idx: scores_rrf[idx],
        reverse=True,
    )[:k]

    resultats = []
    for idx in indices_finaux:
        resultats.append({
            "score": map_score_faiss.get(idx, 0.0),   # Score cosinus FAISS (pour compatibilité)
            "score_rrf": float(scores_rrf[idx]),      # Score combiné RRF
            "score_bm25": float(scores_bm25[idx]),    # Score lexical BM25
            "fichier": chunks[idx]["fichier"],
            "titre": chunks[idx]["titre"],
            "texte": chunks[idx]["texte"],
        }
                         )

    return resultats

if __name__ == "__main__":
    for q in ["C'est quoi CODAC-GQ ?", "C'est quoi RDES ?", "Quelle est la recette des crêpes ?"]:
        print(f"=== {q} ===")
        for r in rechercher(q, k=5):
            print(
                f"  RRF={r['score_rrf']:.4f} | FAISS={r['score']:.3f} | BM25={r['score_bm25']:.2f} "
                f"-> {r['fichier']} - {r['titre']}"
            )
        print()