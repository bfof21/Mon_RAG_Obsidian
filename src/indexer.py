from pathlib import Path
from ingest import charger_coffre

import faiss
import json
from sentence_transformers import SentenceTransformer

def construire_index(chemin_coffre: str, chemin_sortie: str):
    
    # Chargement de la liste de chunks des notes Obsidian
    chunks = charger_coffre(chemin_coffre)

    # Préparation du chemin de dossier de sortie
    dossier_sortie = Path(chemin_sortie)

    # Création du dossier de sortie, des dossiers parents également si ils n'existent pas déja
    dossier_sortie.mkdir(parents=True, exist_ok=True)

    # Liste des chunks avec simplement le texte sans les métadonnées
    liste_chunk = [chunk['texte'] for chunk in chunks]

    # Initialisation du model d'embedding
    embedding_model = SentenceTransformer(
        "intfloat/multilingual-e5-base"
    )

    # Préparation des chunks pour le modèle d'embedding
    textes = ['passage: ' + chunk for chunk in liste_chunk]

    # Encodage des chunks en embeddings. Converti le tenseur en numpy et on normalise pour FAISS
    embeddings = embedding_model.encode(textes,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # On prend les dimensions colonne de l'embedding (ici 768)
    dimension = embeddings.shape[1]

    # On crée une boite vide qui va acceuillir les index
    index = faiss.IndexFlatIP(dimension)

    # On ajoute les embeddings en index, on converti d'abord en float32
    index.add(
        embeddings.astype("float32")
    )

    # Sauvegarder l'index FAISS
    faiss.write_index(index, str(dossier_sortie / "index.faiss"))
    
    # Sauvegarder la liste de chunks
    with open(dossier_sortie / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        
if __name__ == "__main__":
    construire_index(
        "/mnt/c/Users/Bang/Documents/Notes_Projets",
        "/home/bang/mon-rag-obsidian/data/index"
    )