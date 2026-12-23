import hashlib
import json
import re
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from ingest import chunker_texte, nettoyer_obsidian

CHEMIN_COFFRE = Path("/mnt/c/Users/Bang/Documents/Notes_Projets")
CHEMIN_INDEX = Path("/home/bang/mon-rag-obsidian/data/index")
FICHIER_FAISS = CHEMIN_INDEX / "index.faiss"
FICHIER_CHUNKS = CHEMIN_INDEX / "chunks.json"
FICHIER_MANIFEST = CHEMIN_INDEX / "manifest.json"

DOSSIERS_EXCLUS = {"Templates", "_templates"}
FICHIERS_EXCLUS = {
    "Index Projets & Tests.md",
    "RAG Obsidian Hybride (FAISS + BM25 + RRF) — Fiche de Synthèse.md",
}

MODELE = "intfloat/multilingual-e5-base"
TAILLE_CHUNK = 120
CHEVAUCHEMENT = 20


def calculer_hash(chemin: Path) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def retirer_dataview(texte: str) -> str:
    return re.sub(
        r"```(?:dataview|dataviewjs)[\s\S]*?```",
        "",
        texte,
        flags=re.IGNORECASE,
    )


def sync_index() -> None:
    CHEMIN_INDEX.mkdir(parents=True, exist_ok=True)

    # 1. Charger l'état précédent (si existant)
    manifest_ancien = {}
    if FICHIER_MANIFEST.exists():
        manifest_ancien = json.loads(FICHIER_MANIFEST.read_text(encoding="utf-8"))

    chunks_anciens = []
    if FICHIER_CHUNKS.exists():
        chunks_anciens = json.loads(FICHIER_CHUNKS.read_text(encoding="utf-8"))

    # 2. Scanner les fichiers .md actuels (en ignorant cachés, Templates et fichiers exclus)
    fichiers_actuels = {}
    for chemin in sorted(CHEMIN_COFFRE.rglob("*.md")):
        relatif_path = chemin.relative_to(CHEMIN_COFFRE)
        if any(p.startswith(".") or p in DOSSIERS_EXCLUS for p in relatif_path.parts):
            continue
        if chemin.name in FICHIERS_EXCLUS:
            continue
        relatif = relatif_path.as_posix()
        fichiers_actuels[relatif] = calculer_hash(chemin)

    # 3. Identifier les changements
    ajoutes_ou_modifies = [
        f for f, h in fichiers_actuels.items() if manifest_ancien.get(f) != h
    ]
    supprimes = [f for f in manifest_ancien if f not in fichiers_actuels]

    if not ajoutes_ou_modifies and not supprimes:
        print("Aucune note modifiée. L'index est déjà à jour.")
        return

    print(
        f"Changements détectés : {len(ajoutes_ou_modifies)} ajoutée(s)/modifiée(s), "
        f"{len(supprimes)} supprimée(s)."
    )

    # 4. Conserver uniquement les chunks des notes encore actives et inchangées
    fichiers_inchanges = set(fichiers_actuels) - set(ajoutes_ou_modifies)
    nouveaux_chunks = [c for c in chunks_anciens if c["fichier"] in fichiers_inchanges]

    # 5. Nettoyer et découper uniquement les notes ajoutées ou modifiées via ingest.py
    for relatif in ajoutes_ou_modifies:
        chemin = CHEMIN_COFFRE / relatif
        relatif_path = Path(relatif)

        contenu_brut = chemin.read_text(encoding="utf-8", errors="ignore")
        contenu_propre = nettoyer_obsidian(retirer_dataview(contenu_brut))

        morceaux = chunker_texte(
            contenu_propre,
            taille=TAILLE_CHUNK,
            chevauchement=CHEVAUCHEMENT,
        )

        dossier = relatif_path.parent.as_posix()
        if dossier == ".":
            dossier = ""

        for i, texte_chunk in enumerate(morceaux):
            nouveaux_chunks.append({
                "chunk_id": i,
                "fichier": relatif,
                "dossier": dossier,
                "titre": chemin.stem,
                "texte": texte_chunk,
            })

    if not nouveaux_chunks:
        print("Aucun chunk à indexer.")
        return

    # 6. Ré-encoder et reconstruire l'index FAISS
    print(f"Encodage de {len(nouveaux_chunks)} chunks avec {MODELE}...")
    modele = SentenceTransformer(MODELE)
    textes = [
        f"passage: {c['fichier']} - {c['titre']}\n{c['texte']}"
        for c in nouveaux_chunks
    ]
    embeddings = modele.encode(
        textes,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # 7. Sauvegarde
    faiss.write_index(index, str(FICHIER_FAISS))
    FICHIER_CHUNKS.write_text(
        json.dumps(nouveaux_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    FICHIER_MANIFEST.write_text(
        json.dumps(fichiers_actuels, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Index mis à jour avec succès ({len(nouveaux_chunks)} chunks au total).")


if __name__ == "__main__":
    sync_index()