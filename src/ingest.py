import re
from pathlib import Path


MOTIF = re.compile(r'^---.*?---', re.DOTALL)
MOTIF_MERMAID = re.compile(r'```mermaid.*?```', re.DOTALL)
MOTIF_LIEN_ALIAS = re.compile(r"\[\[([^|\]]+)\|([^\]]+)\]\]")
MOTIF_LIEN_SIMPLE = re.compile(r"\[\[([^\]]+)\]\]")
MOTIF_BR = re.compile(r"<br\s*/?>")
MOTIF_TIRETS = re.compile(r'-{3,}')
MOTIF_BARRE = re.compile(r'(?:\|\s*){2,}')

def nettoyer_obsidian(texte: str):
    new_texte = MOTIF.sub('', texte)
    new_texte = MOTIF_MERMAID.sub('', new_texte)
    new_texte = MOTIF_LIEN_ALIAS.sub(r"\2", new_texte)
    new_texte = MOTIF_LIEN_SIMPLE.sub(r"\1", new_texte)
    new_texte = MOTIF_TIRETS.sub('', new_texte)
    new_texte = MOTIF_BR.sub('', new_texte)
    new_texte = MOTIF_BARRE.sub(' ', new_texte)
    
    return new_texte.strip()


def chunker_texte(texte: str, taille: int = 100, chevauchement: int = 20):
    "Parcourt un coffre Obsidian, nettoie les notes .md et retourne une liste de chunks avec métadonnées."""
    if not texte:
        return []
    
    if chevauchement >= taille:
        raise ValueError('Ler chevauchement doit être à la taille du chunk.')
    mots = texte.split()
    chunks = []
    pas = taille - chevauchement
    for i in range(0, len(mots), pas):
        fin = i + taille
        morceau = " ".join(mots[i:fin])
        if morceau:
            chunks.append(morceau)
        
    return chunks


def charger_coffre(chemin_coffre: str, taille: int = 120, chevauchement: int = 20):
    racine = Path(chemin_coffre)
    
    if not racine.exists():
        raise FileNotFoundError(f"Le dossier Obsidian n'existe pas : {chemin_coffre}")
    
    tous_les_chunks = []
    
    for fichier in racine.rglob("*.md"):
        # Ignorer les dossiers cachés (.obsidian, .git, .trash, etc.)
        if any(partie.startswith(".") for partie in fichier.relative_to(racine).parts):
            continue
    
        texte_brut = fichier.read_text(encoding='utf-8', errors='ignore')
        texte_clean = nettoyer_obsidian(texte_brut)
        morceaux = chunker_texte(texte_clean)
        
        dossier_relatif = str(fichier.relative_to(racine).parent)
        titre = fichier.stem

        for idx, contenu in enumerate(morceaux):
            tous_les_chunks.append({
                "chunk_id": f"{titre}::{idx}",
                "fichier": str(fichier.relative_to(racine)),
                "dossier": dossier_relatif,
                "titre": titre,
                "texte": contenu,
            })

    return tous_les_chunks


if __name__ == "__main__":
    chunks = charger_coffre("/mnt/c/Users/Bang/Documents/Notes_Projets")
    print(f"Total chunks générés : {len(chunks)}")
    if chunks:
        print("\n--- Exemple du 1er chunk ---")
        print(chunks[0])