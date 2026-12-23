import json
import requests
from retriever import rechercher


def repondre_stream(
    question: str,
    k: int = 5,
    seuil_faiss: float = 0.81,
    seuil_bm25: float = 3.0,
) -> None:
    resultats = rechercher(question, k=k)

    # 1. Filtre de confiance hybride sur le meilleur résultat
    if not resultats:
        print("Je n'ai trouvé aucune information pertinente dans les notes.")
        return

    meilleur = resultats[0]
    meilleur = resultats[0]

    # 1. Garde-fou global : rejette le hors-sujet (ex. recette des crêpes)
    if not resultats or (meilleur["score"] < 0.81 and meilleur["score_bm25"] < 4.0):
        print("Je n'ai trouvé aucune information pertinente dans les notes.")
        return

    # 2. Filtrage des passages selon la nature de la question
    if meilleur["score_rrf"] >= 0.025:
        # Accord hybride (FAISS + BM25) : on garde les chunks bien classés dans la fusion
        passages = [
            r for r in resultats
            if r["score_rrf"] >= 0.022
        ]
    else:
        # Question purement conceptuelle / reformulée : on fait confiance à FAISS
        passages = [r for r in resultats if r["score"] >= 0.81]

    # 2. On garde uniquement les passages au-dessus d'au moins un des deux seuils
    passages = [
        r for r in resultats
        if r["score"] >= seuil_faiss or r["score_bm25"] >= seuil_bm25
    ]

    # 3. Construction du contexte numéroté
    blocs = []
    for i, r in enumerate(passages, start=1):
        blocs.append(f"[Source {i} : {r['fichier']} - {r['titre']}]\n{r['texte']}")

    contexte = "\n\n---\n\n".join(blocs)

    # 4. Prompt RAG (sans consigne de citation pour éviter les doublons avec Python)
    prompt = f"""Tu es un assistant technique qui répond aux questions à partir des notes fournies ci-dessous.
Règles strictes :
- Réponds uniquement à partir des extraits du contexte.
- Si l'information n'est pas présente dans le contexte, dis-le clairement sans inventer.
- N'ajoute pas de section "Sources" à la fin de ta réponse.

Contexte :
{contexte}

Question : {question}
Réponse :"""

    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "qwen2.5:7b",
        "prompt": prompt,
        "stream": True,
    }

    # 5. Appel Ollama en streaming
    with requests.post(url, json=payload, stream=True, timeout=120) as response:
        response.raise_for_status()
        for ligne in response.iter_lines():
            if not ligne:
                continue
            donnee = json.loads(ligne.decode("utf-8"))
            print(donnee.get("response", ""), end="", flush=True)
            if donnee.get("done"):
                break

    # 6. Construction garantie des sources uniques côté Python (meilleur score RRF conservé)
    sources_vues = {}
    for r in passages:
        cle = f"{r['fichier']} - {r['titre']}"
        if cle not in sources_vues or r["score_rrf"] > sources_vues[cle]["score_rrf"]:
            sources_vues[cle] = r

    bloc_sources = "\n".join(
        f"- {nom} (RRF : {r['score_rrf']:.4f} | FAISS : {r['score']:.3f} | BM25 : {r['score_bm25']:.2f})"
        for nom, r in sources_vues.items()
    )

    print(f"\n\nSources :\n{bloc_sources}")


if __name__ == "__main__":
    print("RAG Obsidian hybride prêt ! Tape ta question (ou 'quit' pour quitter).\n")

    while True:
        try:
            question = input("Toi > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nÀ plus !")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("À plus !")
            break

        print("\nAssistant >")
        repondre_stream(question)
        print("\n" + "-" * 50 + "\n")