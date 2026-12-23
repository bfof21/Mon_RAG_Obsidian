from retriever import rechercher

# Seuils alignés sur src/generator.py
K = 5
SEUIL_FAISS = 0.81
SEUIL_BM25 = 4.0
SEUIL_RRF_ACCORD = 0.025
SEUIL_RRF_PASSAGE = 0.022

# Jeu de test : à ajuster avec tes vraies notes au fil du temps
# - "attendu": sous-chaîne du nom de fichier attendu (ou None si hors-sujet)
BENCHMARK = [
    # 1. Acronymes et termes exacts
    {
        "type": "acronyme",
        "question": "C'est quoi CODAC-GQ ?",
        "attendu": "Dossier Car-Like-Robot.md",
    },
    {
        "type": "acronyme",
        "question": "Explique-moi CODACGQ",
        "attendu": "Résumé Audit Dossier.md",
    },
    {
        "type": "acronyme",
        "question": "C'est quoi RDES ?",
        "attendu": "Projet PING",
    },
    # 2. Questions conceptuelles / reformulées
    {
        "type": "conceptuel",
        "question": "Comment anticiper et optimiser le comportement d'un robot face à des obstacles ?",
        "attendu": "Dossier Car-Like-Robot.md",
    },
    {
        "type": "conceptuel",
        "question": "Quelle est la différence entre la stabilité et la convergence dans mes algorithmes d'apprentissage ?",
        "attendu": "Chapitre 4.md",
    },
    {
        "type": "conceptuel",
        "question": "Comment fonctionne la commande prédictive sur un système contraint ?",
        "attendu": "MPC.md",
    },
    {
        "type": "conceptuel",
        "question": "Comment éviter le surapprentissage sur un modèle de machine learning ?",
        "attendu": "Projet_End-to-End_Maison",
    },
    {
        "type": "conceptuel",
        "question": "Comment sont traitées les données d'accéléromètre dans le stage basket ?",
        "attendu": "Projet Stage Basket",
    },
    # 3. Hors-sujet (doivent être bloquées par le garde-fou)
    {
        "type": "hors-sujet",
        "question": "Quelle est la recette des crêpes ?",
        "attendu": None,
    },
    {
        "type": "hors-sujet",
        "question": "Quel est le meilleur moment pour tailler un rosier ?",
        "attendu": None,
    },
]


def filtrer_passages(resultats: list[dict]) -> list[dict]:
    """Reproduit exactement le filtre à deux étages de src/generator.py."""
    if not resultats:
        return []
    meilleur = resultats[0]
    if meilleur["score"] < SEUIL_FAISS and meilleur["score_bm25"] < SEUIL_BM25:
        return []
    if meilleur["score_rrf"] >= SEUIL_RRF_ACCORD:
        return [r for r in resultats if r["score_rrf"] >= SEUIL_RRF_PASSAGE]
    return [r for r in resultats if r["score"] >= SEUIL_FAISS]


def evaluer() -> None:
    nb_pertinentes = 0
    hits_at_5 = 0
    somme_rr = 0.0

    nb_hs = 0
    hs_rejetes = 0

    print("=== Évaluation RAG hybride ===\n")

    for i, cas in enumerate(BENCHMARK, start=1):
        q = cas["question"]
        attendu = cas["attendu"]
        type_q = cas["type"]

        bruts = rechercher(q, k=K)
        retenus = filtrer_passages(bruts)

        if attendu is None:
            nb_hs += 1
            rejete = len(retenus) == 0
            if rejete:
                hs_rejetes += 1
            statut = "OK (rejeté)" if rejete else f"ÉCHEC ({len(retenus)} faux positif(s))"
            top1 = bruts[0] if bruts else {}
            print(
                f"[{i:02d}] ({type_q}) {statut}\n"
                f"     Q : {q}\n"
                f"     Top 1 brut : {top1.get('fichier', '-')} "
                f"(FAISS={top1.get('score', 0):.3f} | BM25={top1.get('score_bm25', 0):.2f} | RRF={top1.get('score_rrf', 0):.4f})\n"
            )
            continue

        nb_pertinentes += 1
        rang_trouve = None
        for rang, r in enumerate(retenus, start=1):
            if attendu.lower() in r["fichier"].lower():
                rang_trouve = rang
                break

        if rang_trouve is not None:
            hits_at_5 += 1
            somme_rr += 1.0 / rang_trouve
            statut = f"OK (rang {rang_trouve}/{len(retenus)})"
        else:
            statut = "ÉCHEC (absent après filtre)"

        sources = ", ".join(r["fichier"] for r in retenus[:3]) or "aucune"
        print(
            f"[{i:02d}] ({type_q}) {statut}\n"
            f"     Q : {q}\n"
            f"     Attendu : {attendu} | Top retenus : {sources}\n"
        )

    recall_5 = hits_at_5 / nb_pertinentes if nb_pertinentes else 0.0
    mrr_5 = somme_rr / nb_pertinentes if nb_pertinentes else 0.0
    taux_rejet_hs = hs_rejetes / nb_hs if nb_hs else 0.0

    print("-" * 50)
    print(f"Recall@{K}          : {hits_at_5}/{nb_pertinentes} ({recall_5:.1%})")
    print(f"MRR@{K}             : {mrr_5:.3f}")
    print(f"Rejet hors-sujet   : {hs_rejetes}/{nb_hs} ({taux_rejet_hs:.1%})")
    print("-" * 50)


if __name__ == "__main__":
    evaluer()