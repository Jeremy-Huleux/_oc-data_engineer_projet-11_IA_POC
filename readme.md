# 🤖 Puls-Events RAG – Assistant IA de recommandation d'événements culturels

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-green)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-orange)
![Mistral AI](https://img.shields.io/badge/LLM-Mistral_AI-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 📖 Présentation

**Puls-Events RAG** est un **Proof of Concept (POC)** réalisé dans le cadre du **Projet 11 – Formation Data Engineer OpenClassrooms**.

L'objectif est de développer un **assistant conversationnel intelligent** capable de recommander des événements culturels dans les **Hauts-de-France** grâce à une architecture **Retrieval-Augmented Generation (RAG)**.

Le chatbot s'appuie sur les données publiques d'**OpenAgenda**, une base vectorielle **FAISS** et un modèle de langage **Mistral AI** afin de fournir des réponses pertinentes, contextualisées et limitées aux informations réellement présentes dans la base documentaire.

---

# 🚀 Fonctionnalités

- 📅 Collecte automatique des événements OpenAgenda
- 🧹 Nettoyage et préparation des données
- ✂️ Découpage intelligent des descriptions (Chunking)
- 🧠 Génération d'embeddings avec Mistral AI
- 🔍 Recherche sémantique via FAISS
- 🤖 Génération de réponses contextualisées avec LangChain
- 🛡️ Prompt anti-hallucination
- 📊 Évaluation automatique des performances avec **RAGAS**

---

# 🏛️ Architecture

```
                    OpenAgenda API
                           │
                           ▼
               data_preprocessing.py
                           │
        Nettoyage + Filtrage + Normalisation
                           │
                           ▼
               cleaned_events.csv
                           │
                           ▼
                 vectorization.py
                           │
          Chunking + Embeddings Mistral
                           │
                           ▼
                    FAISS Vector DB
                           │
                           ▼
                   rag_chatbot.py
                           │
        Recherche sémantique (Retriever)
                           │
                           ▼
                 Prompt LangChain LCEL
                           │
                           ▼
                    Mistral Large
                           │
                           ▼
                     Réponse IA
```

---

# ⚙️ Technologies utilisées

| Domaine | Technologies |
|----------|--------------|
| Langage | Python 3.11 |
| Framework IA | LangChain (LCEL) |
| LLM | Mistral AI |
| Embeddings | mistral-embed |
| Base vectorielle | FAISS |
| Evaluation | RAGAS |
| Manipulation de données | Pandas |
| Variables d'environnement | python-dotenv |

---

# 📂 Structure du projet

```
puls-events-rag/
│
├── faiss_index/                 # Base vectorielle FAISS
│
├── cleaned_events.csv           # Jeu de données nettoyé
├── evaluation_dataset.json      # Jeu d'évaluation RAGAS
│
├── data_preprocessing.py        # Extraction et nettoyage OpenAgenda
├── vectorization.py             # Génération des embeddings
├── rag_chatbot.py               # Chatbot RAG
├── test_data_quality.py         # Tests qualité des données
│
├── requirements.txt
├── .env.example
└── README.md
```

---

# ⚙️ Installation

## 1. Cloner le projet

```bash
git clone https://github.com/votre-compte/puls-events-rag.git

cd puls-events-rag
```

---

## 2. Créer un environnement virtuel

Windows

```bash
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

Linux / macOS

```bash
python3 -m venv .venv

source .venv/bin/activate
```

---

## 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 4. Configurer les variables d'environnement

Créer un fichier :

```
.env
```

Ajouter votre clé API :

```env
MISTRAL_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxx
```

---

# 🚀 Exécution

## 1. Télécharger et préparer les événements

```bash
python data_preprocessing.py
```

---

## 2. Construire la base vectorielle

```bash
python vectorization.py
```

---

## 3. Lancer le chatbot

```bash
python rag_chatbot.py
```

---

## 4. Vérifier la qualité des données

```bash
python test_data_quality.py
```

---

# 📊 Évaluation du RAG

Le projet utilise **RAGAS** afin de mesurer automatiquement les performances du système RAG.

Les principales métriques évaluées sont :

- Faithfulness
- Answer Correctness
- Context Precision
- Context Recall
- Answer Relevancy

Le jeu de test est stocké dans :

```
evaluation_dataset.json
```

Il contient des couples :

```json
{
  "question": "...",
  "reponse_attendue": "..."
}
```

Ces questions sont générées à partir des événements OpenAgenda afin de disposer d'une vérité terrain (Ground Truth) pour l'évaluation.

---

# 📚 Source des données

Les événements proviennent de l'API publique OpenAgenda :

https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/

Les données sont filtrées afin de ne conserver que les événements récents de la région **Hauts-de-France**.

---

# 🔮 Améliorations futures

- Recherche hybride (BM25 + Vector Search)
- Reranking des résultats
- Mémoire conversationnelle
- Géolocalisation de l'utilisateur
- Filtrage par distance
- Déploiement via FastAPI
- Interface Web avec Streamlit
- Mise à jour automatique de la base FAISS

---

# 👨‍💻 Auteur

**Jérémy Huleux**

Projet réalisé dans le cadre de la formation **Data Engineer** chez **OpenClassrooms**.

---

# 📄 Licence

Projet réalisé dans un cadre pédagogique.

Les données utilisées proviennent d'OpenAgenda et restent soumises à leurs conditions d'utilisation.