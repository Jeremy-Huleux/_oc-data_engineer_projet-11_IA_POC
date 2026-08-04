# **Assistant Virtuel RAG \- Puls-Events**

## **Contexte du Projet**

Ce projet est un **Proof of Concept (POC)** réalisé dans le cadre de la formation Data Engineer d'OpenClassrooms (Projet 11).

L'objectif est de développer un assistant conversationnel pour **Puls-Events**, une plateforme spécialisée dans la recommandation d'événements culturels.

Pour éviter le problème majeur des hallucinations inhérentes aux LLMs classiques, l'application repose sur une architecture **RAG (Retrieval-Augmented Generation)**. Le bot s'appuie exclusivement sur une base de données vectorielle locale et privée (Hauts-de-France, Année 2024\) extraite depuis l'API Open Agenda.

## **Stack Technique**

* **Ingestion & Nettoyage (ETL) :** Pandas, API REST.  
* **Vectorisation & Stockage :** FAISS (Facebook AI Similarity Search), Mistral Embeddings.  
* **Orchestration LLM :** LangChain (Syntaxe LCEL).  
* **Modèle d'Inférence :** ChatMistralAI (mistral-large-latest).  
* **Interface Web (UI) :** Streamlit.  
* **Assurance Qualité :** unittest (Tests automatisés du pipeline de données).

## **Fonctionnalités Principales**

1. **Pipeline ETL Robuste :** Contournement des limites de l'API (forçage du paramètre limit), correction stricte de l'encodage (UTF-8-SIG) et filtrage temporel dynamique sur l'année 2024\.  
2. **Sécurisation Anti-Hallucination :** Injection directe des métadonnées (Lieu, Date, Ville) à l'intérieur des *chunks* textuels avant vectorisation pour garantir la précision contextuelle du LLM.  
3. **Qualité Automatisée :** Le pipeline est protégé par des tests unitaires validant l'intégrité géographique et temporelle des données.  
4. **Interface Utilisateur :** Un front-end Streamlit interactif intégrant un cache système pour le moteur FAISS, réduisant considérablement la latence des réponses.

## **Installation et Prérequis**

### **1\. Cloner le dépôt**

git clone https://github.com/VOTRE\_NOM/puls-events-rag.git  
cd puls-events-rag

### **2\. Créer un environnement virtuel et installer les dépendances**

python \-m venv venv  
\# Activation sous Windows :  
venv\\Scripts\\activate  
\# Activation sous Mac/Linux :  
source venv/bin/activate

pip install \-r requirements.txt

### **3\. Configurer les clés d'API**

Créez un fichier nommé .env à la racine du projet et ajoutez votre clé API Mistral :

MISTRAL\_API\_KEY=votre\_cle\_api\_mistral\_ici

## **🏃‍♂️ Comment lancer le projet (Pipeline Complet)**

L'architecture est pensée en deux phases (Offline pour les données, Online pour l'interface). Il faut respecter l'ordre d'exécution suivant :

### **ÉTAPE 1 : Extraction et Nettoyage des données (Phase Offline)**

Extrait les données brutes de l'API Open Agenda, nettoie le HTML et applique le filtre métier (Année 2024).

python data\_preprocessing.py

*(Génère le fichier cleaned\_events.csv)*

### **ÉTAPE 2 : Contrôle Qualité**

Vérifie que les données respectent les Data Contracts (Géographie, Dates, etc.).

python test\_data\_quality.py

### **ÉTAPE 3 : Indexation Vectorielle FAISS**

Découpe les textes (Chunking), interroge le modèle d'embedding, et sauvegarde l'index en local.

python vectorization.py

*(Génère le dossier faiss\_index)*

### **ÉTAPE 4 : Lancement de l'Interface Web (Phase Online)**

Démarre le serveur Streamlit pour interagir avec le chatbot.

streamlit run app.py

*(Une fenêtre s'ouvrira automatiquement dans votre navigateur à l'adresse http://localhost:8501)*

## **📁 Structure du Projet**

puls-events-rag/  
│  
├── data\_preprocessing.py   \# Script ETL (Extraction API et nettoyage Pandas)  
├── test\_data\_quality.py    \# Tests unitaires du dataset  
├── vectorization.py        \# Création des embeddings et de la base FAISS  
├── app.py                  \# Interface web front-end (Streamlit) et chaîne RAG  
├── rag\_chatbot.py          \# (Optionnel) Version CLI du chatbot  
│  
├── cleaned\_events.csv      \# Fichier généré après l'étape 1  
├── faiss\_index/            \# Dossier généré après l'étape 3 (Base vectorielle)  
├── .env                    \# Fichier contenant les secrets (non versionné)  
├── requirements.txt        \# Dépendances Python  
└── README.md               \# Documentation  
