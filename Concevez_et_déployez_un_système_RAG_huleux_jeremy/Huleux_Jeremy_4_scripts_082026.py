import os
import pandas as pd
from dotenv import load_dotenv

# Les importations modernes et corrigées
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS

# Charger les variables d'environnement (fichier .env contenant MISTRAL_API_KEY)
load_dotenv()

def create_vector_db(csv_path: str, faiss_path: str):
    """
    Lit le fichier CSV nettoyé, transforme les descriptions en vecteurs mathématiques (embeddings)
    avec Mistral, et sauvegarde l'index FAISS localement.
    """
    print(f"Chargement des données depuis {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print("Erreur : Le fichier CSV n'existe pas. Lance d'abord le script de pre-processing.")
        return

    # 1. Création des objets Document LangChain
    print("Création des documents LangChain...")
    documents = []
    
    # On itère sur chaque ligne du DataFrame
    for index, row in df.iterrows():
        if pd.notna(row['description']) and str(row['description']).strip() != "":
            
            # --- LA MODIFICATION ---
            # On inclut le titre, la date et le lieu directement dans le texte à vectoriser
            titre = str(row.get('title', 'Titre inconnu'))
            lieu = str(row.get('location_name', 'Lieu inconnu'))
            ville = str(row.get('location_city', 'Ville inconnue'))
            date = str(row.get('date_start', 'Date inconnue'))
            desc = str(row['description'])
            
            # Ce bloc de texte complet sera envoyé au LLM
            contenu_enrichi = f"Titre : {titre}\nDate : {date}\nLieu : {lieu} à {ville}\nDescription : {desc}"
            # ----------------------------------------
            
            metadonnees = {
                "titre": titre,
                "lieu": lieu,
                "date": date
            }
            
            # On utilise contenu_enrichi pour le page_content
            doc = Document(page_content=contenu_enrichi, metadata=metadonnees)
            documents.append(doc)

    if not documents:
        print("Aucun document valide à vectoriser.")
        return

    # 2. Découpage (Chunking)
    print("Découpage des textes (Chunking)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""] 
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"{len(chunks)} morceaux (chunks) générés à partir des descriptions enrichies.")

    # 3. Vectorisation et Indexation FAISS
    print("Connexion à l'API Mistral pour l'embedding et création de l'index FAISS...")
    
    if not os.getenv("MISTRAL_API_KEY"):
        print("ERREUR CRITIQUE : MISTRAL_API_KEY introuvable dans le fichier .env")
        return
        
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    
    vector_db = FAISS.from_documents(chunks, embeddings)
    
    # 4. Sauvegarde locale
    vector_db.save_local(faiss_path)
    print(f"Base vectorielle FAISS sauvegardée avec succès dans le dossier : '{faiss_path}'")

if __name__ == "__main__":
    CHEMIN_CSV = "cleaned_events.csv"
    CHEMIN_FAISS = "faiss_index"
    
    create_vector_db(CHEMIN_CSV, CHEMIN_FAISS)