import json
import os
import warnings

# --- CACHER LES AVERTISSEMENTS POUR UN TERMINAL PROPRE ---
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# ---------------------------------------------------------

import time
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def load_rag_pipeline():
    """Charge la chaîne RAG pour l'évaluation."""
    load_dotenv()
    
    if not os.getenv("MISTRAL_API_KEY"):
        raise ValueError("Clé API Mistral introuvable dans le fichier .env !")

    CHEMIN_FAISS = "faiss_index"
    if not os.path.exists(CHEMIN_FAISS):
        raise FileNotFoundError(f"Le dossier '{CHEMIN_FAISS}' est introuvable. Avez-vous lancé vectorization.py ?")

    print("⏳ Chargement du modèle d'Embeddings et de la base FAISS...")
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    vector_db = FAISS.load_local(CHEMIN_FAISS, embeddings, allow_dangerous_deserialization=True)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    
    # On force la température à 0 pour l'évaluation afin d'avoir les réponses les plus factuelles possibles
    llm = ChatMistralAI(model="mistral-large-latest", temperature=0.0)
    
    prompt_template = """
    Tu es un assistant virtuel conçu pour l'entreprise Puls-Events, spécialisé dans la recommandation d'événements culturels dans les Hauts-de-France. 
    Ton objectif est de répondre aux questions de l'utilisateur de manière polie et professionnelle.

    RÈGLE N°1 : Utilise UNIQUEMENT le contexte fourni ci-dessous pour formuler ta réponse.
    RÈGLE N°2 : Si l'information ne figure pas dans le contexte, dis explicitement que tu ne possèdes pas la réponse, n'invente rien.
    RÈGLE N°3 : Quand tu parles d'un événement, précise toujours sa date et son lieu en utilisant les métadonnées fournies.
    RÈGLE N°4 : Le contexte peut contenir plusieurs événements différents. Ne mélange JAMAIS les caractéristiques d'un événement avec un autre. Si tu n'es pas sûr qu'une information appartienne à l'événement demandé, ignore-la.

    Contexte :
    {context}
    
    Question de l'utilisateur : {question}
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

def evaluate_chatbot():
    """Parcourt le dataset d'évaluation et calcule le score du modèle."""
    print("\n🚀 Démarrage de l'évaluation automatisée du chatbot RAG...")
    
    try:
        rag_chain = load_rag_pipeline()
    except Exception as e:
        print(f"❌ Erreur d'initialisation : {e}")
        return

    # Chargement du dataset
    dataset_path = 'evaluation_dataset.json'
    try:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print(f"❌ Fichier '{dataset_path}' introuvable.")
        return
        
    score = 0
    total = len(dataset)
    
    print("-" * 50)
    for i, item in enumerate(dataset, 1):
        # Pause de 2 secondes pour respecter la limite de l'API Mistral (Free Tier = 1 requête/seconde)
        time.sleep(2)
        
        question = item['question']
        expected_keywords = item['expected_context_keywords']
        
        print(f"\n📝 Question {i}/{total} : {question}")
        
        try:
            # Appel au LLM
            reponse_ia = rag_chain.invoke(question)
            print(f"🤖 Réponse IA : {reponse_ia}")
            
            # Validation
            reponse_ia_lower = reponse_ia.lower()
            success = False
            
            if not expected_keywords:
                # Cas spécifique (Anti-hallucination) élargi pour capter toutes les formulations
                mots_cles_refus = ["ne possède pas", "ne possede pas", "ne sais pas", "pas dans le contexte", "aucune information", "pas d'information"]
                if any(refus in reponse_ia_lower for refus in mots_cles_refus):
                    success = True
            else:
                # Cas standard : on vérifie la présence de tous les mots-clés attendus
                success = all(keyword.lower() in reponse_ia_lower for keyword in expected_keywords)
            
            if success:
                print("✅ Résultat : SUCCÈS")
                score += 1
            else:
                print(f"❌ Résultat : ÉCHEC (Mots-clés attendus non trouvés ou réponse incorrecte)")
                print(f"   Mots-clés attendus : {expected_keywords}")
                
        except Exception as e:
            print(f"❌ ERREUR lors de la génération de la réponse : {e}")

    # Affichage du rapport final
    taux_reussite = (score / total) * 100
    print("\n" + "=" * 50)
    print("📊 RAPPORT D'ÉVALUATION FINAL")
    print("=" * 50)
    print(f"Questions traitées : {total}")
    print(f"Réponses correctes : {score}")
    print(f"Taux de réussite   : {taux_reussite:.2f}%")
    
    if taux_reussite == 100:
        print("🎉 Excellent ! Le RAG est parfaitement calibré et ne produit aucune hallucination.")
    elif taux_reussite >= 80:
        print("👍 Très bon résultat, mais quelques ajustements du prompt peuvent être nécessaires.")
    else:
        print("⚠️ Attention, le modèle hallucine ou le Retriever (FAISS) ne ramène pas les bons documents.")

if __name__ == "__main__":
    evaluate_chatbot()