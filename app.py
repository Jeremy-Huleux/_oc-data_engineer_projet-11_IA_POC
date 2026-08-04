import os
import streamlit as st
from dotenv import load_dotenv

# Importations LangChain
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Configuration de la page Web
st.set_page_config(
    page_title="Puls-Events Chatbot",
    page_icon="🎭",
    layout="centered"
)

# 2. Fonction de chargement du RAG (Mise en cache pour la rapidité)
@st.cache_resource
def load_rag_pipeline():
    """Charge la base vectorielle et prépare la chaîne LCEL une seule fois."""
    load_dotenv()
    
    # Vérification de la clé API
    if not os.getenv("MISTRAL_API_KEY"):
        st.error("Clé API Mistral introuvable dans le fichier .env !")
        st.stop()

    CHEMIN_FAISS = "faiss_index"
    
    # Vérification de l'existence de la base FAISS
    if not os.path.exists(CHEMIN_FAISS):
        st.error("Le dossier 'faiss_index' est introuvable. Lancez d'abord vectorization.py !")
        st.stop()
        
    try:
        # Chargement des embeddings et de la base vectorielle
        embeddings = MistralAIEmbeddings(model="mistral-embed")
        vector_db = FAISS.load_local(CHEMIN_FAISS, embeddings, allow_dangerous_deserialization=True)
        retriever = vector_db.as_retriever(search_kwargs={"k": 3})
        
        # Chargement du modèle LLM
        llm = ChatMistralAI(model="mistral-large-latest", temperature=0.2)
        
        # Prompt Système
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
            
        # Création de la chaîne LCEL
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        return rag_chain
        
    except Exception as e:
        st.error(f"Erreur lors du chargement du système : {e}")
        st.stop()

# --- INTERFACE UTILISATEUR (UI) ---

st.title("🎭 Assistant Puls-Events")
st.subheader("Découvrez les événements culturels 2024 des Hauts-de-France")

# Initialisation de la mémoire du chat (Session State)
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Bonjour ! Je suis l'assistant Puls-Events. Quel événement culturel recherchez-vous aujourd'hui ?"}
    ]

# Affichage de l'historique des messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chargement du moteur RAG en arrière-plan
rag_chain = load_rag_pipeline()

# Barre de saisie utilisateur
if prompt := st.chat_input("Ex: Y a-t-il une exposition sur la forêt ?"):
    
    # 1. Afficher le message de l'utilisateur
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # 2. Générer la réponse de l'IA
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans la base de données..."):
            try:
                # Appel au RAG
                reponse = rag_chain.invoke(prompt)
                st.markdown(reponse)
                
                # Sauvegarder la réponse dans l'historique
                st.session_state.messages.append({"role": "assistant", "content": reponse})
                
            except Exception as e:
                st.error(f"Une erreur s'est produite lors de la génération : {e}")