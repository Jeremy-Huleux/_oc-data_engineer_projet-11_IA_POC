import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings

# Importations modernes LCEL (LangChain Expression Language)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Charger la clé API
load_dotenv()

def load_vector_db(faiss_path: str):
    """Charge l'index vectoriel FAISS."""
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    vector_db = FAISS.load_local(faiss_path, embeddings, allow_dangerous_deserialization=True)
    return vector_db

def format_docs(docs):
    """Extrait le texte brut des documents récupérés pour l'injecter dans le prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

def create_chatbot_chain(vector_db):
    """Construit la chaîne RAG avec la syntaxe moderne LCEL."""
    
    # 1. Initialisation du modèle
    llm = ChatMistralAI(model="mistral-large-latest", temperature=0.2)

    # 2. Le Prompt
    system_prompt = (
        "Tu es un assistant virtuel conçu pour l'entreprise Puls-Events, spécialisé dans la recommandation d'événements culturels dans les Hauts-de-France. "
        "Ton objectif est de répondre aux questions de l'utilisateur de manière polie et professionnelle.\n"
        "RÈGLE N°1 : Utilise UNIQUEMENT le contexte fourni ci-dessous pour formuler ta réponse.\n"
        "RÈGLE N°2 : Si l'information ne figure pas dans le contexte, dis explicitement que tu ne possèdes pas la réponse, n'invente rien.\n"
        "RÈGLE N°3 : Quand tu parles d'un événement, précise toujours sa date et son lieu en utilisant les métadonnées fournies.\n"
        "RÈGLE N°4 : Le contexte peut contenir plusieurs événements différents. Ne mélange JAMAIS les caractéristiques d'un événement avec un autre. Si tu n'es pas sûr qu'une information appartienne à l'événement demandé, ignore-la.\n\n"
        "Contexte :\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 3. Le Retriever (chercheur d'infos dans Faiss)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    
    # 4. L'Assemblage LCEL (Le Pipe : | )
    # On passe la question au retriever, on formate le résultat, puis on donne tout au prompt, 
    # qui l'envoie à l'IA, qui nous ressort du texte pur (StrOutputParser).
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

if __name__ == "__main__":
    if not os.getenv("MISTRAL_API_KEY"):
         print("ERREUR : MISTRAL_API_KEY introuvable.")
         exit()

    CHEMIN_FAISS = "faiss_index"
    
    print("Chargement de la base de connaissances...")
    db = load_vector_db(CHEMIN_FAISS)
    chatbot = create_chatbot_chain(db)
    
    print("\n--- CHATBOT PULS-EVENTS PRÊT ---")
    print("Posez une question (ou tapez 'quit' pour quitter).")
    
    while True:
        question = input("\nVous : ")
        if question.lower() in ['quit', 'exit', 'quitter']:
            break
            
        print("Recherche en cours...")
        # L'invocation LCEL est beaucoup plus directe !
        reponse = chatbot.invoke(question)
        print(f"\n🤖 Puls-Events Bot : \n{reponse}")