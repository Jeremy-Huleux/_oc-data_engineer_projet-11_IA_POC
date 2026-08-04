import requests
import pandas as pd
import re

# Constantes de configuration de l'API
# On force le paramètre limit=100 (ou plus) pour contourner la limite native de 10 de l'API Open Agenda
API_URL = "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda/records?where=location_region:'Hauts-de-France'&limit=100"
REGION = "Hauts-de-France"

def fetch_events() -> list:
    """
    Récupère les événements depuis l'API Open Agenda pour les Hauts-de-France.
    """
    response = requests.get(API_URL)
    response.raise_for_status() # Lève une exception si la requête échoue (ex: erreur 404 ou 500)
    data = response.json()
    return data.get("results", [])

def clean_html(raw_html: str) -> str:
    """
    Supprime les balises HTML d'une chaîne de caractères (ex: <p>, <br>).
    """
    if pd.isna(raw_html):
        return ""
    cleanr = re.compile('<.*?>')
    cleantext = re.sub(cleanr, '', str(raw_html))
    return cleantext.strip()

def preprocess_data(raw_data: list) -> pd.DataFrame:
    """
    Transforme les données JSON brutes en un DataFrame Pandas propre et filtré.
    """
    df = pd.DataFrame(raw_data)
    
    if df.empty:
        print("Attention : Aucune donnée récupérée depuis l'API.")
        return df

    # 1. Renommage des colonnes pour correspondre à notre standard
    df = df.rename(columns={
        'title_fr': 'title',
        'description_fr': 'description',
        'firstdate_begin': 'date_start'
    })

    # 2. Filtrage des colonnes utiles
    colonnes_utiles = ['title', 'description', 'date_start', 'location_name', 'location_city', 'location_region']
    colonnes_presentes = [col for col in colonnes_utiles if col in df.columns]
    df = df[colonnes_presentes]

    # 3. Nettoyage de la description
    if 'description' in df.columns:
        print("Nettoyage des balises HTML...")
        df['description'] = df['description'].apply(clean_html)
        df = df[df['description'] != ""] # Suppression des descriptions devenues vides

    # -------------------------------------------------------------------
    # FILTRAGE TEMPOREL : Conservation de la fenêtre d'un an (2024)
    # -------------------------------------------------------------------
    df['date_start'] = pd.to_datetime(df['date_start'], utc=True)

    # --- BLOC DE DÉBOGAGE ---
    print(f"Total d'événements récupérés depuis l'API (avant filtrage) : {len(df)}")
    print("\nRépartition des événements par année dans les données brutes :")
    print(df['date_start'].dt.year.value_counts())
    print("-" * 50)
    # ----------------------------------

    # 4. Filtrage temporel (Année 2024 stricte)
    df = df[df['date_start'].dt.year == 2024]
    print(f"Événements de 2024 trouvés : {len(df)}")
    print(f"Nombre d'événements conservés après filtrage temporel : {len(df)}")
    # -------------------------------------------------------------------

    # 5. Dédoublonnage final
    df = df.drop_duplicates()
    return df

if __name__ == "__main__":
    print("Démarrage du pipeline ETL (Extraction, Transformation, Chargement)...")
    
    # Étape 1 : Extraction
    donnees_brutes = fetch_events()
    
    # Étape 2 : Transformation
    df_propre = preprocess_data(donnees_brutes)
    
    # Étape 3 : Chargement (Sauvegarde locale)
    # Note : utf-8-sig ici pour préserver les accents français pour l'index FAISS
    chemin_sauvegarde = "cleaned_events.csv"
    df_propre.to_csv(chemin_sauvegarde, index=False, encoding='utf-8-sig')
    
    print(f"\n✅ Pré-processing terminé. {len(df_propre)} événements sauvegardés dans {chemin_sauvegarde}.")