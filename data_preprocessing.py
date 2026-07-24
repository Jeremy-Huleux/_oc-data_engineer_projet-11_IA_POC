import requests
import pandas as pd
import re

# Constantes
API_URL = "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda/records"
REGION = "Hauts-de-France"

def fetch_events(region: str, limit: int = 100) -> list:
    print(f"Récupération des événements pour la région : {region}...")
    params = {
        "where": f'location_region:"{region}"',
        "limit": limit
    }
    response = requests.get(API_URL, params=params)
    response.raise_for_status()
    data = response.json()
    return data.get("results", [])

def clean_html(raw_html: str) -> str:
    if pd.isna(raw_html):
        return ""
    cleanr = re.compile('<.*?>')
    cleantext = re.sub(cleanr, '', str(raw_html))
    return cleantext.strip()

def preprocess_data(raw_data: list) -> pd.DataFrame:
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
        df = df[df['description'] != ""]

    # 4. Filtrage par date (< 1 an)
    # if 'date_start' in df.columns:
    #     print("Filtrage des dates...")
    #     df['date_start'] = pd.to_datetime(df['date_start'], utc=True)
    #     # On calcule la date d'il y a 365 jours
    #     date_limite = pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=365)
    #     df = df[df['date_start'] >= date_limite]

    df = df.drop_duplicates()
    return df

if __name__ == "__main__":
    donnees_brutes = fetch_events(REGION, limit=100)
    df_propre = preprocess_data(donnees_brutes)
    
    chemin_sauvegarde = "cleaned_events.csv"
    df_propre.to_csv(chemin_sauvegarde, index=False)
    print(f"Pré-processing terminé. {len(df_propre)} événements sauvegardés dans {chemin_sauvegarde}.")