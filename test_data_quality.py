import unittest
import pandas as pd

class TestDataQuality(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        """
        S'exécute une seule fois au début. 
        Charge le dataset généré par l'étape de pre-processing.
        """
        try:
            cls.df = pd.read_csv("cleaned_events.csv")
        except FileNotFoundError:
            cls.df = pd.DataFrame()

    def test_01_csv_exists_and_not_empty(self):
        """Vérifie que le CSV d'entrée existe et n'est pas vide."""
        self.assertFalse(self.df.empty, "ÉCHEC : Le fichier 'cleaned_events.csv' est vide ou introuvable.")

    def test_02_region_is_correct(self):
        """Vérifie que tous les événements sont localisés dans les Hauts-de-France."""
        if self.df.empty:
            self.skipTest("Dataset vide, test de région ignoré.")
            
        # On vérifie que 'Hauts-de-France' est bien présent dans la colonne de région
        regions = self.df['location_region'].dropna().unique()
        for region in regions:
            self.assertIn("Hauts-de-France", region, f"ÉCHEC : Un événement hors région a été trouvé -> {region}")

    # def test_03_events_are_recent(self):
    #     """Vérifie que l'historique des événements ne dépasse pas 1 an (365 jours)."""
    #     if self.df.empty:
    #         self.skipTest("Dataset vide, test de date ignoré.")

    #     # Conversion stricte en datetime UTC
    #     dates = pd.to_datetime(self.df['date_start'], utc=True)
        
    #     # Calcul de la date d'il y a 365 jours par rapport à l'exécution du test
    #     date_limite = pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=365)
        
    #     # Isolation des événements trop anciens
    #     vieux_events = dates[dates < date_limite]
        
    #     # Le test valide que le nombre d'événements anciens est égal à 0
    #     self.assertEqual(len(vieux_events), 0, f"ÉCHEC : {len(vieux_events)} événements ont plus de 365 jours.")

if __name__ == '__main__':
    # Lance les tests avec un niveau de détail (verbosity) à 2 pour un bel affichage dans le terminal
    unittest.main(verbosity=2)