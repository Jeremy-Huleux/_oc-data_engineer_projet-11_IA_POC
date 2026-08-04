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

    def test_03_events_are_from_2024_only(self):
        """Vérifie que l'historique des événements se limite strictement à l'année 2024 (fenêtre d'un an)."""
        if self.df.empty:
            self.skipTest("Dataset vide, test de date ignoré.")

        if 'date_start' in self.df.columns:
            # Conversion en datetime
            annees = pd.to_datetime(self.df['date_start'], utc=True).dt.year
            
            # Isolation des événements qui ne sont pas de 2024
            mauvaises_annees = annees[annees != 2024]
            
            # Le test valide que le nombre d'événements hors-2024 est de 0
            self.assertEqual(
                len(mauvaises_annees), 
                0, 
                f"ÉCHEC : {len(mauvaises_annees)} événements ne datent pas de 2024."
            )

if __name__ == '__main__':
    # Lance les tests avec un niveau de détail (verbosity) à 2 pour un bel affichage dans le terminal
    unittest.main(verbosity=2)