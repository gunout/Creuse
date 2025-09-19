import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class CreuseCommuneFinanceAnalyzer:
    def __init__(self, commune_name):
        self.commune = commune_name
        self.departement = "Creuse"
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F9A602', '#6A0572', 
                      '#AB83A1', '#5CAB7D', '#2A9D8F', '#E76F51', '#264653']
        
        self.start_year = 2002
        self.end_year = 2025
        
        # Configuration spécifique à chaque commune creusoise
        self.config = self._get_commune_config()
        
    def _get_commune_config(self):
        """Retourne la configuration spécifique pour chaque commune creusoise"""
        configs = {
            "Guéret": {
                "population_base": 12800,
                "budget_base": 25,
                "type": "prefecture",
                "specialites": ["administration", "commerce", "sante", "education", "services"]
            },
            "La Souterraine": {
                "population_base": 5000,
                "budget_base": 12,
                "type": "sous-prefecture",
                "specialites": ["commerce", "transport", "artisanat", "lycee"]
            },
            "Aubusson": {
                "population_base": 3200,
                "budget_base": 10,
                "type": "patrimoniale",
                "specialites": ["tapisserie", "tourisme", "artisanat", "culture"]
            },
            "Bourganeuf": {
                "population_base": 2500,
                "budget_base": 8,
                "type": "historique",
                "specialites": ["tourisme", "histoire", "patrimoine", "lac"]
            },
            "Sainte-Feyre": {
                "population_base": 2400,
                "budget_base": 7,
                "type": "periurbaine",
                "specialites": ["residential", "commerce", "services"]
            },
            "Saint-Sulpice-le-Guérétois": {
                "population_base": 1800,
                "budget_base": 6,
                "type": "rurale",
                "specialites": ["agriculture", "elevage", "petit_commerce"]
            },
            "Felletin": {
                "population_base": 1600,
                "budget_base": 5.5,
                "type": "artisanale",
                "specialites": ["tapisserie", "artisanat", "tourisme", "lycee_professionnel"]
            },
            "Gouzon": {
                "population_base": 1500,
                "budget_base": 5,
                "type": "rurale",
                "specialites": ["agriculture", "elevage", "zones_activites"]
            },
            "Ahun": {
                "population_base": 1400,
                "budget_base": 4.5,
                "type": "patrimoniale",
                "specialites": ["sculpture", "tourisme", "artisanat"]
            },
            "Le Grand-Bourg": {
                "population_base": 1100,
                "budget_base": 4,
                "type": "rurale",
                "specialites": ["agriculture", "elevage", "services_locaux"]
            },
            "Fresselines": {
                "population_base": 500,
                "budget_base": 2.5,
                "type": "artistique",
                "specialites": ["tourisme", "art", "monet", "vallee_creuse"]
            },
            "Gentioux-Pigerolles": {
                "population_base": 400,
                "budget_base": 2,
                "type": "rurale",
                "specialites": ["patrimoine", "pacifisme", "tourisme_memoire"]
            },
            "Royère-de-Vassivière": {
                "population_base": 600,
                "budget_base": 2.8,
                "type": "touristique",
                "specialites": ["lac", "tourisme", "loisirs_nature"]
            },
            "Boussac": {
                "population_base": 1300,
                "budget_base": 4.8,
                "type": "historique",
                "specialites": ["chateau", "tapisserie", "tourisme"]
            },
            "Évaux-les-Bains": {
                "population_base": 1400,
                "budget_base": 5,
                "type": "thermale",
                "specialites": ["thermalisme", "sante", "tourisme"]
            },
            "Chambon-sur-Voueize": {
                "population_base": 900,
                "budget_base": 3.5,
                "type": "religieuse",
                "specialites": ["abbatiale", "patrimoine", "tourisme"]
            },
            "Bonnat": {
                "population_base": 1300,
                "budget_base": 4.5,
                "type": "rurale",
                "specialites": ["agriculture", "elevage", "commerce"]
            },
            "Jarnages": {
                "population_base": 500,
                "budget_base": 2.5,
                "type": "agricole",
                "specialites": ["agriculture", "elevage", "cereales"]
            },
            # Configuration par défaut pour les autres communes
            "default": {
                "population_base": 800,
                "budget_base": 3,
                "type": "rurale",
                "specialites": ["agriculture", "elevage", "petit_commerce", "services_locaux"]
            }
        }
        
        return configs.get(self.commune, configs["default"])
    
    def generate_financial_data(self):
        """Génère des données financières pour la commune"""
        print(f"🏛️ Génération des données financières pour {self.commune} ({self.departement})...")
        
        # Créer une base de données annuelle
        dates = pd.date_range(start=f'{self.start_year}-01-01', 
                             end=f'{self.end_year}-12-31', freq='Y')
        
        data = {'Annee': [date.year for date in dates]}
        
        # Données démographiques (déclin ou stagnation en Creuse)
        data['Population'] = self._simulate_population(dates)
        data['Menages'] = self._simulate_households(dates)
        
        # Recettes communales
        data['Recettes_Totales'] = self._simulate_total_revenue(dates)
        data['Impots_Locaux'] = self._simulate_tax_revenue(dates)
        data['Dotations_Etat'] = self._simulate_state_grants(dates)
        data['Autres_Recettes'] = self._simulate_other_revenue(dates)
        
        # Dépenses communales
        data['Depenses_Totales'] = self._simulate_total_expenses(dates)
        data['Fonctionnement'] = self._simulate_operating_expenses(dates)
        data['Investissement'] = self._simulate_investment_expenses(dates)
        data['Charge_Dette'] = self._simulate_debt_charges(dates)
        data['Personnel'] = self._simulate_staff_costs(dates)
        
        # Indicateurs financiers
        data['Epargne_Brute'] = self._simulate_gross_savings(dates)
        data['Dette_Totale'] = self._simulate_total_debt(dates)
        data['Taux_Endettement'] = self._simulate_debt_ratio(dates)
        data['Taux_Fiscalite'] = self._simulate_tax_rate(dates)
        
        # Investissements spécifiques adaptés à la Creuse
        data['Investissement_Agriculture'] = self._simulate_agriculture_investment(dates)
        data['Investissement_Tourisme'] = self._simulate_tourism_investment(dates)
        data['Investissement_Patrimoine'] = self._simulate_heritage_investment(dates)
        data['Investissement_Voirie'] = self._simulate_road_investment(dates)
        data['Investissement_Environnement'] = self._simulate_environment_investment(dates)
        data['Investissement_Culture'] = self._simulate_culture_investment(dates)
        
        df = pd.DataFrame(data)
        
        # Ajouter des tendances spécifiques à la commune creusoise
        self._add_municipal_trends(df)
        
        return df
    
    def _simulate_population(self, dates):
        """Simule la population de la commune (déclin en Creuse)"""
        base_population = self.config["population_base"]
        
        population = []
        for i, date in enumerate(dates):
            # Démographie en déclin en Creuse
            if self.config["type"] in ["prefecture", "sous-prefecture"]:
                decline_rate = 0.003  # Déclin plus faible pour les villes
            elif self.config["type"] in ["touristique", "thermale"]:
                decline_rate = 0.002  # Déclin très faible pour les communes touristiques
            else:
                decline_rate = 0.006  # Déclin plus marqué pour les communes rurales
                
            decline = 1 - decline_rate * i
            population.append(base_population * decline)
        
        return population
    
    def _simulate_households(self, dates):
        """Simule le nombre de ménages"""
        base_households = self.config["population_base"] / 2.2  # Taille des ménages plus petite
        
        households = []
        for i, date in enumerate(dates):
            decline = 1 - 0.004 * i  # Déclin démographique
            households.append(base_households * decline)
        
        return households
    
    def _simulate_total_revenue(self, dates):
        """Simule les recettes totales de la commune"""
        base_revenue = self.config["budget_base"]
        
        revenue = []
        for i, date in enumerate(dates):
            # Croissance très faible en Creuse
            if self.config["type"] in ["prefecture", "sous-prefecture"]:
                growth_rate = 0.008  # Croissance faible pour les villes
            elif self.config["type"] in ["touristique", "thermale"]:
                growth_rate = 0.012  # Croissance un peu plus forte pour le tourisme
            else:
                growth_rate = 0.005  # Croissance très faible pour les communes rurales
                
            growth = 1 + growth_rate * i
            noise = np.random.normal(1, 0.06)
            revenue.append(base_revenue * growth * noise)
        
        return revenue
    
    def _simulate_tax_revenue(self, dates):
        """Simule les recettes fiscales"""
        base_tax = self.config["budget_base"] * 0.40  # Part importante des impôts locaux
        
        tax_revenue = []
        for i, date in enumerate(dates):
            growth = 1 + 0.006 * i  # Croissance très faible
            noise = np.random.normal(1, 0.07)
            tax_revenue.append(base_tax * growth * noise)
        
        return tax_revenue
    
    def _simulate_state_grants(self, dates):
        """Simule les dotations de l'État (importantes pour les zones rurales)"""
        base_grants = self.config["budget_base"] * 0.50  # Part très importante des dotations
        
        grants = []
        for i, date in enumerate(dates):
            year = date.year
            # Augmentation modérée des dotations pour les zones rurales
            if year >= 2014:  # Réforme territoriale
                increase = 1 + 0.005 * (year - 2014)
            else:
                increase = 1
            
            noise = np.random.normal(1, 0.05)
            grants.append(base_grants * increase * noise)
        
        return grants
    
    def _simulate_other_revenue(self, dates):
        """Simule les autres recettes"""
        base_other = self.config["budget_base"] * 0.10  # Part faible
        
        other_revenue = []
        for i, date in enumerate(dates):
            growth = 1 + 0.004 * i  # Croissance très faible
            noise = np.random.normal(1, 0.08)
            other_revenue.append(base_other * growth * noise)
        
        return other_revenue
    
    def _simulate_total_expenses(self, dates):
        """Simule les dépenses totales"""
        base_expenses = self.config["budget_base"] * 0.95  # Dépenses légèrement inférieures aux recettes
        
        expenses = []
        for i, date in enumerate(dates):
            growth = 1 + 0.007 * i  # Croissance faible
            noise = np.random.normal(1, 0.06)
            expenses.append(base_expenses * growth * noise)
        
        return expenses
    
    def _simulate_operating_expenses(self, dates):
        """Simule les dépenses de fonctionnement"""
        base_operating = self.config["budget_base"] * 0.70  # Part très importante du fonctionnement
        
        operating = []
        for i, date in enumerate(dates):
            growth = 1 + 0.008 * i  # Croissance faible
            noise = np.random.normal(1, 0.05)
            operating.append(base_operating * growth * noise)
        
        return operating
    
    def _simulate_investment_expenses(self, dates):
        """Simule les dépenses d'investissement"""
        base_investment = self.config["budget_base"] * 0.25  # Part faible
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            # Investissements ponctuels
            if year in [2005, 2010, 2015, 2020]:
                multiplier = 1.6
            elif year in [2008, 2013, 2018, 2023]:
                multiplier = 0.8
            else:
                multiplier = 1.0
            
            growth = 1 + 0.005 * i
            noise = np.random.normal(1, 0.15)
            investment.append(base_investment * growth * multiplier * noise)
        
        return investment
    
    def _simulate_debt_charges(self, dates):
        """Simule les charges de la dette"""
        base_debt_charge = self.config["budget_base"] * 0.05  # Charges de dette modérées
        
        debt_charges = []
        for i, date in enumerate(dates):
            year = date.year
            if year >= 2005:
                increase = 1 + 0.008 * (year - 2005)
            else:
                increase = 1
            
            noise = np.random.normal(1, 0.09)
            debt_charges.append(base_debt_charge * increase * noise)
        
        return debt_charges
    
    def _simulate_staff_costs(self, dates):
        """Simule les dépenses de personnel"""
        base_staff = self.config["budget_base"] * 0.50  # Part importante du personnel
        
        staff_costs = []
        for i, date in enumerate(dates):
            growth = 1 + 0.009 * i  # Croissance faible
            noise = np.random.normal(1, 0.04)
            staff_costs.append(base_staff * growth * noise)
        
        return staff_costs
    
    def _simulate_gross_savings(self, dates):
        """Simule l'épargne brute"""
        savings = []
        for i, date in enumerate(dates):
            base_saving = self.config["budget_base"] * 0.04  # Épargne modérée
            
            year = date.year
            if year >= 2010:
                improvement = 1 + 0.006 * (year - 2010)
            else:
                improvement = 1
            
            noise = np.random.normal(1, 0.12)
            savings.append(base_saving * improvement * noise)
        
        return savings
    
    def _simulate_total_debt(self, dates):
        """Simule la dette totale"""
        base_debt = self.config["budget_base"] * 0.70  # Dette modérée
        
        debt = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2005, 2010, 2015, 2020]:
                change = 1.15
            elif year in [2008, 2013, 2018, 2023]:
                change = 0.9
            else:
                change = 1.0
            
            noise = np.random.normal(1, 0.08)
            debt.append(base_debt * change * noise)
        
        return debt
    
    def _simulate_debt_ratio(self, dates):
        """Simule le taux d'endettement"""
        ratios = []
        for i, date in enumerate(dates):
            base_ratio = 0.65  # Endettement initial modéré
            
            year = date.year
            if year >= 2010:
                improvement = 1 - 0.008 * (year - 2010)
            else:
                improvement = 1
            
            noise = np.random.normal(1, 0.06)
            ratios.append(base_ratio * improvement * noise)
        
        return ratios
    
    def _simulate_tax_rate(self, dates):
        """Simule le taux de fiscalité (moyen)"""
        rates = []
        for i, date in enumerate(dates):
            base_rate = 1.05  # Fiscalité modérée
            
            year = date.year
            if year >= 2010:
                increase = 1 + 0.004 * (year - 2010)
            else:
                increase = 1
            
            noise = np.random.normal(1, 0.03)
            rates.append(base_rate * increase * noise)
        
        return rates
    
    def _simulate_agriculture_investment(self, dates):
        """Simule l'investissement agricole"""
        base_investment = self.config["budget_base"] * 0.04
        
        # Ajustement selon les spécialités
        multiplier = 1.4 if "agriculture" in self.config["specialites"] else 0.8
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2005, 2010, 2015, 2020]:
                year_multiplier = 1.7
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.006 * i
            noise = np.random.normal(1, 0.14)
            investment.append(base_investment * growth * year_multiplier * multiplier * noise)
        
        return investment
    
    def _simulate_tourism_investment(self, dates):
        """Simule l'investissement touristique"""
        base_investment = self.config["budget_base"] * 0.03
        
        # Ajustement selon les spécialités
        multiplier = 1.8 if "tourisme" in self.config["specialites"] else 0.7
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2007, 2013, 2019, 2024]:
                year_multiplier = 1.6
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.008 * i
            noise = np.random.normal(1, 0.16)
            investment.append(base_investment * growth * year_multiplier * multiplier * noise)
        
        return investment
    
    def _simulate_heritage_investment(self, dates):
        """Simule l'investissement patrimonial"""
        base_investment = self.config["budget_base"] * 0.03
        
        # Ajustement selon les spécialités
        multiplier = 1.7 if "patrimoine" in self.config["specialites"] else 0.8
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2006, 2012, 2018, 2023]:
                year_multiplier = 1.8
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.007 * i
            noise = np.random.normal(1, 0.15)
            investment.append(base_investment * growth * year_multiplier * multiplier * noise)
        
        return investment
    
    def _simulate_road_investment(self, dates):
        """Simule l'investissement en voirie"""
        base_investment = self.config["budget_base"] * 0.05  # Part importante pour les zones rurales
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2006, 2012, 2018, 2024]:
                year_multiplier = 1.6
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.006 * i
            noise = np.random.normal(1, 0.13)
            investment.append(base_investment * growth * year_multiplier * noise)
        
        return investment
    
    def _simulate_environment_investment(self, dates):
        """Simule l'investissement environnemental"""
        base_investment = self.config["budget_base"] * 0.02
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2009, 2015, 2021]:
                year_multiplier = 1.7
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.008 * i
            noise = np.random.normal(1, 0.17)
            investment.append(base_investment * growth * year_multiplier * noise)
        
        return investment
    
    def _simulate_culture_investment(self, dates):
        """Simule l'investissement culturel"""
        base_investment = self.config["budget_base"] * 0.02
        
        # Ajustement selon les spécialités
        multiplier = 1.8 if "culture" in self.config["specialites"] else 0.7
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2010, 2016, 2022]:
                year_multiplier = 1.7
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.007 * i
            noise = np.random.normal(1, 0.16)
            investment.append(base_investment * growth * year_multiplier * multiplier * noise)
        
        return investment
    
    def _add_municipal_trends(self, df):
        """Ajoute des tendances municipales réalistes adaptées à la Creuse"""
        for i, row in df.iterrows():
            year = row['Annee']
            
            # Déclin démographique continu
            if year >= 2005:
                decline = 1 - 0.005 * (year - 2005)
                df.loc[i, 'Population'] *= decline
                df.loc[i, 'Menages'] *= decline
            
            # Augmentation de la dépendance aux dotations de l'État
            if year >= 2010:
                increase = 1 + 0.006 * (year - 2010)
                df.loc[i, 'Dotations_Etat'] *= increase
            
            # Vieillissement de la population (augmentation des dépenses sociales)
            if year >= 2008:
                aging = 1 + 0.007 * (year - 2008)
                df.loc[i, 'Fonctionnement'] *= aging
            
            # Efforts de développement touristique
            if year >= 2015:
                tourism_growth = 1 + 0.01 * (year - 2015)
                df.loc[i, 'Investissement_Tourisme'] *= tourism_growth
            
            # Impact de la crise COVID-19 (2020-2021)
            if 2020 <= year <= 2021:
                df.loc[i, 'Autres_Recettes'] *= 0.85  # Baisse des recettes touristiques
                if year == 2020:
                    df.loc[i, 'Investissement'] *= 0.8  # Report des investissements
            
            # Plan de relance pour les zones rurales (2022-2025)
            if year >= 2022:
                df.loc[i, 'Dotations_Etat'] *= 1.08
                df.loc[i, 'Investissement_Voirie'] *= 1.1
                df.loc[i, 'Investissement_Environnement'] *= 1.15
    
    def create_financial_analysis(self, df):
        """Crée une analyse complète des finances communales"""
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 24))
        
        # 1. Évolution des recettes et dépenses
        ax1 = plt.subplot(4, 2, 1)
        self._plot_revenue_expenses(df, ax1)
        
        # 2. Structure des recettes
        ax2 = plt.subplot(4, 2, 2)
        self._plot_revenue_structure(df, ax2)
        
        # 3. Structure des dépenses
        ax3 = plt.subplot(4, 2, 3)
        self._plot_expenses_structure(df, ax3)
        
        # 4. Investissements communaux
        ax4 = plt.subplot(4, 2, 4)
        self._plot_investments(df, ax4)
        
        # 5. Dette et endettement
        ax5 = plt.subplot(4, 2, 5)
        self._plot_debt(df, ax5)
        
        # 6. Indicateurs de performance
        ax6 = plt.subplot(4, 2, 6)
        self._plot_performance_indicators(df, ax6)
        
        # 7. Démographie
        ax7 = plt.subplot(4, 2, 7)
        self._plot_demography(df, ax7)
        
        # 8. Investissements sectoriels
        ax8 = plt.subplot(4, 2, 8)
        self._plot_sectorial_investments(df, ax8)
        
        plt.suptitle(f'Analyse des Comptes Communaux de {self.commune} - Creuse ({self.start_year}-{self.end_year})', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.commune}_financial_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Générer les insights
        self._generate_financial_insights(df)
    
    def _plot_revenue_expenses(self, df, ax):
        """Plot de l'évolution des recettes et dépenses"""
        ax.plot(df['Annee'], df['Recettes_Totales'], label='Recettes Totales', 
               linewidth=2, color='#2A9D8F', alpha=0.8)
        ax.plot(df['Annee'], df['Depenses_Totales'], label='Dépenses Totales', 
               linewidth=2, color='#E76F51', alpha=0.8)
        
        ax.set_title('Évolution des Recettes et Dépenses (M€)', 
                    fontsize=12, fontweight='bold')
        ax.set_ylabel('Montants (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_revenue_structure(self, df, ax):
        """Plot de la structure des recettes"""
        years = df['Annee']
        width = 0.8
        
        bottom = np.zeros(len(years))
        categories = ['Impots_Locaux', 'Dotations_Etat', 'Autres_Recettes']
        colors = ['#264653', '#2A9D8F', '#E76F51']
        labels = ['Impôts Locaux', 'Dotations État', 'Autres Recettes']
        
        for i, category in enumerate(categories):
            ax.bar(years, df[category], width, label=labels[i], bottom=bottom, color=colors[i])
            bottom += df[category]
        
        ax.set_title('Structure des Recettes (M€)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Montants (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_expenses_structure(self, df, ax):
        """Plot de la structure des dépenses"""
        years = df['Annee']
        width = 0.8
        
        bottom = np.zeros(len(years))
        categories = ['Fonctionnement', 'Investissement', 'Charge_Dette', 'Personnel']
        colors = ['#264653', '#2A9D8F', '#E76F51', '#F9A602']
        labels = ['Fonctionnement', 'Investissement', 'Charge Dette', 'Personnel']
        
        for i, category in enumerate(categories):
            ax.bar(years, df[category], width, label=labels[i], bottom=bottom, color=colors[i])
            bottom += df[category]
        
        ax.set_title('Structure des Dépenses (M€)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Montants (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_investments(self, df, ax):
        """Plot des investissements communaux"""
        ax.plot(df['Annee'], df['Investissement_Agriculture'], label='Agriculture', 
               linewidth=2, color='#264653', alpha=0.8)
        ax.plot(df['Annee'], df['Investissement_Tourisme'], label='Tourisme', 
               linewidth=2, color='#2A9D8F', alpha=0.8)
        ax.plot(df['Annee'], df['Investissement_Patrimoine'], label='Patrimoine', 
               linewidth=2, color='#E76F51', alpha=0.8)
        ax.plot(df['Annee'], df['Investissement_Voirie'], label='Voirie', 
               linewidth=2, color='#F9A602', alpha=0.8)
        ax.plot(df['Annee'], df['Investissement_Environnement'], label='Environnement', 
               linewidth=2, color='#6A0572', alpha=0.8)
        ax.plot(df['Annee'], df['Investissement_Culture'], label='Culture', 
               linewidth=2, color='#45B7D1', alpha=0.8)
        
        ax.set_title('Répartition des Investissements (M€)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Montants (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_debt(self, df, ax):
        """Plot de la dette et du taux d'endettement"""
        # Dette totale
        ax.bar(df['Annee'], df['Dette_Totale'], label='Dette Totale (M€)', 
              color='#264653', alpha=0.7)
        
        ax.set_title('Dette Communale et Taux d\'Endettement', fontsize=12, fontweight='bold')
        ax.set_ylabel('Dette (M€)', color='#264653')
        ax.tick_params(axis='y', labelcolor='#264653')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Taux d'endettement en second axe
        ax2 = ax.twinx()
        ax2.plot(df['Annee'], df['Taux_Endettement'], label='Taux d\'Endettement', 
                linewidth=3, color='#E76F51')
        ax2.set_ylabel('Taux d\'Endettement', color='#E76F51')
        ax2.tick_params(axis='y', labelcolor='#E76F51')
        
        # Combiner les légendes
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_performance_indicators(self, df, ax):
        """Plot des indicateurs de performance"""
        # Épargne brute
        ax.bar(df['Annee'], df['Epargne_Brute'], label='Épargne Brute (M€)', 
              color='#2A9D8F', alpha=0.7)
        
        ax.set_title('Indicateurs de Performance', fontsize=12, fontweight='bold')
        ax.set_ylabel('Épargne Brute (M€)', color='#2A9D8F')
        ax.tick_params(axis='y', labelcolor='#2A9D8F')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Taux de fiscalité en second axe
        ax2 = ax.twinx()
        ax2.plot(df['Annee'], df['Taux_Fiscalite'], label='Taux de Fiscalité', 
                linewidth=3, color='#F9A602')
        ax2.set_ylabel('Taux de Fiscalité', color='#F9A602')
        ax2.tick_params(axis='y', labelcolor='#F9A602')
        
        # Combiner les légendes
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_demography(self, df, ax):
        """Plot de l'évolution démographique"""
        ax.plot(df['Annee'], df['Population'], label='Population', 
               linewidth=2, color='#264653', alpha=0.8)
        
        ax.set_title('Évolution Démographique', fontsize=12, fontweight='bold')
        ax.set_ylabel('Population', color='#264653')
        ax.tick_params(axis='y', labelcolor='#264653')
        ax.grid(True, alpha=0.3)
        
        # Nombre de ménages en second axe
        ax2 = ax.twinx()
        ax2.plot(df['Annee'], df['Menages'], label='Ménages', 
                linewidth=2, color='#E76F51', alpha=0.8)
        ax2.set_ylabel('Ménages', color='#E76F51')
        ax2.tick_params(axis='y', labelcolor='#E76F51')
        
        # Combiner les légendes
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_sectorial_investments(self, df, ax):
        """Plot des investissements sectoriels"""
        years = df['Annee']
        width = 0.8
        
        bottom = np.zeros(len(years))
        categories = ['Investissement_Agriculture', 'Investissement_Tourisme', 
                     'Investissement_Patrimoine', 'Investissement_Voirie', 
                     'Investissement_Environnement', 'Investissement_Culture']
        
        colors = ['#264653', '#2A9D8F', '#E76F51', '#F9A602', '#6A0572', '#45B7D1']
        labels = ['Agriculture', 'Tourisme', 'Patrimoine', 'Voirie', 'Environnement', 'Culture']
        
        for i, category in enumerate(categories):
            ax.bar(years, df[category], width, label=labels[i], bottom=bottom, color=colors[i])
            bottom += df[category]
        
        ax.set_title('Répartition Sectorielle des Investissements (M€)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Montants (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _generate_financial_insights(self, df):
        """Génère des insights analytiques adaptés à la Creuse"""
        print(f"🏛️ INSIGHTS ANALYTIQUES - Commune de {self.commune} (Creuse)")
        print("=" * 60)
        
        # 1. Statistiques de base
        print("\n1. 📈 STATISTIQUES GÉNÉRALES:")
        avg_revenue = df['Recettes_Totales'].mean()
        avg_expenses = df['Depenses_Totales'].mean()
        avg_savings = df['Epargne_Brute'].mean()
        avg_debt = df['Dette_Totale'].mean()
        
        print(f"Recettes moyennes annuelles: {avg_revenue:.2f} M€")
        print(f"Dépenses moyennes annuelles: {avg_expenses:.2f} M€")
        print(f"Épargne brute moyenne: {avg_savings:.2f} M€")
        print(f"Dette moyenne: {avg_debt:.2f} M€")
        
        # 2. Évolution démographique
        print("\n2. 📊 ÉVOLUTION DÉMOGRAPHIQUE:")
        revenue_growth = ((df['Recettes_Totales'].iloc[-1] / 
                          df['Recettes_Totales'].iloc[0]) - 1) * 100
        population_growth = ((df['Population'].iloc[-1] / 
                             df['Population'].iloc[0]) - 1) * 100
        
        print(f"Évolution des recettes ({self.start_year}-{self.end_year}): {revenue_growth:.1f}%")
        print(f"Évolution de la population ({self.start_year}-{self.end_year}): {population_growth:.1f}%")
        
        # 3. Structure financière
        print("\n3. 📋 STRUCTURE FINANCIÈRE:")
        tax_share = (df['Impots_Locaux'].mean() / df['Recettes_Totales'].mean()) * 100
        state_share = (df['Dotations_Etat'].mean() / df['Recettes_Totales'].mean()) * 100
        investment_share = (df['Investissement'].mean() / df['Depenses_Totales'].mean()) * 100
        
        print(f"Part des impôts locaux dans les recettes: {tax_share:.1f}%")
        print(f"Part des dotations de l'État dans les recettes: {state_share:.1f}%")
        print(f"Part de l'investissement dans les dépenses: {investment_share:.1f}%")
        
        # 4. Dette et fiscalité
        print("\n4. 💰 ENDETTEMENT ET FISCALITÉ:")
        avg_debt_ratio = df['Taux_Endettement'].mean() * 100
        avg_tax_rate = df['Taux_Fiscalite'].mean()
        last_debt_ratio = df['Taux_Endettement'].iloc[-1] * 100
        
        print(f"Taux d'endettement moyen: {avg_debt_ratio:.1f}%")
        print(f"Taux d'endettement final: {last_debt_ratio:.1f}%")
        print(f"Taux de fiscalité moyen: {avg_tax_rate:.2f}")
        
        # 5. Spécificités de la commune creusoise
        print(f"\n5. 🌟 SPÉCIFICITÉS DE {self.commune.upper()} (CREUSE):")
        print(f"Type de commune: {self.config['type']}")
        print(f"Spécialités: {', '.join(self.config['specialites'])}")
        
        # 6. Événements marquants spécifiques à la Creuse
        print("\n6. 📅 ÉVÉNEMENTS MARQUANTS CREUSE:")
        print("• 2002-2005: Adaptation au déclin démographique")
        print("• 2008-2009: Impact modéré de la crise financière")
        print("• 2014: Réforme territoriale et nouvelles dotations")
        print("• 2015-2020: Efforts de développement touristique et patrimonial")
        print("• 2020-2021: Gestion de la crise COVID-19 en zone rurale")
        print("• 2022-2025: Plans de soutien aux zones rurales fragiles")
        
        # 7. Recommandations adaptées à la Creuse
        print("\n7. 💡 RECOMMANDATIONS STRATÉGIQUES:")
        if "tourisme" in self.config["specialites"]:
            print("• Développer le tourisme vert et patrimonial")
            print("• Valoriser les atouts naturels et culturels")
        if "agriculture" in self.config["specialites"]:
            print("• Soutenir l'agriculture durable et les filières locales")
            print("• Développer les circuits courts et l'agrotourisme")
        if "patrimoine" in self.config["specialites"]:
            print("• Valoriser le patrimoine architectural et culturel")
            print("• Développer les routes touristiques thématiques")
        print("• Maintenir les services publics essentiels en milieu rural")
        print("• Adapter les infrastructures au vieillissement de la population")
        print("• Développer le numérique et la télémédecine")
        print("• Favoriser l'accueil de nouvelles populations (néo-ruraux)")

def main():
    """Fonction principale pour la Creuse"""
    # Liste des communes de la Creuse
    communes = [
        "Guéret", "La Souterraine", "Aubusson", "Bourganeuf", "Sainte-Feyre",
        "Saint-Sulpice-le-Guérétois", "Felletin", "Gouzon", "Ahun", "Le Grand-Bourg",
        "Fresselines", "Gentioux-Pigerolles", "Royère-de-Vassivière", "Boussac",
        "Évaux-les-Bains", "Chambon-sur-Voueize", "Bonnat", "Jarnages"
    ]
    
    print("🏛️ ANALYSE DES COMPTES COMMUNAUX DE LA CREUSE (2002-2025)")
    print("=" * 60)
    
    # Demander à l'utilisateur de choisir une commune
    print("Liste des communes disponibles:")
    for i, commune in enumerate(communes, 1):
        print(f"{i}. {commune}")
    
    try:
        choix = int(input("\nChoisissez le numéro de la commune à analyser: "))
        if choix < 1 or choix > len(communes):
            raise ValueError
        commune_selectionnee = communes[choix-1]
    except (ValueError, IndexError):
        print("Choix invalide. Sélection de Guéret par défaut.")
        commune_selectionnee = "Guéret"
    
    # Initialiser l'analyseur
    analyzer = CreuseCommuneFinanceAnalyzer(commune_selectionnee)
    
    # Générer les données
    financial_data = analyzer.generate_financial_data()
    
    # Sauvegarder les données
    output_file = f'{commune_selectionnee}_financial_data_2002_2025.csv'
    financial_data.to_csv(output_file, index=False)
    print(f"💾 Données sauvegardées: {output_file}")
    
    # Aperçu des données
    print("\n👀 Aperçu des données:")
    print(financial_data[['Annee', 'Population', 'Recettes_Totales', 'Depenses_Totales', 'Dette_Totale']].head())
    
    # Créer l'analyse
    print("\n📈 Création de l'analyse financière...")
    analyzer.create_financial_analysis(financial_data)
    
    print(f"\n✅ Analyse des comptes communaux de {commune_selectionnee} terminée!")
    print(f"📊 Période: {analyzer.start_year}-{analyzer.end_year}")
    print("📦 Données: Démographie, finances, investissements, dette")

if __name__ == "__main__":
    main()