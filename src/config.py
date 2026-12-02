"""Shared constants used by the data generator, trainer, and Streamlit app."""

# Base price per tonne CO2 (USD) by project type: illustrative values
PROJECT_TYPES = {
    "Renewable Energy (Wind/Solar)": 1.6,
    "Hydropower": 1.8,
    "Energy Efficiency": 2.5,
    "Landfill Gas / Methane Capture": 3.5,
    "REDD+ Avoided Deforestation": 6.5,
    "Improved Cookstoves": 7.0,
    "Soil Carbon / Agriculture": 12.0,
    "ARR (Afforestation/Reforestation)": 14.0,
    "Blue Carbon (Mangrove)": 18.0,
    "Biochar": 120.0,
    "Direct Air Capture": 550.0,
}

ENGINEERED = {"Biochar", "Direct Air Capture"}
REMOVAL_TYPES = {
    "Soil Carbon / Agriculture",
    "ARR (Afforestation/Reforestation)",
    "Blue Carbon (Mangrove)",
    "Biochar",
    "Direct Air Capture",
}

COUNTRY_MULT = {
    "Brazil": 1.05, "Indonesia": 0.95, "India": 0.85, "Kenya": 1.10,
    "Peru": 1.05, "Colombia": 1.05, "Vietnam": 0.90, "China": 0.80,
    "Turkey": 0.80, "USA": 1.35, "Cambodia": 1.00, "Zimbabwe": 1.00,
    "Uganda": 1.05, "Mexico": 1.00, "Tanzania": 1.05, "Ghana": 1.05,
    "Philippines": 0.95, "Bangladesh": 0.90, "Iceland": 1.00,
}

COUNTRY_FAVORED = {
    "Brazil": ["REDD+ Avoided Deforestation", "ARR (Afforestation/Reforestation)"],
    "Indonesia": ["REDD+ Avoided Deforestation", "Blue Carbon (Mangrove)"],
    "India": ["Renewable Energy (Wind/Solar)", "Improved Cookstoves", "Hydropower"],
    "China": ["Renewable Energy (Wind/Solar)", "Hydropower"],
    "Turkey": ["Renewable Energy (Wind/Solar)", "Hydropower"],
    "Kenya": ["Improved Cookstoves", "ARR (Afforestation/Reforestation)"],
    "Uganda": ["Improved Cookstoves"],
    "Tanzania": ["Improved Cookstoves", "REDD+ Avoided Deforestation"],
    "Peru": ["REDD+ Avoided Deforestation"],
    "Colombia": ["REDD+ Avoided Deforestation", "ARR (Afforestation/Reforestation)"],
    "Vietnam": ["Renewable Energy (Wind/Solar)", "Hydropower"],
    "Cambodia": ["REDD+ Avoided Deforestation"],
    "Bangladesh": ["Improved Cookstoves"],
    "Philippines": ["Blue Carbon (Mangrove)", "Hydropower"],
    "Mexico": ["Landfill Gas / Methane Capture", "Soil Carbon / Agriculture"],
    "USA": ["Landfill Gas / Methane Capture", "Direct Air Capture",
            "Soil Carbon / Agriculture", "Biochar"],
    "Iceland": ["Direct Air Capture"],
    "Ghana": ["ARR (Afforestation/Reforestation)"],
    "Zimbabwe": ["REDD+ Avoided Deforestation"],
}

STANDARD_MULT = {
    "Verra VCS": 1.00, "Gold Standard": 1.25, "ACR": 1.15, "CAR": 1.10,
    "Plan Vivo": 1.30, "Puro.earth": 1.00, "Isometric": 1.05,
}

CATEGORICAL = ["project_type", "country", "standard"]
NUMERIC = ["vintage_year", "volume_tonnes", "ccp_label", "cobenefit_score"]
TARGET = "price_usd_per_t"
REFERENCE_YEAR = 2025
DATA_PATH = "data/processed/carbon_credits.csv"
MODEL_PATH = "models/model.joblib"
METRICS_PATH = "models/metrics.json"