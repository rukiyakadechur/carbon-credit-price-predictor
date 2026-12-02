"""Generate a logical synthetic carbon-credit price dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    PROJECT_TYPES, ENGINEERED, REMOVAL_TYPES, COUNTRY_MULT, COUNTRY_FAVORED,
    STANDARD_MULT, REFERENCE_YEAR, DATA_PATH,
)

COBENEFIT_BASE = {
    "ARR (Afforestation/Reforestation)": 4.0, "Blue Carbon (Mangrove)": 4.5,
    "Improved Cookstoves": 4.0, "REDD+ Avoided Deforestation": 3.5,
    "Soil Carbon / Agriculture": 3.0,
}


def pick_standard(rng, ptype, country):
    if ptype in ENGINEERED:
        return rng.choice(["Puro.earth", "Isometric", "Verra VCS"], p=[0.5, 0.3, 0.2])
    if country == "USA":
        return rng.choice(["ACR", "CAR", "Verra VCS"], p=[0.4, 0.4, 0.2])
    return rng.choice(["Verra VCS", "Gold Standard", "Plan Vivo"], p=[0.65, 0.28, 0.07])


def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    countries = list(COUNTRY_MULT)
    types = list(PROJECT_TYPES)
    rows = []

    for _ in range(n):
        country = rng.choice(countries)
        w = np.array([3.0 if t in COUNTRY_FAVORED.get(country, []) else 1.0 for t in types])
        w *= np.array([0.25 if t in ENGINEERED else 1.0 for t in types])
        ptype = rng.choice(types, p=w / w.sum())

        standard = pick_standard(rng, ptype, country)
        vintage = int(rng.integers(2012, REFERENCE_YEAR + 1))
        volume = int(np.clip(rng.lognormal(np.log(150_000), 1.0), 1_000, 10_000_000))
        cobenefit = int(np.clip(round(COBENEFIT_BASE.get(ptype, 2.0) + rng.normal(0, 0.8)), 1, 5))
        ccp = int(rng.random() < (0.30 if vintage >= 2022 else 0.05))

        age = REFERENCE_YEAR - vintage
        decay = 0.02 if ptype in REMOVAL_TYPES else 0.07

        price = PROJECT_TYPES[ptype] * COUNTRY_MULT[country] * STANDARD_MULT[standard]
        price *= np.exp(-decay * age)
        price *= (volume / 100_000) ** -0.03
        price *= 1 + 0.06 * (cobenefit - 3)
        price *= 1.20 if ccp else 1.0
        price *= rng.lognormal(0, 0.15)
        price = max(round(float(price), 2), 0.30)

        rows.append({
            "project_type": ptype, "country": country, "standard": standard,
            "vintage_year": vintage, "volume_tonnes": volume,
            "ccp_label": ccp, "cobenefit_score": cobenefit,
            "price_usd_per_t": price,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    Path(DATA_PATH).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(df.shape)
    print(df.groupby("project_type")["price_usd_per_t"].median().sort_values())