"""Shared data cleaning + feature engineering (used by train.py and app.py, so training and serving always match)."""
import numpy as np, pandas as pd

LUXURY = {"Porsche", "Ferrari", "Lamborghini", "Bentley", "Rolls-Royce", "Maserati", "McLaren", "Aston", "Lotus",
          "Bugatti", "Maybach", "Mercedes-Benz", "BMW", "Audi", "Land", "Jaguar", "Lexus", "Genesis", "Cadillac", "Tesla"}
NUM_COLS = ["model_year", "milage", "hp", "liters", "age", "log_mil", "mil_per_year", "log_hp", "hp_per_l",
            "lux", "cyl", "turbo", "electric", "auto", "speeds"]
SPLINE_COLS = ["age", "log_mil", "hp", "liters"]
CAT_COLS = ["brand", "fuel_type", "accident", "clean_title"]


def clean_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning as the notebooks (price/milage to numbers, fuel_type, clean_title, hp, liters)."""
    df = raw.copy()
    if not pd.api.types.is_numeric_dtype(df["price"]):
        df["price"] = df["price"].str.replace("$", "", regex=False).str.replace(",", "").astype(float)
    if not pd.api.types.is_numeric_dtype(df["milage"]):
        df["milage"] = df["milage"].str.replace(" mi.", "", regex=False).str.replace(",", "").astype(float)
    df["fuel_type"] = df["fuel_type"].replace({"–": np.nan, "not supported": np.nan})
    df["clean_title"] = df["clean_title"].fillna("No")
    df["hp"] = df["engine"].str.extract(r"(\d+\.?\d*)HP", expand=False).astype(float)
    df["liters"] = df["engine"].str.extract(r"(\d+\.?\d*)\s*(?:L|Liter)", expand=False).astype(float)
    return df


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Engineered features of the improved Logistic Regression / Decision Tree (row by row, no leakage)."""
    f = d.copy()
    f["fuel_type"] = f["fuel_type"].fillna("missing")
    eng = f["engine"].fillna(""); trn = f["transmission"].fillna("")
    f["cyl"] = eng.str.extract(r"(\d+)\s*Cylinder|V(\d+)|I(\d)|H(\d)", expand=True).bfill(axis=1).iloc[:, 0].astype(float)
    f["turbo"] = eng.str.contains("Turbo|Supercharg", case=False).astype(int)
    f["electric"] = eng.str.contains("Electric|Battery", case=False).astype(int)
    f["auto"] = trn.str.contains("A/T|Automatic|CVT|Dual", case=False).astype(int)
    f["speeds"] = trn.str.extract(r"(\d+)-Speed", expand=False).astype(float)
    f["age"] = 2026 - f["model_year"]
    f["log_mil"] = np.log1p(f["milage"])
    f["mil_per_year"] = f["milage"] / np.maximum(f["age"], 1)
    f["log_hp"] = np.log1p(f["hp"])
    f["hp_per_l"] = f["hp"] / np.maximum(f["liters"], 0.5)
    f["lux"] = f["brand"].isin(LUXURY).astype(int)
    f["etext"] = (eng + " " + trn + " " + f["model"].fillna("")).str.lower()
    return f


FUEL_WORD = {"Gasoline": "Gasoline Fuel", "Hybrid": "Hybrid", "Diesel": "Diesel Fuel",
             "E85 Flex Fuel": "Flexible Fuel", "Plug-In Hybrid": "Plug-In Hybrid"}


def engine_text(hp, liters, cyl, turbo, fuel):
    """Builds an engine description like the ones in the dataset, from the form inputs."""
    if fuel == "Electric / not listed":
        return f"{hp:.1f}HP Electric Motor Electric Fuel System"
    v = "V" if cyl >= 6 else ""
    return f"{hp:.1f}HP {liters:.1f}L {v}{cyl} Cylinder Engine {FUEL_WORD.get(fuel, 'Gasoline Fuel')}" + (" Turbo" if turbo else "")
