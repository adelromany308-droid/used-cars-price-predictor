import streamlit as st, pandas as pd, numpy as np, joblib

st.set_page_config(page_title="Used Cars — Price Predictor", page_icon="🚗", layout="wide")

@st.cache_resource
def load():
    return joblib.load("models.joblib")
M = load()
R = M["ranges"]

st.title("🚗 Used Cars — Price Predictor")
st.caption("Regression (estimated price) + Classification (Cheap / Expensive) — models trained on 4,009 used cars.")

with st.sidebar:
    st.header("Car details")
    brand = st.selectbox("Brand", M["brands"], index=M["brands"].index("Toyota") if "Toyota" in M["brands"] else 0)
    year = st.slider("Model year", R["year"][0], R["year"][1], 2018)
    milage = st.number_input("Mileage (mi)", 0, 500000, 50000, step=1000)
    fuel = st.selectbox("Fuel type", M["fuels"])
    hp = st.slider("Horsepower", R["hp"][0], R["hp"][1], 250)
    liters = st.slider("Engine size (L)", R["liters"][0], R["liters"][1], 2.5, step=0.1)
    accident = st.radio("Accident history", ["None reported", "At least 1 accident or damage reported"])
    clean = st.radio("Clean title", ["Yes", "No"])

row = pd.DataFrame([dict(brand=brand, model_year=year, milage=float(milage), fuel_type=fuel,
                         hp=float(hp), liters=float(liters), accident=accident, clean_title=clean)])

def onehot(cols):
    X = pd.get_dummies(row[["model_year", "milage", "hp", "liters", "brand", "fuel_type", "accident", "clean_title"]],
                       columns=["brand", "fuel_type", "accident", "clean_title"], dtype=float)
    return X.reindex(columns=cols, fill_value=0.0)

def poly_input():
    d = row[["model_year", "milage", "fuel_type", "accident", "clean_title", "hp", "liters"]].copy()
    d["fuel_type"] = d.fuel_type.map(M["fmap"]).fillna(1)
    d["accident"] = d.accident.map(M["amap"]); d["clean_title"] = d.clean_title.map(M["cmap"])
    return d

tab1, tab2, tab3 = st.tabs(["💰 Price (Regression)", "🏷️ Cheap / Expensive (Classification)", "📊 Model scores"])

with tab1:
    name = st.selectbox("Regression model", list(M["reg"]), index=2)
    m = M["reg"][name]
    if name.startswith("Simple"): x = onehot(M["cols"])[["milage"]]
    elif name.startswith("Poly"): x = poly_input()
    else: x = onehot(M["cols"])
    price = max(float(m.predict(x)[0]), 0)
    mae = M["reg_scores"][name][0]
    st.metric("Estimated price", f"${price:,.0f}")
    st.write(f"Typical error of this model (MAE): **±${mae:,.0f}**  →  likely range ${max(price-mae,0):,.0f} – ${price+mae:,.0f}")
    if price > M["upper"]:
        st.warning("The regression models were trained on cars up to about $99k (outliers removed), so luxury cars above that are unreliable.")

with tab2:
    name = st.selectbox("Classification model", list(M["clf"]), index=0)
    m = M["clf"][name]
    x = onehot(M["ccols"])
    pred = int(m.predict(x)[0])
    st.metric(f"Class (threshold = median price ${M['thr']:,.0f})", "Expensive" if pred else "Cheap")
    if hasattr(m, "predict_proba"):
        p = float(m.predict_proba(x)[0][1])
        st.progress(p, text=f"Probability of 'Expensive': {p:.0%}")

with tab3:
    c1, c2 = st.columns(2)
    c1.subheader("Regression")
    c1.dataframe(pd.DataFrame(M["reg_scores"], index=["MAE ($)", "R²"]).T.round(3))
    c2.subheader("Classification (test accuracy)")
    c2.dataframe(pd.Series(M["clf_scores"], name="Accuracy").round(3))
