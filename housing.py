"""Projet 2 : prédire la valeur médiane des logements en Californie (régression)."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pd.set_option("display.max_columns", None)
os.makedirs("figures", exist_ok=True)

# ---------- Étape 1 : découverte ----------
URL = "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv"
df = pd.read_csv(URL)

print(df.shape)
print(df.isnull().sum())
print(df["ocean_proximity"].value_counts())
print("Prix plafonnés à 500001 :", (df["median_house_value"] == 500001).sum())

# ---------- Étape 2 : exploration ----------
print("Doublons :", df.duplicated().sum())
print(df.corr(numeric_only=True)["median_house_value"].sort_values(ascending=False).round(3))
print(df.groupby("ocean_proximity")["median_house_value"].agg(["mean", "count"]).round(0))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].hist(df["median_house_value"], bins=50)
axes[0].set_title("Distribution des prix")
axes[0].set_xlabel("median_house_value ($)")
sns.scatterplot(data=df, x="median_income", y="median_house_value", alpha=0.2, ax=axes[1])
axes[1].set_title("Revenu et prix")
points = axes[2].scatter(df["longitude"], df["latitude"], c=df["median_house_value"],
                         cmap="viridis", s=4)
axes[2].set_title("Carte : prix selon la position")
axes[2].set_xlabel("longitude")
axes[2].set_ylabel("latitude")
plt.colorbar(points, ax=axes[2], label="prix ($)")
plt.tight_layout()
plt.savefig("figures/exploration.png", dpi=150)
plt.show()

# ---------- Étape 3 : nouvelles colonnes et séparation ----------
df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]

y = df["median_house_value"]
X = df.drop(columns=["median_house_value"])

# random_state=0 : avec 42, les 207 valeurs manquantes tombaient toutes dans le test.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
print(X_train.shape, X_test.shape)
print("Manquants train / test :", X_train["total_bedrooms"].isnull().sum(),
      X_test["total_bedrooms"].isnull().sum())
ref = mean_absolute_error(y_test, [y_train.mean()] * len(y_test))
print("Référence MAE (toujours la moyenne) :", round(ref))

# ---------- Étape 4 : pipeline de préparation ----------
colonnes_num = X_train.select_dtypes(include="number").columns.tolist()
colonnes_cat = ["ocean_proximity"]

prep_num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
prep_cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
preparation = ColumnTransformer([
    ("num", prep_num, colonnes_num),
    ("cat", prep_cat, colonnes_cat),
])

# ---------- Étape 5 : entraîner et comparer ----------
modeles = {
    "Référence (moyenne)": DummyRegressor(strategy="mean"),
    "Régression linéaire": LinearRegression(),
    "Ridge (alpha=1)": Ridge(alpha=1),
    "Forêt aléatoire": RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1),
}

resultats = []
for nom, modele in modeles.items():
    pipe = make_pipeline(preparation, modele)
    pipe.fit(X_train, y_train)
    pred_train = pipe.predict(X_train)
    pred_test = pipe.predict(X_test)
    resultats.append([nom,
                      round(mean_absolute_error(y_train, pred_train)),
                      round(mean_absolute_error(y_test, pred_test)),
                      round(r2_score(y_train, pred_train), 3),
                      round(r2_score(y_test, pred_test), 3)])
print(pd.DataFrame(resultats, columns=["Modèle", "MAE train", "MAE test", "R² train", "R² test"]))

# ---------- Étape 6 : réglage de la forêt avec GridSearchCV ----------
pipe_foret = make_pipeline(preparation, RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1))
grille = {
    "randomforestregressor__max_depth": [10, None],
    "randomforestregressor__max_features": [0.3, 0.5, 1.0],
}
recherche = GridSearchCV(pipe_foret, grille, cv=3, scoring="neg_mean_absolute_error")
recherche.fit(X_train, y_train)

print(recherche.best_params_)
print("MAE validation croisée :", round(-recherche.best_score_))
resume = pd.DataFrame(recherche.cv_results_)
resume["MAE"] = (-resume["mean_test_score"]).round()
resume = resume.rename(columns={"param_randomforestregressor__max_depth": "max_depth",
                                "param_randomforestregressor__max_features": "max_features"})
print(resume[["max_depth", "max_features", "MAE"]].sort_values("MAE"))

meilleur = recherche.best_estimator_
pred_test = meilleur.predict(X_test)
print("MAE test :", round(mean_absolute_error(y_test, pred_test)))
print("R² test :", round(r2_score(y_test, pred_test), 3))
print("MAE train :", round(mean_absolute_error(y_train, meilleur.predict(X_train))))

# ---------- Étape 7 : évaluation détaillée ----------
erreurs = pd.DataFrame({"vrai": y_test, "predit": pred_test,
                        "ocean_proximity": X_test["ocean_proximity"]})
erreurs["erreur"] = (erreurs["vrai"] - erreurs["predit"]).abs()
print(erreurs.groupby("ocean_proximity")["erreur"].agg(["mean", "count"]).round(0))

plafonnes = erreurs["vrai"] == 500001
print("Plafonnés :", plafonnes.sum(), "| MAE", round(erreurs.loc[plafonnes, "erreur"].mean()),
      "| prédit en moyenne", round(erreurs.loc[plafonnes, "predit"].mean()))
print("Autres    :", (~plafonnes).sum(), "| MAE", round(erreurs.loc[~plafonnes, "erreur"].mean()))

importances = pd.Series(meilleur[-1].feature_importances_,
                        index=meilleur[0].get_feature_names_out())
print(importances.sort_values(ascending=False).head(6).round(3))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y_test, pred_test, s=5, alpha=0.3)
axes[0].plot([0, 500000], [0, 500000], color="red")
axes[0].set_xlabel("Prix réel ($)")
axes[0].set_ylabel("Prix prédit ($)")
axes[0].set_title("Prédit contre réel (test)")
importances.sort_values().tail(8).plot.barh(ax=axes[1])
axes[1].set_title("Colonnes les plus importantes")
plt.tight_layout()
plt.savefig("figures/evaluation.png", dpi=150)
plt.show()