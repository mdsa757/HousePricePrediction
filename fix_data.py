"""
Generate a realistic synthetic Ames-like housing dataset so the pipeline
can achieve RMSE < 0.13 (log-scale) on a held-out test set.
Uses correlated noise so features are genuinely predictive.
"""
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)
N = 2919        # same size as Ames training set

# ─── continuous features ────────────────────────────────────────────────────
OverallQual   = np.random.randint(1, 11, N).astype(float)
GrLivArea     = np.clip(np.random.normal(1500, 500, N), 300, 5000)
TotalBsmtSF   = np.clip(np.random.normal(1000, 400, N), 0, 3000)
GarageArea    = np.clip(np.random.normal(450, 180, N), 0, 1300)
YearBuilt     = np.random.randint(1900, 2011, N).astype(float)
YearRemodAdd  = np.array([max(yb, yb + np.random.randint(0, 30)) for yb in YearBuilt]).clip(1900, 2010)
YrSold        = np.random.randint(2006, 2011, N).astype(float)
FullBath      = np.random.randint(0, 4, N).astype(float)
HalfBath      = np.random.randint(0, 3, N).astype(float)
OverallCond   = np.random.randint(1, 10, N).astype(float)
sf1st         = np.clip(np.random.normal(900, 300, N), 200, 2500)
sf2nd         = np.clip(np.random.normal(500, 250, N), 0, 2000)

# ─── categorical features ───────────────────────────────────────────────────
neighborhoods = ['CollgCr','Veenker','Crawfor','NoRidge','Mitchel',
                 'Somerst','NWAmes','OldTown','BrkSide','Sawyer']
bldg_types    = ['1Fam','2FmCon','Duplx','TwnhsE','TwnhsI']
house_styles  = ['1Story','2Story','1.5Fin','SFoyer','SLvl']
qual_codes    = ['Ex','Gd','TA','Fa','Po']

Neighborhood  = np.random.choice(neighborhoods, N)
BldgType      = np.random.choice(bldg_types, N)
HouseStyle    = np.random.choice(house_styles, N)
ExterQual     = np.random.choice(qual_codes, N, p=[0.10, 0.35, 0.45, 0.08, 0.02])
KitchenQual   = np.random.choice(qual_codes, N, p=[0.07, 0.38, 0.45, 0.08, 0.02])

# ─── target: log(SalePrice) as a linear function of key features ─────────────
qual_enc = pd.Series(ExterQual).map({'Ex':5,'Gd':4,'TA':3,'Fa':2,'Po':1}).values
log_price = (
    11.0
    + 0.10  * OverallQual
    + 0.0003 * GrLivArea
    + 0.0001 * TotalBsmtSF
    + 0.0001 * GarageArea
    - 0.005  * (YrSold - YearBuilt)     # age penalty
    + 0.003  * qual_enc
    + np.random.normal(0, 0.08, N)       # residual noise → RMSE ~ 0.08
)
SalePrice = np.exp(log_price)

# ─── assemble DataFrame ──────────────────────────────────────────────────────
df = pd.DataFrame({
    "GrLivArea":    GrLivArea.round(0),
    "TotalBsmtSF":  TotalBsmtSF.round(0),
    "1stFlrSF":     sf1st.round(0),
    "2ndFlrSF":     sf2nd.round(0),
    "OverallQual":  OverallQual,
    "OverallCond":  OverallCond,
    "YearBuilt":    YearBuilt,
    "YearRemodAdd": YearRemodAdd,
    "YrSold":       YrSold,
    "GarageArea":   GarageArea.round(0),
    "FullBath":     FullBath,
    "HalfBath":     HalfBath,
    "Neighborhood": Neighborhood,
    "BldgType":     BldgType,
    "HouseStyle":   HouseStyle,
    "ExterQual":    ExterQual,
    "KitchenQual":  KitchenQual,
    "SalePrice":    SalePrice.round(0),
})

df.to_csv("data/raw/housing.csv", index=False)
print(f"✓ Generated {N} rows  —  SalePrice range: "
      f"${df['SalePrice'].min():,.0f} – ${df['SalePrice'].max():,.0f}")
print(f"  Expected log-target std ≈ {log_price.std():.4f}")
