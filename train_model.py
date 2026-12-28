import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans

# 1. Load dataset
df = pd.read_csv("data/smartcart_customers.csv")
print("Original Dataset:", df.shape)

# 2. Handle missing values
df["Income"] = df["Income"].fillna(df["Income"].median())

# 3. Feature engineering
df["Age"] = 2026 - df["Year_Birth"]

df["Dt_Customer"] = pd.to_datetime(
    df["Dt_Customer"], dayfirst=True
)

reference_date = df["Dt_Customer"].max()

df["Customer_Tenure_Days"] = (
    reference_date - df["Dt_Customer"]
).dt.days

spending_cols = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds"
]

df["Total_Spending"] = df[spending_cols].sum(axis=1)
df["Total_Children"] = df["Kidhome"] + df["Teenhome"]

df["Education"] = df["Education"].replace({
    "Basic": "Undergraduate",
    "2n Cycle": "Undergraduate",
    "Graduation": "Graduate",
    "Master": "Postgraduate",
    "PhD": "Postgraduate"
})

df["Living_With"] = df["Marital_Status"].replace({
    "Married": "Partner",
    "Together": "Partner",
    "Single": "Alone",
    "Divorced": "Alone",
    "Widow": "Alone",
    "Absurd": "Alone",
    "YOLO": "Alone"
})

# 4. Remove outliers
df = df[
    (df["Age"] < 90) &
    (df["Age"] > 0) &
    (df["Income"] < 600000)
].copy()

# 5. Select features
features = [
    "Education", "Living_With", "Income", "Recency",
    "NumDealsPurchases", "NumWebPurchases",
    "NumCatalogPurchases", "NumStorePurchases",
    "NumWebVisitsMonth", "Complain", "Response",
    "Age", "Customer_Tenure_Days",
    "Total_Spending", "Total_Children"
]

X = df[features]

categorical_features = ["Education", "Living_With"]
numerical_features = [
    col for col in features
    if col not in categorical_features
]

# 6. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 7. PCA and K-Means pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("pca", PCA(n_components=3)),
    ("kmeans", KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    ))
])

# 8. Train
model.fit(X)
df["Cluster"] = model.named_steps["kmeans"].labels_

# 9. Save model
os.makedirs("models", exist_ok=True)

joblib.dump({
    "model": model,
    "features": features,
    "reference_date": reference_date
}, "models/clustering_pipeline.pkl")

# 10. Results
print("\nCustomer Segmentation Completed!")

print("\nCluster Distribution:")
print(df["Cluster"].value_counts().sort_index())

print("\nCluster Summary:")
print(
    df.groupby("Cluster")[
        ["Income", "Total_Spending", "Age",
         "NumWebPurchases", "NumStorePurchases"]
    ].mean().round(2)
)

print("\nModel saved successfully!")
