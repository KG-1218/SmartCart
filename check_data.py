import pandas as pd

df = pd.read_csv("data/smartcart_customers.csv")

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nFirst 5 records:")
print(df.head())
