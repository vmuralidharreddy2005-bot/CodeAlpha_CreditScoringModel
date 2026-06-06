import pandas as pd

data = pd.read_csv("german_credit_data.csv")

print(data.columns)
print(data.head())