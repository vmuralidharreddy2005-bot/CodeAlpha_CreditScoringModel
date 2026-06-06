import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
data = pd.read_csv("german_credit_data.csv")

# Remove unwanted index column
if "Unnamed: 0" in data.columns:
    data.drop("Unnamed: 0", axis=1, inplace=True)

# Fill missing values
data.fillna("Unknown", inplace=True)

# Convert all columns to numeric values
for column in data.columns:
    data[column] = pd.factorize(data[column])[0]

# Features and target
X = data.drop("Risk", axis=1)
y = data["Risk"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Save model
joblib.dump(model, "credit_model.pkl")

print("Model trained successfully!")