import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Generate synthetic SME financial data
np.random.seed(0)
rows = 1000

data = pd.DataFrame({
    "annual_revenue": np.random.randint(500000, 5000000, rows),
    "annual_expenses": np.random.randint(300000, 4500000, rows),
    "cash_flow": np.random.randint(-300000, 1200000, rows),
    "total_debt": np.random.randint(0, 4000000, rows),
    "current_assets": np.random.randint(200000, 3000000, rows),
    "current_liabilities": np.random.randint(100000, 2500000, rows),
    "profit_margin": np.random.uniform(0.05, 0.35, rows)
})

# Define financial health label
data["is_healthy"] = (
    (data["cash_flow"] > 0) &
    (data["profit_margin"] > 0.1) &
    (data["annual_revenue"] > data["annual_expenses"])
).astype(int)

# Split data
X = data.drop("is_healthy", axis=1)
y = data["is_healthy"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
accuracy = accuracy_score(y_test, model.predict(X_test))
print("Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "model/sme_health_model.pkl")
print("Model saved successfully")
