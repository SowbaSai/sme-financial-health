import joblib
import pandas as pd

# Load trained ML model
model = joblib.load("model/sme_health_model.pkl")

FEATURE_COLUMNS = [
    "annual_revenue",
    "annual_expenses",
    "cash_flow",
    "total_debt",
    "current_assets",
    "current_liabilities",
    "profit_margin"
]

def assess_financial_health(input_data: dict):
    """
    Assess SME financial health using ML model

    Expected input_data keys:
    annual_revenue, annual_expenses, cash_flow,
    total_debt, current_assets, current_liabilities, profit_margin
    """

    # Convert input to DataFrame (prevents warnings)
    df = pd.DataFrame([[ 
        input_data["annual_revenue"],
        input_data["annual_expenses"],
        input_data["cash_flow"],
        input_data["total_debt"],
        input_data["current_assets"],
        input_data["current_liabilities"],
        input_data["profit_margin"]
    ]], columns=FEATURE_COLUMNS)

    # Predict probability
    probability = model.predict_proba(df)[0][1]
    health_score = float(round(probability * 100, 2))

    # Risk classification
    if health_score < 40:
        risk_level = "High Risk"
    elif health_score < 70:
        risk_level = "Moderate Risk"
    else:
        risk_level = "Financially Healthy"

    return {
        "health_score": health_score,
        "risk_level": risk_level
    }


# -------------------------------
# Test run (keep for now)
# -------------------------------
if __name__ == "__main__":
    sample_sme = {
        "annual_revenue": 2500000,
        "annual_expenses": 1800000,
        "cash_flow": 400000,
        "total_debt": 900000,
        "current_assets": 1200000,
        "current_liabilities": 600000,
        "profit_margin": 0.18
    }

    result = assess_financial_health(sample_sme)
    print(result)
