from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel
from model.health_engine import assess_financial_health

app = FastAPI(title="SME Financial Health API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (for development only)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input schema
class SMEInput(BaseModel):
    annual_revenue: float
    annual_expenses: float
    cash_flow: float
    total_debt: float
    current_assets: float
    current_liabilities: float
    profit_margin: float


@app.get("/")
def home():
    return {"message": "SME Financial Health API is running"}


@app.post("/assess")
def assess_health(data: SMEInput):
    result = assess_financial_health(data.dict())
    return result
