from fastapi import FastAPI
from schemas import FactCheckRequest, FactCheckResponse
from factcheck_engine import fact_check

app = FastAPI(
    title="TEJAS Fact Checking API",
    description="Evidence-based, multi-source fact checking system",
    version="4.0"
)


@app.get("/")
def health_check():
    return {"status": "TEJAS fact-checking service running"}


@app.post("/factcheck", response_model=FactCheckResponse)
def check_fact(request: FactCheckRequest):
    return fact_check(request.text)
