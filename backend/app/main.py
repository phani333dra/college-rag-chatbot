
from fastapi import FastAPI

from backend.app.api.routes import router as api_router
from backend.app.evaluation.routes import router as evaluation_router

# Create FastAPI application
app = FastAPI(
    title="College AI Chatbot",
    description="AI-powered college chatbot using RAG",
    version="1.0.0"
)

# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to College AI Chatbot!",
        "status": "Backend is running successfully"
    }

app.include_router(api_router)
app.include_router(evaluation_router)
