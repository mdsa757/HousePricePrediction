"""
CLI entry point to start the FastAPI development server.

Usage:
    python run_server.py

Server runs at: http://localhost:8000
API docs at:    http://localhost:8000/docs
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,           # auto-reload on code changes
        log_level="info",
    )
