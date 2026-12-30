import uvicorn
import os
import sys

# Ensure root directory is on Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import HOST, PORT

if __name__ == "__main__":
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"Starting FastAPI server on http://{HOST}:{PORT}")
    uvicorn.run(
        "backend.main:app",
        host=HOST,
        port=PORT,
        reload=True,
        reload_dirs=[backend_dir],
    )
