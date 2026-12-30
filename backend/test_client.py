import sys
import requests
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"


def test_health():
    print("Testing /health endpoint...")
    try:
        res = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {res.status_code}")
        print("Response:", res.json())
    except Exception as e:
        print(f"Health check failed (is server running?): {e}")


def test_prediction(image_path: str):
    print(f"\nTesting /predict with image: {image_path}...")
    p = Path(image_path)
    if not p.exists():
        print(f"Error: File {image_path} does not exist.")
        return

    with open(p, "rb") as f:
        files = {"file": (p.name, f, "image/jpeg")}
        res = requests.post(f"{BASE_URL}/predict", files=files)
        print(f"Status Code: {res.status_code}")
        print("Response:")
        import json
        print(json.dumps(res.json(), indent=2))


if __name__ == "__main__":
    test_health()
    if len(sys.argv) > 1:
        test_prediction(sys.argv[1])
    else:
        print("\nTip: Pass an image path as argument to test prediction, e.g.:")
        print("python backend/test_client.py path/to/chest_xray.jpg")
