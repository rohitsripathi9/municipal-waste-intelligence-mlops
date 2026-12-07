import json
from pathlib import Path
import httpx

BASE_URL = "http://127.0.0.1:8000"
OUT_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "api_demo_output.txt"


def main():
    lines = []

    with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
        r_health = client.get("/health")
        lines.append(f"GET /health -> {r_health.status_code}")
        lines.append(json.dumps(r_health.json(), indent=2))
        lines.append("")

        valid_1 = {
            "record_id": "DEMO_001",
            "households_served": 1200,
            "commercial_units": 85,
            "days_since_collection": 2.5,
            "previous_fill_level": 45.0,
            "footfall_index": 55.0,
            "recycling_participation": 35.0,
            "rainfall": 10.0,
            "public_event": 0,
        }
        r1 = client.post("/predict", json=valid_1)
        lines.append(f"POST /predict (Valid 1 - Normal) -> {r1.status_code}")
        lines.append(f"Request: {json.dumps(valid_1)}")
        lines.append(f"Response: {json.dumps(r1.json(), indent=2)}")
        lines.append("")

        valid_2 = {
            "record_id": "DEMO_002",
            "households_served": 2100,
            "commercial_units": 240,
            "days_since_collection": 3.5,
            "previous_fill_level": 72.0,
            "footfall_index": 88.0,
            "recycling_participation": 15.0,
            "rainfall": 20.0,
            "public_event": 1,
        }
        r2 = client.post("/predict", json=valid_2)
        lines.append(f"POST /predict (Valid 2 - Festival/High) -> {r2.status_code}")
        lines.append(f"Request: {json.dumps(valid_2)}")
        lines.append(f"Response: {json.dumps(r2.json(), indent=2)}")
        lines.append("")

        invalid_1 = {
            "record_id": "DEMO_BAD",
            "households_served": -50,
            "commercial_units": 40,
            "days_since_collection": 2.0,
            "previous_fill_level": 30.0,
            "footfall_index": 40.0,
            "recycling_participation": 95.0,
            "rainfall": 5.0,
            "public_event": 0,
        }
        r3 = client.post("/predict", json=invalid_1)
        lines.append(f"POST /predict (Invalid - Negative Households & Recycling > 80%) -> {r3.status_code}")
        lines.append(f"Request: {json.dumps(invalid_1)}")
        lines.append(f"Response: {json.dumps(r3.json(), indent=2)}")

    text = "\n".join(lines)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
