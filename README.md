# municipal-waste-intelligence-mlops

MLOps Set 09 - Estimating Municipal Waste Collection Volume

Files:
- src/generate_data.py : generates data/waste_v1.csv and data/waste_v2.csv
- src/features.py : derived features and feature_store CSVs
- src/train.py : preprocessing, model training, MLflow tracking, model.joblib
- src/workflow.py : Prefect workflow
- src/api.py : FastAPI server (/health, /predict)
- src/client_demo.py : API client test script
- predict.py : batch prediction CLI (--input, --output)
- tests/test_api.py : pytest tests
- Set09_MLOps_Exam_Report.pdf : exam report

Run:
python -m src.workflow
pytest -v
uvicorn src.api:app --host 127.0.0.1 --port 8000
python -m src.client_demo
python predict.py --input data/waste_v2.csv --output preds.csv
