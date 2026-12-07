import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.features import build_features

DEFAULT_MODEL = Path(__file__).resolve().parent / "artifacts" / "model.joblib"


def run_predict(input_path, output_path, model_path=DEFAULT_MODEL):
    bundle = joblib.load(model_path)
    df = pd.read_csv(input_path)
    feat_df = build_features(df)
    cols = bundle["feature_columns"]
    preds = np.maximum(0.0, bundle["pipeline"].predict(feat_df[cols]))

    if "record_id" in df.columns:
        record_ids = df["record_id"]
    else:
        record_ids = [f"REC_{i:04d}" for i in range(1, len(df) + 1)]

    out_df = pd.DataFrame(
        {
            "record_id": record_ids,
            "prediction": np.round(preds, 4),
        }
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out_df = run_predict(args.input, args.output)
    print(f"Saved {len(out_df)} predictions to {args.output}")


if __name__ == "__main__":
    main()
