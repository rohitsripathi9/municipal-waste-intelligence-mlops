import json
from pathlib import Path
import pandas as pd

RAW_FEATURES = [
    "households_served",
    "commercial_units",
    "days_since_collection",
    "previous_fill_level",
    "footfall_index",
    "recycling_participation",
    "rainfall",
    "public_event",
]

DERIVED_FEATURES = [
    "household_collection_load",
    "commercial_footfall_load",
    "effective_fill_pressure",
]

FEATURE_SETS = {
    "raw_only": RAW_FEATURES,
    "raw_plus_2_derived": RAW_FEATURES + [
        "household_collection_load",
        "commercial_footfall_load",
    ],
    "raw_plus_3_derived": RAW_FEATURES + DERIVED_FEATURES,
}

TARGET_COL = "collection_volume_m3"


def build_features(df):
    out = df.copy()
    out["household_collection_load"] = out["households_served"] * out["days_since_collection"]
    out["commercial_footfall_load"] = out["commercial_units"] * out["footfall_index"]
    out["effective_fill_pressure"] = out["previous_fill_level"] * (
        1.0 - out["recycling_participation"] / 100.0
    )
    return out


def save_feature_store(v1_df, v2_df, store_dir):
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    f_v1 = build_features(v1_df)
    f_v2 = build_features(v2_df)
    f_v1["data_version"] = "V1"
    f_v2["data_version"] = "V2"
    pooled = pd.concat([f_v1, f_v2], ignore_index=True)

    f_v1.to_csv(store_dir / "features_v1.csv", index=False)
    f_v2.to_csv(store_dir / "features_v2.csv", index=False)
    pooled.to_csv(store_dir / "pooled_features.csv", index=False)

    metadata = {
        "raw_features": RAW_FEATURES,
        "derived_features": DERIVED_FEATURES,
        "feature_sets": FEATURE_SETS,
        "target": TARGET_COL,
        "v1_rows": len(f_v1),
        "v2_rows": len(f_v2),
        "pooled_rows": len(pooled),
    }
    with open(store_dir / "feature_metadata.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    return f_v1, f_v2, pooled
