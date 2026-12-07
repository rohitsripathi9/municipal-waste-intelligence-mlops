from pathlib import Path
import numpy as np
import pandas as pd


def generate_dataset(version, n_records, seed):
    rng = np.random.default_rng(seed)

    u_a = rng.uniform(0.0, 1.0, n_records)
    if version == "V2":
        u_b = rng.uniform(0.25, 1.0, n_records)
        u_c = rng.uniform(0.25, 1.0, n_records)
        u_e = rng.uniform(0.25, 1.0, n_records)
        u_f = rng.uniform(0.0, 0.75, n_records)
    else:
        u_b = rng.uniform(0.0, 1.0, n_records)
        u_c = rng.uniform(0.0, 1.0, n_records)
        u_e = rng.uniform(0.0, 1.0, n_records)
        u_f = rng.uniform(0.0, 1.0, n_records)

    u_d = rng.uniform(0.0, 1.0, n_records)
    u_g = rng.uniform(0.0, 1.0, n_records)
    public_event = rng.binomial(1, 0.5, n_records)

    households_served = np.round(100.0 + u_a * (2500.0 - 100.0)).astype(int)
    commercial_units = np.round(0.0 + u_b * (300.0 - 0.0)).astype(int)
    days_since_collection = 1.0 + u_c * (4.0 - 1.0)
    previous_fill_level = u_d * 80.0
    footfall_index = u_e * 100.0
    recycling_participation = u_f * 80.0
    rainfall = u_g * 45.0

    a = (households_served - 100.0) / 2400.0
    b = commercial_units / 300.0
    c = (days_since_collection - 1.0) / 3.0
    d = previous_fill_level / 80.0
    e = footfall_index / 100.0
    f = recycling_participation / 80.0
    g = rainfall / 45.0
    h = public_event.astype(float)

    mean_response = (
        2.0
        + 12.0 * a
        + 8.0 * b
        + 7.0 * c
        + 10.0 * d
        + 5.0 * e
        - 5.0 * f
        + 2.0 * g
        + 5.0 * h
        + 18.0 * a * c
        + 8.0 * b * e
    )

    noise = rng.normal(0.0, 3.0, n_records)
    collection_volume_m3 = np.maximum(0.0, mean_response + noise)

    record_ids = [f"{version}_{i:04d}" for i in range(1, n_records + 1)]

    df = pd.DataFrame(
        {
            "record_id": record_ids,
            "households_served": households_served,
            "commercial_units": commercial_units,
            "days_since_collection": days_since_collection,
            "previous_fill_level": previous_fill_level,
            "footfall_index": footfall_index,
            "recycling_participation": recycling_participation,
            "rainfall": rainfall,
            "public_event": public_event,
            "collection_volume_m3": collection_volume_m3,
        }
    )
    return df


def main():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    v1_df = generate_dataset("V1", 800, 42)
    v2_df = generate_dataset("V2", 400, 43)

    v1_path = data_dir / "waste_v1.csv"
    v2_path = data_dir / "waste_v2.csv"

    v1_df.to_csv(v1_path, index=False)
    v2_df.to_csv(v2_path, index=False)

    print(f"Generated V1: {v1_df.shape} -> {v1_path}")
    print(f"Generated V2: {v2_df.shape} -> {v2_path}")


if __name__ == "__main__":
    main()
