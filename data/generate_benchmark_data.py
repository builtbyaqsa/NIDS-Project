from pathlib import Path
import numpy as np
import pandas as pd


def generate_benchmark_dataset(
    n_samples: int = 1000,
    output_path: str = "data/processed/benchmark_traffic.csv",
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)

    half = n_samples // 2
    other = n_samples - half

    # Normal traffic flows (0)
    normal_duration = rng.integers(0, 12, size=half)
    normal_protocol = rng.choice([0, 1], size=half, p=[0.75, 0.25])
    normal_service = rng.integers(0, 4, size=half)
    normal_src_bytes = rng.integers(40, 1800, size=half)
    normal_dst_bytes = rng.integers(60, 2200, size=half)
    normal_label = np.zeros(half, dtype=int)

    # Intrusion / anomalous flows (1)
    attack_duration = rng.integers(0, 60, size=other)
    attack_protocol = rng.choice([0, 1, 2], size=other, p=[0.4, 0.3, 0.3])
    attack_service = rng.integers(1, 7, size=other)
    attack_src_bytes = rng.integers(2500, 15000, size=other)
    attack_dst_bytes = rng.integers(0, 900, size=other)
    attack_label = np.ones(other, dtype=int)

    df = pd.DataFrame(
        {
            "duration": np.concatenate([normal_duration, attack_duration]),
            "protocol_type": np.concatenate([normal_protocol, attack_protocol]),
            "service": np.concatenate([normal_service, attack_service]),
            "src_bytes": np.concatenate([normal_src_bytes, attack_src_bytes]),
            "dst_bytes": np.concatenate([normal_dst_bytes, attack_dst_bytes]),
            "label": np.concatenate([normal_label, attack_label]),
        }
    )

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    print(f"Generated {len(df)} rows at: {out_file}")
    print(df["label"].value_counts().rename({0: "Normal (0)", 1: "Attack (1)"}))
    return out_file


if __name__ == "__main__":
    generate_benchmark_dataset()