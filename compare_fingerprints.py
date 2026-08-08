
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUT = "results"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse a completed model family when its four result CSVs exist.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Keep this import order: importing XGBoost before the Torch-based module
    # avoids conflicting OpenMP runtimes on macOS.
    try:
        import xgboost  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "XGBoost is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    import compare_models as M

    output_dir = Path(args.out).resolve()
    cleaned = pd.read_csv(output_dir / "cleaned_dataset.csv")
    train_indices, test_indices, fold_numbers, labels = M.get_split(output_dir, cleaned)
    fingerprint_path = output_dir / "morgan_fingerprints_2048.npz"
    if fingerprint_path.exists():
        fingerprints = np.load(fingerprint_path)["fingerprints"]
    else:
        fingerprints = M.morgan_fingerprints(cleaned["SMILES"].tolist())
        np.savez_compressed(fingerprint_path, fingerprints=fingerprints)

    for family, configs in [("XGBoost", M.XGB_CONFIGS), ("Random Forest", M.RF_CONFIGS)]:
        M.run_fingerprint_family(
            family,
            configs,
            fingerprints,
            labels,
            train_indices,
            test_indices,
            fold_numbers,
            output_dir,
            args.resume,
        )


if __name__ == "__main__":
    main()
