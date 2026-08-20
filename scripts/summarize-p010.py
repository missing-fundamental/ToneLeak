"""Summarize the Pilot 010 deep sweep: conditions x seeds, training and audits."""

from __future__ import annotations

import json
from pathlib import Path

MODES = ("raw", "source_projected", "tone_centroid")
SEEDS = (20260819, 11, 22)
CORE = (
    "log_spectral_rmse",
    "onset_envelope_rmse",
    "rms_envelope_rmse_db",
    "dynamic_range_error_db",
)
REPORTS = Path(__file__).resolve().parent.parent / "outputs" / "reports"


def main() -> None:
    print("== training ==")
    print(f"{'mode':18s} {'seed':>9s} {'best_ep':>7s} {'best_val':>8s} {'epochs':>6s}")
    for mode in MODES:
        for seed in SEEDS:
            path = REPORTS / f"reference-gcn-p010-{mode}-c16-seed{seed}-training.json"
            if not path.exists():
                print(f"{mode:18s} {seed:9d}   (pending)")
                continue
            training = json.loads(path.read_text())["training"]
            print(
                f"{mode:18s} {seed:9d} {training['best_epoch']:7d} "
                f"{training['best_validation_loss']:8.4f} {training['completed_epochs']:6d}"
            )

    print("\n== audits ==")
    for mode in MODES:
        for seed in SEEDS:
            path = REPORTS / f"reference-gcn-p010-{mode}-c16-seed{seed}-audit.json"
            if not path.exists():
                print(f"{mode} seed {seed}: (pending)")
                continue
            audit = json.loads(path.read_text())
            swap = audit["reference_swap_error_mean"]["raw"]
            target = audit["target_error_mean"]["raw"]
            line = f"{mode} seed {seed}: gate={audit['gate_c_decision']}"
            line += "".join(
                f"\n    {key}: target {target[key]:.3f} swap {swap[key]:.3f}"
                for key in CORE
            )
            for name in (
                "swap_to_matched_random_ratio",
                "swap_to_content_control_ratio",
                "distance_normalized_swap_to_content_ratio",
            ):
                if name in audit:
                    ratios = {key: round(audit[name][key], 2) for key in CORE}
                    line += f"\n    {name}: {ratios}"
            if "embedding_distance_mean" in audit:
                line += f"\n    embedding distances: {audit['embedding_distance_mean']}"
            print(line)


if __name__ == "__main__":
    main()
