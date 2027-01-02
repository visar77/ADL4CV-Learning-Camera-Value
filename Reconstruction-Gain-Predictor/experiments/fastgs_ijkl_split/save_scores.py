"""Write the predictions of the saved hl_reg_wide checkpoints as a score file. They predate src/data/gain_rules.py, so baselines.evaluate refuses it."""
import argparse
from pathlib import Path

import fisherrf_compare as fc  # sets the import paths and the complete-data folder

import run
from baselines.data import save_action_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=fc.HERE / "output/hlgauss-combined-20261220/hl_reg_wide")
    parser.add_argument("--output", type=Path, help="Defaults to scores.pt beside the checkpoints")
    args = parser.parse_args()
    samples, everything, _ = fc.setup()
    paths = [args.checkpoints / f"seed{seed}.pt" for seed in run.SEEDS]
    save_action_scores(args.output or args.checkpoints / "scores.pt", samples, everything, lambda rows: fc.predicted_db(paths, rows),
                       rules=None)  # trained before the rules of src/data/gain_rules.py


if __name__ == "__main__":
    main()
