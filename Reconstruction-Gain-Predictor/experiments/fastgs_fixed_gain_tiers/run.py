"""Train the five- or six-class LVSM baseline using fixed PSNR gain cutoffs."""
import argparse
import math
from pathlib import Path

from experiments.fastgs_eleven_class_errors.run import render, train

CUTOFFS = {5: (0, .5, 1, 1.5), 6: (0, .5, 1, 1.5, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=int, choices=CUTOFFS, required=True)
    loss = parser.add_mutually_exclusive_group()
    loss.add_argument("--inverse-frequency", action="store_true", help="Weight training by inverse class frequency.")
    loss.add_argument("--sqrt-inverse-frequency", action="store_true", help="Use square-root inverse class weights.")
    loss.add_argument("--focal", nargs="?", type=float, const=1.0, metavar="GAMMA",
                      help="Use multiclass focal loss. Defaults to gamma 1 when no number is supplied.")
    parser.add_argument("--output", type=Path, help="Defaults to results/<classes>-classes.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true", help="Train and score without rendering.")
    mode.add_argument("--plot-only", action="store_true", help="Render the existing results without PyTorch.")
    args = parser.parse_args()
    cutoffs = CUTOFFS[args.classes]
    result_name = f"{args.classes}-classes"
    inverse_frequency_power = 0.0
    if args.inverse_frequency:
        result_name += "-weighted"
        inverse_frequency_power = 1.0
    if args.sqrt_inverse_frequency:
        result_name += "-sqrt-weighted"
        inverse_frequency_power = .5
    if args.focal is not None:
        if not math.isfinite(args.focal) or args.focal <= 0:
            parser.error("--focal requires a finite positive gamma.")
        result_name += "-focal" if args.focal == 1 else f"-focal-gamma{args.focal:g}"
    output = args.output or Path(__file__).resolve().parent / "results" / result_name

    def fixed_cutoffs(training_gains, _six_class_cutoffs):
        return training_gains.new_tensor(cutoffs)

    if not args.plot_only:
        train(output, fixed_cutoffs, upper_inclusive=True, inverse_frequency_power=inverse_frequency_power,
              focal_gamma=args.focal or 0.0)
    if not args.fit_only:
        labels = [f"≤{cutoffs[0]:g}",
                  *(f"({low:g}, {high:g}]" for low, high in zip(cutoffs, cutoffs[1:])),
                  f">{cutoffs[-1]:g}"]
        render(output, labels)


if __name__ == "__main__":
    main()
