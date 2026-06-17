import argparse
import os

import matplotlib.pyplot as plt

from src.solvers.leduc_cfr import LeducOpenSpielCFRTrainer


def plot_nash_conv(training_log, out_dir: str) -> None:
    iterations = [x["iteration"] for x in training_log]
    nash_conv = [x["nash_conv"] for x in training_log]

    plt.figure(figsize=(8, 5))
    plt.plot(iterations, nash_conv, label="NashConv")
    plt.xlabel("CFR Iterations")
    plt.ylabel("NashConv")
    plt.title("Leduc Poker CFR Training with OpenSpiel")
    plt.legend()
    plt.grid(True, alpha=0.3)

    path = os.path.join(out_dir, "leduc_nash_conv.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument(
        "--max_export_states",
        type=int,
        default=200,
        help="Number of information states to export. Use -1 to export all.",
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    trainer = LeducOpenSpielCFRTrainer(game_name="leduc_poker")

    print("Training CFR on OpenSpiel Leduc Poker...")
    print(f"Iterations: {args.iterations}")
    print(f"Log every: {args.log_every}")

    trainer.train(
        iterations=args.iterations,
        log_every=args.log_every,
    )

    log_path = os.path.join(args.out_dir, "leduc_training_log.json")
    trainer.save_training_log_json(log_path)

    if args.max_export_states == -1:
        max_states = None
    else:
        max_states = args.max_export_states

    policy_path = os.path.join(args.out_dir, "leduc_avg_policy.json")
    trainer.save_policy_json(
        path=policy_path,
        max_states=max_states,
    )

    plot_nash_conv(trainer.training_log, args.out_dir)

    print("\nTraining finished.")
    print(f"Saved training log to: {log_path}")
    print(f"Saved average policy to: {policy_path}")
    print("\nExpected output files:")
    print("- results/leduc_training_log.json")
    print("- results/leduc_avg_policy.json")
    print("- results/leduc_nash_conv.png")


if __name__ == "__main__":
    main()