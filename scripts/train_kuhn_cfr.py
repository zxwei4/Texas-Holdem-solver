import argparse
import json
import os

import matplotlib.pyplot as plt

from src.solvers.kuhn_cfr import KuhnCFRTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=50000)
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    trainer = KuhnCFRTrainer()

    log_every = max(1, args.iterations // 200)

    print("Training Kuhn Poker CFR...")
    avg_game_value = trainer.train(
        iterations=args.iterations,
        log_every=log_every,
    )

    print("\nTraining finished.")
    print(f"Average game value for Player 0: {avg_game_value:.6f}")
    print("The theoretical value is close to -1/18 = -0.055556 for Player 0.")

    strategy_path = os.path.join(args.out_dir, "kuhn_avg_strategy.json")
    trainer.save_strategy(strategy_path)

    log_path = os.path.join(args.out_dir, "kuhn_training_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(trainer.training_log, f, indent=2)

    print(f"\nSaved average strategy to: {strategy_path}")
    print(f"Saved training log to: {log_path}")

    print("\nAverage strategy:")
    strategy_table = trainer.get_average_strategy_table()

    for info_set, strategy in strategy_table.items():
        print(f"{info_set}: {strategy}")

    plot_training_curve(trainer.training_log, args.out_dir)


def plot_training_curve(training_log, out_dir):
    iterations = [x["iteration"] for x in training_log]
    values = [x["avg_game_value_player0"] for x in training_log]

    plt.figure(figsize=(8, 5))
    plt.plot(iterations, values, label="CFR average game value")
    plt.axhline(y=-1 / 18, linestyle="--", label="Theoretical value: -1/18")
    plt.xlabel("Iterations")
    plt.ylabel("Average game value for Player 0")
    plt.title("Kuhn Poker CFR Convergence")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plot_path = os.path.join(out_dir, "kuhn_cfr_convergence.png")
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved convergence plot to: {plot_path}")


if __name__ == "__main__":
    main()