import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = ROOT_DIR / "results"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"

KUHN_STRATEGY_PATH = RESULTS_DIR / "kuhn_avg_strategy.json"
KUHN_CURVE_PATH = RESULTS_DIR / "kuhn_cfr_convergence.png"
KUHN_LOG_PATH = RESULTS_DIR / "kuhn_training_log.json"

LEDUC_LOG_PATH = RESULTS_DIR / "leduc_training_log.json"
LEDUC_POLICY_PATH = RESULTS_DIR / "leduc_avg_policy.json"
LEDUC_CURVE_PATH = RESULTS_DIR / "leduc_nash_conv.png"

HOLDEM_EXP_DIR = EXPERIMENTS_DIR / "simplified_holdem_nfsp"
HOLDEM_LOG_PATH = HOLDEM_EXP_DIR / "simplified_holdem_nfsp_log.csv"
HOLDEM_CURVE_PATH = HOLDEM_EXP_DIR / "simplified_holdem_nfsp_curve.png"
HOLDEM_MODEL_PATH = HOLDEM_EXP_DIR / "nfsp_player0_model.pth"

HOLDEM_RANDOM_BASELINE_PATH = RESULTS_DIR / "simplified_holdem_random_baseline.json"
HOLDEM_EVAL_SEAT0_PATH = RESULTS_DIR / "holdem_eval_vs_random_seat0.json"
HOLDEM_EVAL_SEAT1_PATH = RESULTS_DIR / "holdem_eval_vs_random_seat1.json"


st.set_page_config(
    page_title="Poker GTO Agent Dashboard",
    page_icon="♠️",
    layout="wide",
)


def load_json(path: Path):
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path: Path):
    if not path.exists():
        return None

    return pd.read_csv(path)


def show_missing_file(path: Path, command: str | None = None):
    st.warning(f"Missing file: `{path.relative_to(ROOT_DIR)}`")

    if command:
        st.code(command, language="bash")


def show_image(path: Path, caption: str):
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        show_missing_file(path)


def strategy_json_to_dataframe(strategy_json: dict) -> pd.DataFrame:
    rows = []

    for info_set, action_probs in strategy_json.items():
        row = {"info_set": info_set}

        if isinstance(action_probs, dict):
            for action, prob in action_probs.items():
                row[action] = prob

        rows.append(row)

    return pd.DataFrame(rows)


def leduc_policy_to_dataframe(policy_json: dict, max_rows: int = 100) -> pd.DataFrame:
    rows = []

    for info_state, value in list(policy_json.items())[:max_rows]:
        row = {
            "info_state": info_state,
            "player": value.get("player"),
        }

        action_probs = value.get("action_probabilities", {})

        for action, prob in action_probs.items():
            row[action] = prob

        rows.append(row)

    return pd.DataFrame(rows)


def show_json_metric_card(title: str, value, help_text: str = ""):
    st.metric(label=title, value=value, help=help_text)


def main():
    st.title("♠️ Poker GTO Agent Dashboard")

    st.markdown(
        """
        This dashboard visualizes a GTO-inspired poker AI project.

        The project starts from small imperfect-information poker games and gradually extends toward simplified Texas Hold'em:

        1. **Kuhn Poker CFR** — custom Counterfactual Regret Minimization implementation  
        2. **Leduc Poker CFR** — OpenSpiel-based CFR solver  
        3. **Simplified No-Limit Hold'em** — RLCard environment with NFSP self-play agent  
        """
    )

    st.divider()

    tab_overview, tab_kuhn, tab_leduc, tab_holdem, tab_eval = st.tabs(
        [
            "Overview",
            "Kuhn CFR",
            "Leduc CFR",
            "Simplified Hold'em",
            "Evaluation",
        ]
    )

    with tab_overview:
        st.header("Project Overview")

        col1, col2, col3 = st.columns(3)

        kuhn_strategy = load_json(KUHN_STRATEGY_PATH)
        leduc_log = load_json(LEDUC_LOG_PATH)
        holdem_log = load_csv(HOLDEM_LOG_PATH)

        with col1:
            if kuhn_strategy:
                show_json_metric_card(
                    "Kuhn information sets",
                    len(kuhn_strategy),
                    "Number of learned information states in Kuhn Poker.",
                )
            else:
                show_json_metric_card("Kuhn information sets", "N/A")

        with col2:
            if leduc_log:
                latest_nash_conv = leduc_log[-1]["nash_conv"]
                show_json_metric_card(
                    "Latest Leduc NashConv",
                    f"{latest_nash_conv:.4f}",
                    "Lower NashConv means the policy is closer to Nash equilibrium.",
                )
            else:
                show_json_metric_card("Latest Leduc NashConv", "N/A")

        with col3:
            if holdem_log is not None and len(holdem_log) > 0:
                latest_reward = holdem_log.iloc[-1]["eval_reward_vs_random"]
                show_json_metric_card(
                    "Hold'em reward vs random",
                    f"{latest_reward:.4f}",
                    "Average payoff of the trained NFSP agent against RandomAgent.",
                )
            else:
                show_json_metric_card("Hold'em reward vs random", "N/A")

        st.subheader("Current Project Pipeline")

        st.code(
            """
Kuhn Poker CFR
        ↓
Leduc Poker CFR with OpenSpiel
        ↓
Simplified No-Limit Hold'em with RLCard
        ↓
NFSP Self-Play Agent
        ↓
Evaluation + Streamlit Dashboard
""",
            language="text",
        )

        st.subheader("Recommended Commands")

        st.code(
            """
python -m scripts.train_kuhn_cfr --iterations 50000
python -m scripts.train_leduc_openspiel --iterations 1000 --log_every 20
python -m scripts.run_simplified_holdem_random --num_hands 100
python -m scripts.train_simplified_holdem_nfsp --num_episodes 5000 --evaluate_every 100 --num_eval_games 500
python -m scripts.evaluate_holdem_agent --num_games 1000 --agent_seat 0
python -m scripts.evaluate_holdem_agent --num_games 1000 --agent_seat 1
""",
            language="bash",
        )

    with tab_kuhn:
        st.header("Kuhn Poker CFR")

        st.markdown(
            """
            **Kuhn Poker** is a small imperfect-information poker game with three cards: J, Q, and K.

            This stage verifies the core CFR algorithm:
            - information states
            - regret matching
            - average strategy
            - convergence toward theoretical game value
            """
        )

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Convergence Curve")
            show_image(KUHN_CURVE_PATH, "Kuhn Poker CFR convergence")

        with col2:
            st.subheader("Average Strategy")

            kuhn_strategy = load_json(KUHN_STRATEGY_PATH)

            if kuhn_strategy:
                df = strategy_json_to_dataframe(kuhn_strategy)
                st.dataframe(df, use_container_width=True)
            else:
                show_missing_file(
                    KUHN_STRATEGY_PATH,
                    "python -m scripts.train_kuhn_cfr --iterations 50000",
                )

        kuhn_log = load_json(KUHN_LOG_PATH)

        if kuhn_log:
            st.subheader("Training Log")

            kuhn_df = pd.DataFrame(kuhn_log)

            st.line_chart(
                kuhn_df,
                x="iteration",
                y="avg_game_value_player0",
            )

            st.dataframe(kuhn_df.tail(10), use_container_width=True)

    with tab_leduc:
        st.header("Leduc Poker CFR with OpenSpiel")

        st.markdown(
            """
            **Leduc Poker** is a larger imperfect-information poker game with private cards, public cards, and multiple betting rounds.

            This stage connects the project to **OpenSpiel** and tracks **NashConv** during CFR training.

            Lower NashConv generally means the average policy is closer to Nash equilibrium.
            """
        )

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("NashConv Curve")
            show_image(LEDUC_CURVE_PATH, "Leduc Poker CFR NashConv")

        with col2:
            st.subheader("Latest Metrics")

            leduc_log = load_json(LEDUC_LOG_PATH)

            if leduc_log:
                latest = leduc_log[-1]

                st.metric(
                    "Latest iteration",
                    latest["iteration"],
                )

                st.metric(
                    "Latest NashConv",
                    f"{latest['nash_conv']:.6f}",
                )

                leduc_df = pd.DataFrame(leduc_log)

                st.line_chart(
                    leduc_df,
                    x="iteration",
                    y="nash_conv",
                )
            else:
                show_missing_file(
                    LEDUC_LOG_PATH,
                    "python -m scripts.train_leduc_openspiel --iterations 1000 --log_every 20",
                )

        st.subheader("Average Policy Sample")

        leduc_policy = load_json(LEDUC_POLICY_PATH)

        if leduc_policy:
            max_rows = st.slider(
                "Number of policy rows to display",
                min_value=10,
                max_value=min(300, len(leduc_policy)),
                value=min(50, len(leduc_policy)),
                step=10,
            )

            leduc_policy_df = leduc_policy_to_dataframe(
                leduc_policy,
                max_rows=max_rows,
            )

            st.dataframe(leduc_policy_df, use_container_width=True)
        else:
            show_missing_file(
                LEDUC_POLICY_PATH,
                "python -m scripts.train_leduc_openspiel --iterations 1000 --log_every 20",
            )

    with tab_holdem:
        st.header("Simplified No-Limit Texas Hold'em")

        st.markdown(
            """
            This stage uses RLCard's two-player no-limit Hold'em environment.

            The environment applies action abstraction. In your local RLCard version, the action space is:

            - `fold`
            - `check_call`
            - `raise_half_pot`
            - `raise_pot`
            - `all_in`

            The agent is trained with NFSP self-play and evaluated against a random baseline.
            """
        )

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("NFSP Training Curve")
            show_image(HOLDEM_CURVE_PATH, "Simplified Hold'em NFSP training curve")

        with col2:
            st.subheader("Training Status")

            if HOLDEM_MODEL_PATH.exists():
                st.success(f"Model found: `{HOLDEM_MODEL_PATH.relative_to(ROOT_DIR)}`")
            else:
                show_missing_file(
                    HOLDEM_MODEL_PATH,
                    "python -m scripts.train_simplified_holdem_nfsp --num_episodes 5000 --evaluate_every 100 --num_eval_games 500",
                )

            holdem_log = load_csv(HOLDEM_LOG_PATH)

            if holdem_log is not None and len(holdem_log) > 0:
                latest_episode = int(holdem_log.iloc[-1]["episode"])
                latest_reward = float(holdem_log.iloc[-1]["eval_reward_vs_random"])

                st.metric("Latest episode", latest_episode)
                st.metric("Latest reward vs random", f"{latest_reward:.6f}")

                st.line_chart(
                    holdem_log,
                    x="episode",
                    y="eval_reward_vs_random",
                )
            else:
                show_missing_file(
                    HOLDEM_LOG_PATH,
                    "python -m scripts.train_simplified_holdem_nfsp --num_episodes 5000 --evaluate_every 100 --num_eval_games 500",
                )

        st.subheader("Random Baseline")

        random_baseline = load_json(HOLDEM_RANDOM_BASELINE_PATH)

        if random_baseline:
            st.json(random_baseline)
        else:
            show_missing_file(
                HOLDEM_RANDOM_BASELINE_PATH,
                "python -m scripts.run_simplified_holdem_random --num_hands 100",
            )

    with tab_eval:
        st.header("Hold'em Agent Evaluation")

        st.markdown(
            """
            This section shows offline evaluation results.

            The trained NFSP agent is loaded from disk and evaluated against `RandomAgent`.
            Evaluation is run for both player seats because position matters in poker.
            """
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Seat 0 Evaluation")

            seat0_result = load_json(HOLDEM_EVAL_SEAT0_PATH)

            if seat0_result:
                st.metric(
                    "Trained agent average payoff",
                    f"{seat0_result['trained_agent_avg_payoff']:.6f}",
                )
                st.json(seat0_result)
            else:
                show_missing_file(
                    HOLDEM_EVAL_SEAT0_PATH,
                    "python -m scripts.evaluate_holdem_agent --num_games 1000 --agent_seat 0",
                )

        with col2:
            st.subheader("Seat 1 Evaluation")

            seat1_result = load_json(HOLDEM_EVAL_SEAT1_PATH)

            if seat1_result:
                st.metric(
                    "Trained agent average payoff",
                    f"{seat1_result['trained_agent_avg_payoff']:.6f}",
                )
                st.json(seat1_result)
            else:
                show_missing_file(
                    HOLDEM_EVAL_SEAT1_PATH,
                    "python -m scripts.evaluate_holdem_agent --num_games 1000 --agent_seat 1",
                )

        st.subheader("Interpretation")

        st.info(
            """
            A positive average payoff against RandomAgent means the trained agent is outperforming a random baseline.
            This does not prove full GTO optimality, but it provides an empirical benchmark for the simplified Hold'em agent.
            """
        )


if __name__ == "__main__":
    main()