import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agents.solver_agent import solve_holdem_spot
from src.utils.card_parser import CardParseError
from src.utils.holdem_state import HoldemStateError
from src.utils.poker_math import PokerMathError
from src.utils.range_parser import RangeParseError
from src.utils.range_presets import get_range_preset_names
from src.utils.strategy_explainer import (
    explain_kuhn_info_set,
    explain_leduc_nashconv,
    explain_holdem_reward,
    explain_action_abstraction,
    summarize_experiment_result,
)
from src.visualization.range_heatmap import generate_range_equity_matrix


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
        st.image(str(path), caption=caption, width="stretch")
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

        The project starts from small imperfect-information games and extends toward a simplified Hold'em solver:

        1. **Kuhn Poker CFR** — custom CFR implementation  
        2. **Leduc Poker CFR** — OpenSpiel-based CFR solver  
        3. **Simplified No-Limit Hold'em** — RLCard + NFSP self-play  
        4. **Interactive Solver** — range equity, hand features, raise EV, heuristic policy, range heatmap  
        """
    )

    st.divider()

    tab_overview, tab_solver, tab_kuhn, tab_leduc, tab_holdem, tab_eval = st.tabs(
        [
            "Overview",
            "Interactive Solver",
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
                    "Average payoff of NFSP agent against RandomAgent.",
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
Simplified Hold'em with RLCard
        ↓
NFSP Self-Play Agent
        ↓
Range-Based Interactive Solver
        ↓
Raise EV + Heuristic Policy + Range Heatmap
        ↓
Streamlit Dashboard
""",
            language="text",
        )

    with tab_solver:
        st.header("Interactive Simplified Hold'em Solver")

        st.markdown(
            """
            This solver accepts a simplified Texas Hold'em spot and returns:

            - Monte Carlo equity estimate versus selected villain range
            - hand features and board texture
            - pot odds and call EV
            - raise EV and all-in EV
            - heuristic mixed strategy
            - range equity heatmap
            - natural language explanation

            This is a **GTO-inspired heuristic solver**, not a full no-limit Texas Hold'em equilibrium solver.
            """
        )

        with st.form("interactive_solver_form"):
            col1, col2 = st.columns(2)

            with col1:
                hero_cards = st.text_input(
                    "Hero cards",
                    value="Ah Kh",
                    help="Use format like: Ah Kh, As Ad, Td 9d",
                )

                board_cards = st.text_input(
                    "Board cards",
                    value="Qs Jd 2c",
                    help="Use 0, 3, 4, or 5 cards. Example: Qs Jd 2c",
                )

                position = st.selectbox(
                    "Position",
                    options=["BTN", "CO", "MP", "UTG", "SB", "BB"],
                    index=0,
                )

                villain_range_mode = st.selectbox(
                    "Villain range mode",
                    options=["Preset", "Custom"],
                    index=0,
                )

                if villain_range_mode == "Preset":
                    preset_names = get_range_preset_names()
                    default_index = (
                        preset_names.index("bb_defend")
                        if "bb_defend" in preset_names
                        else 0
                    )

                    villain_range = st.selectbox(
                        "Villain range preset",
                        options=preset_names,
                        index=default_index,
                    )
                else:
                    villain_range = st.text_area(
                        "Custom villain range",
                        value="AA,KK,QQ,JJ,TT,AKs,AQs,KQs,AKo,AQo",
                        help="Example: AA,KK,QQ,AKs,AQs,AQo,88+,A2s+",
                    )

            with col2:
                pot_size = st.number_input(
                    "Pot size",
                    min_value=0.0,
                    value=100.0,
                    step=10.0,
                )

                facing_bet = st.number_input(
                    "Facing bet / amount to call",
                    min_value=0.0,
                    value=50.0,
                    step=10.0,
                )

                stack_size = st.number_input(
                    "Effective stack",
                    min_value=1.0,
                    value=1000.0,
                    step=50.0,
                )

                num_simulations = st.slider(
                    "Monte Carlo simulations",
                    min_value=100,
                    max_value=20000,
                    value=5000,
                    step=100,
                )

                generate_heatmap = st.checkbox(
                    "Generate range equity heatmap",
                    value=False,
                    help="This is slower because it estimates equity for many starting hands.",
                )

                heatmap_simulations = st.slider(
                    "Heatmap simulations per hand",
                    min_value=25,
                    max_value=500,
                    value=100,
                    step=25,
                )

            submitted = st.form_submit_button("Solve Spot")

        if submitted:
            try:
                with st.spinner("Running range-based solver..."):
                    result = solve_holdem_spot(
                        hero_cards=hero_cards,
                        board_cards=board_cards,
                        position=position,
                        pot_size=pot_size,
                        facing_bet=facing_bet,
                        stack_size=stack_size,
                        villain_range=villain_range,
                        num_simulations=num_simulations,
                        seed=42,
                    )

                st.success("Solver finished.")

                st.subheader("Recommended Action")
                st.metric("Action", result["recommended_action"])

                st.subheader("Key Metrics")

                metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)

                with metric_col1:
                    st.metric("Hero Equity", f"{result['equity']:.2%}")

                with metric_col2:
                    st.metric("Pot Odds", f"{result['pot_odds']:.2%}")

                with metric_col3:
                    st.metric("Call EV", f"{result['call_ev']:.2f}")

                with metric_col4:
                    st.metric("Raise EV", f"{result['raise_ev']:.2f}")

                with metric_col5:
                    st.metric("All-in EV", f"{result['all_in_ev']:.2f}")

                st.subheader("Raise EV Details")

                raise_col1, raise_col2, raise_col3, raise_col4 = st.columns(4)

                with raise_col1:
                    st.metric("Suggested Raise Size", f"{result['raise_size']:.2f}")

                with raise_col2:
                    st.metric(
                        "Estimated Fold Probability",
                        f"{result['estimated_fold_probability']:.2%}",
                    )

                with raise_col3:
                    st.metric(
                        "Pure Bluff BE Fold %",
                        f"{result['raise_break_even_fold_frequency_pure_bluff']:.2%}",
                    )

                with raise_col4:
                    st.metric(
                        "Equity-Adjusted BE Fold %",
                        f"{result['raise_break_even_fold_frequency_with_equity']:.2%}",
                    )

                st.subheader("Hand Features")

                hand_features = result.get("hand_features", {})

                if hand_features:
                    feature_col1, feature_col2, feature_col3, feature_col4 = st.columns(4)

                    with feature_col1:
                        st.metric("Made Hand", hand_features.get("made_hand", "N/A"))

                    with feature_col2:
                        st.metric("Hand Class", hand_features.get("hand_class", "N/A"))

                    with feature_col3:
                        st.metric("Board Texture", hand_features.get("board_texture", "N/A"))

                    with feature_col4:
                        st.metric("Overcards", hand_features.get("overcards_count", 0))

                    draws = hand_features.get("draws", [])

                    if draws:
                        st.write("Draws:", ", ".join(f"`{draw}`" for draw in draws))
                    else:
                        st.write("Draws: `none`")

                    with st.expander("Raw Hand Features"):
                        st.json(hand_features)

                st.subheader("Villain Range")

                range_col1, range_col2 = st.columns(2)

                with range_col1:
                    st.write(f"Selected range: `{result.get('villain_range', villain_range)}`")

                with range_col2:
                    st.write(
                        f"Valid combos after card removal: "
                        f"`{result.get('villain_num_combos', 'N/A')}`"
                    )

                st.subheader("Action Probabilities")

                action_probs = result["action_probabilities"]

                action_df = pd.DataFrame(
                    [
                        {
                            "action": action,
                            "probability": prob,
                            "probability_percent": f"{prob:.2%}",
                        }
                        for action, prob in action_probs.items()
                    ]
                )

                st.dataframe(action_df, width="stretch")
                st.bar_chart(action_df.set_index("action")[["probability"]])

                st.subheader("Equity Breakdown")

                equity_df = pd.DataFrame(
                    [
                        {"metric": "win_rate", "value": result["win_rate"]},
                        {"metric": "tie_rate", "value": result["tie_rate"]},
                        {"metric": "loss_rate", "value": result["loss_rate"]},
                    ]
                )

                st.dataframe(equity_df, width="stretch")
                st.bar_chart(equity_df.set_index("metric")[["value"]])

                if generate_heatmap:
                    st.subheader("Range Equity Heatmap")

                    with st.spinner("Generating range equity heatmap..."):
                        heatmap_df = generate_range_equity_matrix(
                            board_cards=board_cards,
                            villain_range=villain_range,
                            num_simulations_per_hand=heatmap_simulations,
                            seed=42,
                        )

                    st.caption(
                        "Diagonal = pocket pairs, upper triangle = suited hands, lower triangle = offsuit hands."
                    )

                    styled_heatmap = heatmap_df.style.format("{:.1%}").background_gradient(axis=None)

                    st.dataframe(styled_heatmap, width="stretch")

                st.subheader("Parsed State")
                st.json(result["state"])

                st.subheader("Policy Explanation")
                st.info(result["policy_explanation"])

                st.subheader("Full Explanation")
                st.info(result["explanation"])

                with st.expander("Raw Solver Result"):
                    st.json(result)

            except (
                CardParseError,
                HoldemStateError,
                PokerMathError,
                RangeParseError,
                ValueError,
            ) as exc:
                st.error(f"Invalid solver input: {exc}")

            except Exception as exc:
                st.error(f"Unexpected solver error: {exc}")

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
                st.dataframe(df, width="stretch")

                st.subheader("Strategy Explanation")

                selected_info_set = st.selectbox(
                    "Select a Kuhn Poker information set",
                    options=list(kuhn_strategy.keys()),
                )

                if selected_info_set:
                    explanation = explain_kuhn_info_set(
                        selected_info_set,
                        kuhn_strategy[selected_info_set],
                    )

                    st.info(explanation)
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

            st.dataframe(kuhn_df.tail(10), width="stretch")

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

                st.metric("Latest iteration", latest["iteration"])
                st.metric("Latest NashConv", f"{latest['nash_conv']:.6f}")

                st.info(
                    explain_leduc_nashconv(
                        float(latest["nash_conv"])
                    )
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

            st.dataframe(leduc_policy_df, width="stretch")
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

        st.info(explain_action_abstraction())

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
                st.info(explain_holdem_reward(latest_reward))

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
                st.info(summarize_experiment_result(seat0_result))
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
                st.info(summarize_experiment_result(seat1_result))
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