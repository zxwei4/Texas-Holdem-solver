# Poker GTO Agent

这是一个我从零开始搭建的扑克 AI / Solver 项目。项目目标不是直接做一个完整商业级 No-Limit Texas Hold'em GTO Solver，而是按照循序渐进的方式，把不完全信息博弈里的核心方法一步步实现出来：

从小规模扑克游戏里的 CFR，到 OpenSpiel 里的 Leduc Poker，再到 RLCard 的简化 No-Limit Hold'em，最后做成一个可以交互使用的 Streamlit Solver。

目前这个项目更准确的定位是：

> 一个 GTO-inspired 的扑克 AI 研究项目，用 CFR、自博弈强化学习、范围 equity、pot odds、raise EV 和启发式策略规则，搭建一个简化版 Texas Hold'em Solver。

---

## 1. 项目为什么这么做

一开始我并没有直接去实现完整的德州扑克 GTO。原因很简单：完整 No-Limit Texas Hold'em 的状态空间非常大，如果一开始就从完整游戏树和真实下注空间入手，项目很容易变成只会调用现成库，或者写到一半就不可控。

所以这个项目采用了一个更稳的路线：

```text
Kuhn Poker CFR
        ↓
Leduc Poker CFR
        ↓
Simplified No-Limit Hold'em
        ↓
NFSP Self-Play Agent
        ↓
Range-Based Interactive Solver
        ↓
Raise EV / Hand Features / Range Heatmap
```

这样做的好处是，每一步都有明确的目标：

* Kuhn Poker 用来验证 CFR 的基本逻辑；
* Leduc Poker 用来接入 OpenSpiel，并观察 NashConv 收敛；
* RLCard Hold'em 用来搭建更接近真实扑克的环境；
* NFSP 用来做自博弈训练；
* Interactive Solver 用来把训练、equity、pot odds、range 和策略解释整合成一个可展示的工具。

---

## 2. 当前项目实现了什么

目前项目主要包含六个部分。

### 2.1 Kuhn Poker CFR

第一阶段实现了一个自定义的 Kuhn Poker CFR Solver。

Kuhn Poker 是一个很小的不完全信息扑克游戏，只有三张牌：J、Q、K。虽然游戏很小，但它包含了扑克 AI 里很关键的几个概念：

* private information
* information set
* regret matching
* average strategy
* Nash equilibrium approximation

这个模块的作用主要是验证 CFR 的核心算法，而不是追求复杂度。

运行方式：

```bash
python -m scripts.train_kuhn_cfr --iterations 50000
```

输出结果包括：

```text
results/kuhn_avg_strategy.json
results/kuhn_training_log.json
results/kuhn_cfr_convergence.png
```

在 Streamlit Dashboard 中可以查看：

* CFR 收敛曲线
* 每个 information set 的平均策略
* 对策略的自然语言解释

---

### 2.2 Leduc Poker CFR with OpenSpiel

第二阶段使用 OpenSpiel 实现 Leduc Poker 的 CFR 训练。

Leduc Poker 比 Kuhn Poker 更复杂，有 private card、public card 和多轮 betting，因此更适合用来观察 CFR 在更大不完全信息博弈中的表现。

运行方式：

```bash
python -m scripts.train_leduc_openspiel --iterations 1000 --log_every 20
```

输出结果包括：

```text
results/leduc_training_log.json
results/leduc_avg_policy.json
results/leduc_nash_conv.png
```

Dashboard 中会展示：

* NashConv 变化曲线
* 最新的 NashConv
* 平均策略样本

这里的重点不是把 Leduc 做成产品级 solver，而是通过 OpenSpiel 连接到标准博弈 AI 工具，并验证策略收敛过程。

---

### 2.3 Simplified No-Limit Hold'em with RLCard

第三阶段接入 RLCard 的 two-player no-limit Hold'em 环境。

本地 RLCard 环境的动作空间经过抽象，大致包括：

```text
fold
check_call
raise_half_pot
raise_pot
all_in
```

这个阶段主要做了三件事：

1. 封装 RLCard Hold'em 环境；
2. 运行 random baseline；
3. 使用 NFSP 进行 self-play 训练。

运行 random baseline：

```bash
python -m scripts.run_simplified_holdem_random --num_hands 100
```

训练 NFSP agent：

```bash
python -m scripts.train_simplified_holdem_nfsp --num_episodes 5000 --evaluate_every 100 --num_eval_games 500
```

评估训练好的 agent：

```bash
python -m scripts.evaluate_holdem_agent --num_games 1000 --agent_seat 0
python -m scripts.evaluate_holdem_agent --num_games 1000 --agent_seat 1
```

这一部分主要用于把项目从小型 toy poker game 过渡到更接近 Texas Hold'em 的环境。

---

## 3. Interactive Solver

后面我把项目重点转向了一个可交互的简化 Solver。

这个 Solver 目前支持用户输入：

```text
Hero cards
Board cards
Position
Pot size
Facing bet
Effective stack
Villain range
Monte Carlo simulations
```

然后输出：

```text
Hero equity
Pot odds
Call EV
Raise EV
All-in EV
Hand features
Action probabilities
Recommended action
Natural language explanation
Range equity heatmap
```

这个模块是目前项目展示性最强的部分。

---

## 4. Solver 的改进过程

这个 Solver 不是一次写完的，而是逐步从一个简单 equity calculator 改出来的。

### 4.1 第一版：Hero vs Random Opponent

最早的版本只做了一件事：

```text
Hero hand + board
        ↓
Monte Carlo simulation
        ↓
Hero equity vs random opponent
```

这可以算 equity，但问题很明显：

现实中的对手不可能拿任意两张牌进入某个局面。比如 UTG open range、BTN open range、BB defend range 都不一样。如果只和 random hand 比，solver 的判断会偏离真实扑克场景。

所以第一版只能算是一个 equity demo，还不能算真正的 solver。

---

### 4.2 第二版：Villain Range 模块

之后加入了 villain range parser，让 Solver 可以从 “Hero vs random hand” 升级成：

```text
Hero vs selected villain range
```

支持的范围写法包括：

```text
AA
AKs
AKo
AK
88+
A2s+
AJo+
AA,KK,QQ,AKs,AQo
A5s-A2s
```

同时加入了一些常用 preset：

```text
random
tight
loose
btn_open
bb_defend
three_bet
value
```

相关文件：

```text
src/utils/range_parser.py
src/utils/range_presets.py
src/utils/equity_vs_range.py
```

这个改动是 Solver 质量提升最大的一步，因为它让 equity 计算开始考虑对手的真实范围，而不是默认所有手牌等概率。

例如：

```text
Hero: Ah Kh
Board: Qs Jd 2c
Villain range: bb_defend
```

Solver 会先移除 Hero 和 board 的 dead cards，再从 villain range 中抽样合法 combo，最后估算 Hero 在当前局面下的 equity。

---

### 4.3 第三版：Hand Features / Board Texture

只看 equity 还不够。扑克里很多决策不仅取决于 equity，还取决于这手牌的结构。

比如：

```text
Hero: Ah Kh
Board: Qs Jd 2c
```

如果只看 equity，Solver 只能给一个数字。但实际分析时，我们还会关心：

```text
two overcards
gutshot straight draw
backdoor flush draw
dynamic board
```

所以项目加入了 hand feature 模块。

相关文件：

```text
src/utils/hand_features.py
```

目前可以识别：

```text
made hand:
high_card
one_pair
top_pair
middle_pair
bottom_pair
overpair
two_pair
set
trips
straight
flush
full_house

draws:
flush_draw
backdoor_flush_draw
open_ended_straight_draw
gutshot_straight_draw
two_overcards
one_overcard

board texture:
dry
paired
dynamic
wet
wet_paired
```

这个模块让 Solver 的解释更像人类扑克分析，而不只是输出一个概率。

---

### 4.4 第四版：Pot Odds 和 Call EV

之后加入了 pot odds 和 call EV。

核心公式比较直接：

```text
required equity = amount_to_call / (pot_size + amount_to_call)
```

```text
EV(call) = equity * (pot_size + amount_to_call) - amount_to_call
```

如果 Hero equity 高于 pot odds，那么 call 至少在简化模型下是盈利的。

相关文件：

```text
src/utils/poker_math.py
```

Dashboard 里会显示：

```text
Hero Equity
Pot Odds
Call EV
Equity Edge
```

这一步让 Solver 从单纯 “算胜率” 变成了 “判断 call 是否合理”。

---

### 4.5 第五版：Raise EV

只判断 call 还是不够，因为 poker decision 里 raise 和 all-in 也很重要。

因此后面加入了简化版 Raise EV 模型。

相关文件：

```text
src/utils/raise_ev.py
```

简化公式：

```text
EV(raise)
= fold_probability * current_pot
+ (1 - fold_probability) * showdown_EV_when_called
```

其中：

```text
showdown_EV_when_called
= equity * showdown_pot_when_called - raise_size
```

这个模型不是完整 GTO 的 raise tree，但它可以回答一个很实用的问题：

> 如果我 raise，对手需要 fold 多少，我这个 raise 才不亏？

Dashboard 中会展示：

```text
Suggested Raise Size
Estimated Fold Probability
Raise EV
Pure Bluff Break-even Fold %
Equity-adjusted Break-even Fold %
All-in EV
```

这让 Solver 不再只会说 call 或 fold，而是开始考虑 aggression 和 fold equity。

---

### 4.6 第六版：Heuristic Policy Upgrade

在早期版本里，action probabilities 主要由 equity 和 pot odds 决定，逻辑比较粗。

后面我把策略层单独拆出来，做成：

```text
src/agents/heuristic_policy.py
```

现在 action strategy 会综合考虑：

```text
equity
pot odds
call EV
raise EV
all-in EV
position
hand class
draws
board texture
stack-to-pot ratio
facing bet
```

例如：

* BTN / CO 会稍微更 aggressive；
* SB / BB 会更偏 check-call；
* strong made hand 会提高 raise_pot 权重；
* strong draw 会提高 call 和 semi-bluff raise 权重；
* short stack 且 equity 高时会提高 all-in 权重；
* equity 明显低于 pot odds 时会提高 fold 权重。

最终输出一个简化 mixed strategy：

```text
fold: 5%
check_call: 55%
raise_pot: 32%
all_in: 8%
```

这一步让 Solver 更像一个策略引擎，而不是一个固定公式计算器。

---

### 4.7 第七版：Range Equity Heatmap

最后加入了 range heatmap，用来展示当前 board 和 villain range 下，不同起手牌的大致 equity。

相关文件：

```text
src/visualization/range_heatmap.py
```

Heatmap 是一个 13x13 的起手牌矩阵：

```text
Diagonal: pocket pairs
Upper triangle: suited hands
Lower triangle: offsuit hands
```

比如：

```text
AA  AKs AQs ...
AKo KK  KQs ...
AQo KQo QQ ...
```

在 Streamlit 中可以勾选：

```text
Generate range equity heatmap
```

然后 Solver 会对每个代表性起手牌估算 equity，并展示成矩阵。

这个功能主要用于可视化：它可以直观看出在当前 board texture 下，哪些手牌表现更好，哪些手牌更边缘。

---

## 5. 项目结构

当前项目结构大致如下：

```text
poker-gto-agent/
├── app.py
├── README.md
├── requirements.txt
├── pyproject.toml
├── scripts/
│   ├── train_kuhn_cfr.py
│   ├── train_leduc_openspiel.py
│   ├── run_simplified_holdem_random.py
│   ├── train_simplified_holdem_nfsp.py
│   └── evaluate_holdem_agent.py
├── src/
│   ├── agents/
│   │   ├── solver_agent.py
│   │   └── heuristic_policy.py
│   ├── envs/
│   │   └── holdem_env.py
│   ├── solvers/
│   │   ├── kuhn_cfr.py
│   │   └── leduc_cfr.py
│   ├── utils/
│   │   ├── card_parser.py
│   │   ├── equity_calculator.py
│   │   ├── equity_vs_range.py
│   │   ├── hand_features.py
│   │   ├── holdem_state.py
│   │   ├── poker_math.py
│   │   ├── raise_ev.py
│   │   ├── range_parser.py
│   │   ├── range_presets.py
│   │   └── strategy_explainer.py
│   └── visualization/
│       └── range_heatmap.py
├── tests/
├── results/
├── experiments/
└── notebooks/
```

---

## 6. 安装方式

建议使用虚拟环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果还没有 `requirements.txt`，可以先安装主要依赖：

```bash
pip install numpy pandas matplotlib pytest streamlit torch rlcard open_spiel
```

---

## 7. 运行测试

项目里大部分模块都配了基础测试。

运行全部测试：

```bash
python -m pytest
```

单独测试 Solver 相关模块：

```bash
python -m pytest tests/test_solver_agent.py
python -m pytest tests/test_range_parser.py
python -m pytest tests/test_equity_vs_range.py
python -m pytest tests/test_hand_features.py
```

建议始终从项目根目录运行测试，不要直接点击 VS Code 的 “Run Python File”，否则可能会遇到 `ModuleNotFoundError: No module named 'src'`。

---

## 8. 运行 Dashboard

启动 Streamlit：

```bash
streamlit run app.py
```

Dashboard 包含几个页面：

```text
Overview
Interactive Solver
Kuhn CFR
Leduc CFR
Simplified Hold'em
Evaluation
```

其中 `Interactive Solver` 是当前主要展示页面。

可以尝试输入：

```text
Hero cards: Ah Kh
Board cards: Qs Jd 2c
Position: BTN
Villain range preset: bb_defend
Pot size: 100
Facing bet: 50
Effective stack: 1000
```

Solver 会输出：

```text
Recommended Action
Hero Equity
Pot Odds
Call EV
Raise EV
All-in EV
Hand Features
Action Probabilities
Equity Breakdown
Range Heatmap
Explanation
```

---

## 9. 训练和实验命令

### Kuhn Poker CFR

```bash
python -m scripts.train_kuhn_cfr --iterations 50000
```

### Leduc Poker CFR

```bash
python -m scripts.train_leduc_openspiel --iterations 1000 --log_every 20
```

### RLCard Random Baseline

```bash
python -m scripts.run_simplified_holdem_random --num_hands 100
```

### NFSP Self-Play Training

```bash
python -m scripts.train_simplified_holdem_nfsp --num_episodes 5000 --evaluate_every 100 --num_eval_games 500
```

### Evaluate NFSP Agent

```bash
python -m scripts.evaluate_holdem_agent --num_games 1000 --agent_seat 0
python -m scripts.evaluate_holdem_agent --num_games 1000 --agent_seat 1
```

---

## 10. 当前 Solver 的一个例子

输入：

```text
Hero cards: Ah Kh
Board cards: Qs Jd 2c
Position: BTN
Villain range: bb_defend
Pot size: 100
Facing bet: 50
Stack size: 1000
```

Solver 会做这些事情：

1. 解析 Hero 手牌和 board；
2. 根据 villain range 生成所有合法对手 combo；
3. 移除 dead cards；
4. Monte Carlo 估算 Hero equity；
5. 分析 hand features；
6. 计算 pot odds 和 call EV；
7. 估算 raise EV 和 all-in EV；
8. 根据 heuristic policy 输出 action probabilities；
9. 生成解释文本；
10. 可选生成 range equity heatmap。

输出大致类似：

```text
Hero equity vs villain range: 45%
Pot odds: 33%
Call EV: positive
Made hand: high_card
Draws: gutshot_straight_draw, two_overcards
Board texture: dynamic
Recommended action: check_call
```

实际数值会因为 Monte Carlo simulation 的随机抽样略有浮动。

---

## 11. 这个项目目前的边界

这个项目并不声称已经解决完整的 No-Limit Texas Hold'em GTO。

目前的限制包括：

* betting tree 是简化的；
* raise EV 使用的是启发式模型；
* fold probability 是估算值，不是从真实对手模型学习出来的；
* range heatmap 每个 hand label 只取代表性 combo；
* NFSP agent 和手动输入的 Solver 还没有完全整合成统一策略；
* 没有实现完整 subgame solving；
* 没有处理多人桌、复杂 bet sizing、ICM、rake 等真实牌局因素。

所以更准确的说法是：

> 这是一个 GTO-inspired poker solver prototype，而不是完整商业 GTO solver。

---

## 12. 后续可以继续改进的方向

接下来可以继续做的方向包括：

### 12.1 Subgame CFR Solver

在用户输入 board、pot、stack、hero range、villain range 后，动态构建一个简化 betting tree，然后用 CFR / MCCFR 在当前局面上迭代。

这会让项目更接近真正的 GTO solver。

### 12.2 Opponent Modeling

目前 villain range 是手动选择的。后续可以根据历史 hand records 自动估计对手 range 和 fold probability。

### 12.3 更细的 Bet Sizing

目前动作主要是：

```text
fold
check_call
raise_pot
all_in
```

后续可以加入：

```text
bet_33%
bet_50%
bet_75%
bet_125%
```

这样策略输出会更接近真实 poker solver。

### 12.4 更准确的 Range Heatmap

目前 heatmap 为了速度，每个起手牌类型使用代表性 combo。后续可以对每个 hand label 下的所有 combo 求平均 equity。

### 12.5 将 NFSP Agent 接入 Solver

目前 NFSP agent 的训练和 Interactive Solver 是相对独立的。后续可以尝试把训练好的 NFSP policy 作为一个参考策略，和 heuristic solver 的结果进行对比。

---

## 13. 技术栈

项目主要使用：

```text
Python
NumPy
Pandas
Matplotlib
PyTorch
RLCard
OpenSpiel
Streamlit
Pytest
```

主要涉及的方法：

```text
Counterfactual Regret Minimization
NashConv
Neural Fictitious Self-Play
Monte Carlo Equity Estimation
Range Parsing
Pot Odds / EV Calculation
Heuristic Strategy Policy
Poker Hand Feature Extraction
```

---


## 14. 总结

这个项目一开始只是想验证 CFR，后来逐步扩展成了一个完整的 GTO-inspired poker AI prototype。

目前它已经包括：

```text
CFR training
OpenSpiel integration
RLCard Hold'em environment
NFSP self-play
range-based equity
hand feature extraction
pot odds
call EV
raise EV
heuristic mixed strategy
range equity heatmap
Streamlit dashboard
```

它还不是一个真正意义上的完整 GTO Solver，但已经覆盖了不完全信息博弈、扑克策略近似、强化学习实验和交互式 solver 展示这些核心部分。

我后续的目标是继续把它往 subgame solving 和 opponent modeling 方向推进。
