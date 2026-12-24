# Part 1: Tabular Q-Learning — Single Agent Grid World

A from-scratch implementation of **Tabular Q-Learning** in a parameterised $n \times n$ grid world (default $5 \times 5$) using only **Python stdlib, NumPy, and Matplotlib** (no RL libraries).

---

## 1. Visual Walkthrough & Takeaways

Based on the three reference walkthrough images:
1. **Grid Setup (`phase1-01-grid-setup.png`)**: Models an $n \times n$ grid environment with a rover/agent, start state, goal (`+100`), and reward/penalty mechanics. In our task, **A** (pickup) varies each episode, **B** (drop-off) is fixed at $(n, n)$ (0-indexed `(n-1, n-1)`), and pickup/drop-off happen automatically upon stepping onto the cell.
2. **Q-Table Learning Progress (`phase1-02-qtable-learning.png`)**: Compares Q-table / state-value heatmaps across training stages (e.g., Episode 1 vs. Episode 100 vs. Final), showing how reward values propagate outward from goal states over episodes.
3. **Trained Agent — Greedy Policy (`phase1-03-trained-path.png`)**: Visualises the learned greedy policy ($\arg\max_a Q(s, a)$) with directional arrows (including diagonals for 8-way movement) and the resulting optimal path from start to goal.

---

## 2. Project Implementation Plan

### Step 1: Environment Design (`GridWorld` Class)
- **Parameterisation**: Configurable `grid_size` ($n$, default `5`) and `target_b` (default `(n-1, n-1)`).
- **State / Observation**: `(agent_row, agent_col, a_row, a_col, has_item)`
  - For $5 \times 5$: $25 \times 25 \times 2 = 1{,}250$ discrete states.
- **Action Space (8 Actions)**:
  - 4 cardinal moves: Up `(-1, 0)`, Down `(1, 0)`, Left `(0, -1)`, Right `(0, 1)`
  - 4 diagonal moves: Up-Left `(-1, -1)`, Up-Right `(-1, 1)`, Down-Left `(1, -1)`, Down-Right `(1, 1)`
- **Boundary Handling**: Moves that hit a wall keep the agent in its current cell (with step/wall penalty).
- **Episode Reset**: Random `start` position and random `A` position (ensuring `A != B` or handling edge cases cleanly); `has_item = False`.
- **Automatic Pickup & Drop-off**:
  - Stepping onto `A` when `has_item == False` sets `has_item = True` automatically.
  - Stepping onto `B` when `has_item == True` completes the episode (`done = True`).
- **Visualization Hooks**: Store/return grid state and trajectory history for plotting.

### Step 2: Reward Structure Design
Design a reward function that encourages the shortest path without reward-hacking loops:
- **Step penalty**: `-1.0` per step (encourages minimal steps).
- **Invalid/wall-bump penalty** *(optional)*: `-2.0` if the agent attempts to move outside the grid (accelerates boundary learning).
- **Pickup reward at A** *(only once, when transitioning `has_item: False -> True`)*: `+20.0` (provides intermediate dense signal so the agent learns to seek `A` before `B`).
- **Delivery reward at B** *(when `has_item == True`)*: `+100.0` (terminal goal reward).

> **Why this works**: On a $5 \times 5$ grid with 8-way (Chebyshev) movement, the maximum distance between any two cells is $4$ steps. Thus, Start $\to$ A takes $\le 4$ steps and A $\to$ B takes $\le 4$ steps, making the optimal total path $\le 8$ steps—comfortably within the $\le 10$ steps full-marks requirement.

### Step 3: Tabular Q-Learning Agent (From Scratch)
- **Q-Table**: NumPy array of shape `(n, n, n, n, 2, 8)` initialized to `0.0` (or flattened `(num_states, 8)`).
- **Update Rule (Bellman Optimality)**:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') \cdot (1 - \text{done}) - Q(s, a) \right]$$
- **Exploration Strategy**: $\epsilon$-greedy policy with exponential or linear decay (e.g., $\epsilon_{\text{start}} = 1.0 \to \epsilon_{\text{min}} = 0.01$).
- **Hyperparameters to Tune**:
  - Episodes: `< 20,000` (target ~`10,000–15,000` episodes).
  - Learning rate $\alpha \approx 0.1 - 0.2$.
  - Discount factor $\gamma \approx 0.95 - 0.99$.
  - Max steps per episode cap during training (e.g., `50` steps) to prevent infinite wandering early in training.

### Step 4: Training & Snapshot Logging
- Track per-episode metrics:
  - Total reward
  - Steps taken
  - Success flag (`delivered == True`)
- Save Q-table snapshots at key checkpoints (e.g., Episode `1`, `500`, `2000`, `final`) to reproduce the Q-table learning progress heatmap.

### Step 5: Evaluation & Testing Procedure
- Run **deterministic greedy evaluation** ($\epsilon = 0$, no Q-table updates):
  - **Exhaustive / Systematic Test**: Evaluate across all valid `(start, A)` pairs on the $5 \times 5$ grid (or a large fixed seed test suite) with a max-step threshold of `10`.
  - **Metrics to Report**:
    - Overall Success Rate (Target: **100%**)
    - Percentage of scenarios solved in $\le 10$ steps (Target: **100%**)
    - Mean, median, and max steps vs. theoretical optimal Chebyshev lower bound
    - Breakdown of success rate grouped by `A` location (proving independence of `A`'s position).

### Step 6: Visualizations (Matplotlib Only)
1. **Training Curves**: Rolling average of episode reward, steps per episode, and success rate over training episodes.
2. **Q-Table Learning Progress**: Side-by-side value heatmaps ($\max_a Q(s, a)$) at early, mid, and final episodes for both `has_item=False` and `has_item=True` (similar to `phase1-02-qtable-learning.png`).
3. **Greedy Policy & Sample Trajectories**: 8-directional arrow grid showing the learned policy for a fixed `A` (Phase 1: seeking `A`, Phase 2: seeking `B`) overlaid with the agent's path (similar to `phase1-03-trained-path.png`).
4. **Per-`A` Performance Heatmap**: $5 \times 5$ grid showing average steps or 100% pass rate for every possible location of `A`.

### Step 7: Notebook Documentation & AI Declaration
- Structure the Jupyter Notebook (`.ipynb`) cleanly with Markdown explanations before each code block:
  - Problem formulation & MDP definition (States, Actions, Transitions, Rewards).
  - Line-by-line readable, well-commented code (interview-ready).
  - Results analysis & hyperparameter discussion.
  - **Generative AI Declaration**: Explicitly document where and how AI was used, confirming full understanding of all implemented code.

---

## 3. Target Deliverables Checklist
- [x] Jupyter Notebook (`part1_single_agent_q_learning.ipynb`) using only Python stdlib, NumPy, and Matplotlib
- [x] Parameterised $n \times n$ `GridWorld` environment (tested at $5 \times 5$)
- [x] Documented reward function & tabular Q-learning loop ($< 20{,}000$ episodes)
- [x] Evaluation suite proving **100% success in $\le 10$ steps** regardless of `A`'s location
- [x] Visualizations: learning curves, Q-table progress heatmaps, greedy policy arrows & trajectories
- [x] Generative AI usage declaration

---

## 4. Verified Results (`part1_single_agent_q_learning.ipynb`)
- **Training Episodes**: `15,000` (`0.67s` runtime)
- **Exhaustive Evaluation (`600` scenarios = 25 starts $\times$ 24 `A` locations)**:
  - **Overall Success Rate**: `600/600 (100.00%)`
  - **Solved in $\le 10$ steps**: `600/600 (100.00%)`
  - **Exact Optimal Path**: `501/600 (83.50%)`
  - **Mean / Max Steps**: `5.33 / 9` (well within the $\le 10$-step full-marks requirement)
