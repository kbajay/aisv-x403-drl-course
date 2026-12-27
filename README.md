# AISV.X403 — Deep Reinforcement Learning

**UCSC Silicon Valley Extension** | **Instructor:** Ajay Baranwal | **3.0 Quarter Units (10 Live-Online Sessions)**

Hands-on Google Colab notebooks and course materials for **AISV.X403 — Deep Reinforcement Learning**, progressing from Markov Decision Processes and tabular control to Deep Q-Networks, Model-Based Planning & World Models, Policy Gradients, MuJoCo continuous control, Inverse RL, RLHF / DPO, Reasoning RL (GRPO / RLVR), and Multi-Turn **Agentic RL**.

---

## Course Lessons & Google Colab Notebooks

Click any **Open in Colab** badge to launch the lesson directly in Google Colab (no local installation required).  
For GPU-accelerated lessons, select **Runtime → Change runtime type → T4 GPU** in Colab.

| Lesson | Topic | Stack | Runtime | Open in Colab |
|---|---|---|---|---|
| **Lesson 01** | **RL Foundations, MDPs, Bellman Equations & Gymnasium** (`FrozenLake-v1` DP, `WarehouseGridEnv` + `ToolRoutingAgentEnv` MDP) | `gymnasium[toy-text]`, NumPy | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_01_mdp_bellman_gymnasium.ipynb) |
| **Lesson 02** | **Tabular Model-Free RL & Exploration** (Bandits, UCB, SARSA vs. Q-Learning on `CliffWalking` & `Taxi-v3`) | `gymnasium[toy-text]`, NumPy | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_02_tabular_sarsa_qlearning.ipynb) |
| **Lesson 03** | **DL Building Blocks & Deep Q-Networks** (DQN, Double DQN, Dueling DQN on `CartPole-v1` + Atari CNN) | `tf.keras`, `gymnasium` | T4 GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_03_dqn_double_dqn_tf_keras.ipynb) |
| **Lesson 04** | **Model-Based RL & Planning** (Dyna-Q, MCTS Connect-4, AlphaZero, LATS Agentic Tree Search & World Models) | NumPy | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_04_model_based_dyna_mcts.ipynb) |
| **Lesson 05** | **Policy Gradients & Actor-Critic** (REINFORCE vs. A2C + GAE + Entropy Bonus + Term Project Kickoff) | `tf.keras`, `gymnasium` | T4 GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_05_policy_gradients_a2c_gae_tf_keras.ipynb) |
| **Lesson 06** | **PPO-Clip, Continuous Control (SAC) & DRL Libraries** (PPO from scratch + SB3 PPO vs. SAC on native MuJoCo) | `tf.keras`, `gymnasium[mujoco]`, SB3 | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_06_ppo_sac_mujoco_drl_libs.ipynb) |
| **Lesson 07** | **Imitation Learning & Inverse RL** (TF→PyTorch Bridge, BC, DAgger, Agentic Covariate Shift & MaxEnt IRL) | PyTorch, `gymnasium` | T4 GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_07_imitation_learning_inverse_rl.ipynb) |
| **Lesson 08** | **RLHF & Direct Preference Optimization (DPO)** (Bradley–Terry RM, PPO-RLHF & `trl.DPOTrainer` + LoRA) | PyTorch, `transformers`, `peft`, `trl` | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_08_rlhf_dpo_trl.ipynb) |
| **Lesson 09** | **Reasoning RL (GRPO / RLVR) & Multi-Turn Agentic RL** (GRPO from scratch, `trl.GRPOTrainer`, Live SQLite+Calc Tool Sandbox & `<obs>` Masking) | PyTorch, `transformers`, `peft`, `trl` | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_09_reasoning_rl_grpo_agentic.ipynb) |
| **Lesson 10** | **Evaluation, Agentic Reward Hacking & Term Project Showcase** (Goodhart's Law Lab, `pass@k` / Elo & Agentic Trajectory Harness) | NumPy, Pandas, Matplotlib | CPU / T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kbajay/aisv-x403-drl-course/blob/main/lessons/lesson_10_eval_reward_hacking_term_project.ipynb) |

---

## Framework Progression

- **Lessons 01–06:** `gymnasium` + `tf.keras` (aligned with prerequisite `AISV.X401` and the UCSC course catalog), introducing `gymnasium[mujoco]` and Stable-Baselines3 in Lesson 06.
- **Lessons 07–10:** PyTorch + Hugging Face `transformers`, `peft` (LoRA), and `trl` (plus optional `unsloth` speedup notes) for modern LLM post-training and Multi-Turn Agentic RL (`AgentGym-RL`). Lesson 07 starts with a side-by-side `tf.keras` → PyTorch cheat sheet.

## Term Project Tracks & Milestones

Students choose one of two structured project tracks:
- **Track A — Agentic & Reasoning LLM RL:** *Search-R1 Lite* (RAG search tool + GRPO), *Self-Correcting SQL/Code/JSON Repair Agent*, *Adaptive Cost-Aware Tool Router*, or *Verifiable Math/Logic Reasoning* (`Qwen2.5-0.5B/1.5B` or `Gemma-3-1B/4B` with `trl` + LoRA / `unsloth`).
- **Track B — Control, Robotics & Operations DRL:** Multi-stage Curriculum Learning in MuJoCo / Gymnasium-Robotics, Supply Chain Optimization, or Custom Multi-Agent Environments with Stable-Baselines3 / Ray RLlib.

**Milestones:**
1. **Week 5 (Proposal):** Choose Track A or B, model/environment, RL algorithm, and quantitative evaluation metrics.
2. **Week 8 (Baseline):** Run Base / SFT or classical heuristic baseline on your held-out test set.
3. **Week 10 (Live Demo):** Present quantitative results (`pass@1`/`pass@k`, Agentic Success/Efficiency/Error-Recovery, or multi-seed return curves) + a failure-mode / reward-hacking audit using Lesson 10's template.

## Recommended Textbook

- Richard S. Sutton & Andrew G. Barto, *Reinforcement Learning: An Introduction* (2nd Edition, MIT Press, 2018; [free online PDF](http://incompleteideas.net/book/the-book-2nd.html)).

## Repository Structure

```text
├── lessons/          # 10 modernized Google Colab lesson notebooks (Spring 2027)
├── legacy/           # Archived earlier course notebooks (legacy gym / tf-agents / molecule_synthesis)
└── README.md         # Course syllabus & one-click Colab launcher
```