<div align="right">

**English** | [中文](README.zh-CN.md)

</div>

<div align="center">

<img src="assets/icon.png" width="128" alt="knowlyr-gym icon">
<br/>

<h1>knowlyr-gym</h1>

<h3>Gymnasium-Style Reinforcement Learning Framework for LLM Agent Training</h3>

<p><em>Formalized MDP environments, three-layer process reward modeling, and SFT / DPO / GRPO policy optimization.</em></p>

[![CI](https://github.com/knowlyr/knowlyr-gym/actions/workflows/ci.yml/badge.svg)](https://github.com/knowlyr/knowlyr-gym/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
<br/>
[![Packages](https://img.shields.io/badge/packages-6-orange.svg)](#components)
[![Environments](https://img.shields.io/badge/environments-5_registered-purple.svg)](#1-gymnasium-compatible-environment-protocol)
[![Domains](https://img.shields.io/badge/domains-7_builtin-red.svg)](#2-domainprofile--domain-agnostic-abstraction)
[![Training](https://img.shields.io/badge/training-SFT_/_DPO_/_GRPO-blueviolet.svg)](#4-policy-optimization--sft--dpo--grpo)

[Project Page](https://knowlyr.com/en/opensource/knowlyr-gym.html) · [Installation](#installation) · [Quick Start](#quick-start) · [Components](#components) · [Architecture](#architecture) · [Key Innovations](#key-innovations) · [MDP Formulation](#mdp-formulation) · [Ecosystem](#ecosystem) · [References](#references)

</div>

---

**knowlyr-gym** is a modular reinforcement learning framework for LLM tool-use agents. It provides a Gymnasium-compatible environment protocol (`reset` / `step` / `close` + composable wrappers), a three-layer Process Reward Model (rule-based + LLM-as-Judge + human calibration), and a policy optimization pipeline supporting SFT, DPO, and GRPO across coding, browser, conversation, and custom domains.

## Installation

Components are published as 6 independent PyPI packages under the `knowlyr-*` namespace (there is no meta-package named `knowlyr-gym`):

```bash
pip install knowlyr-hub[all]   # Pipeline bundle (core, sandbox, recorder, reward, hub)
pip install knowlyr-trainer    # Policy optimization (PyTorch SFT / DPO / GRPO)
```

<details>
<summary>Install individual packages and optional extras</summary>

```bash
pip install knowlyr-core       # MDP protocol & DomainProfile
pip install knowlyr-sandbox    # Execution & conversation environments
pip install knowlyr-recorder   # Trajectory buffer & log converters
pip install knowlyr-reward     # Three-layer process reward model
pip install knowlyr-hub        # Rollout collection & dataset export
pip install knowlyr-trainer    # SFT / DPO / GRPO trainer

# Optional extras
pip install knowlyr-reward[llm]      # LLM-as-Judge (Anthropic + OpenAI)
pip install knowlyr-trainer[peft]    # LoRA fine-tuning
pip install knowlyr-trainer[wandb]   # Weights & Biases logging
```

</details>

## Quick Start

### Environment Interaction

```python
from knowlyrcore import make

env = make("knowlyr/conversation")
ts = env.reset(task="Help the user check order status")
while not ts.done:
    action = my_agent(ts.observation)   # π(a|s)
    ts = env.step(action)               # s', r, done
env.close()
```

### Trajectory Collection with Process Reward

```python
from trajectoryhub import collect, make_reward_fn

reward_fn = make_reward_fn(domain="coding")  # Layer-1 rule-based PRM
trajectories = collect(
    "knowlyr/sandbox",
    agent=my_agent,
    n_episodes=20,
    max_steps=30,
    reward_fn=reward_fn,
)
```

### End-to-End Training Loop

```python
from agenttrainer import AgentInference
from trajectoryhub import collect, DatasetExporter

# 1. Collect trajectories
trajectories = collect("knowlyr/conversation", agent=my_agent, n_episodes=100)

# 2. Export to training format
exporter = DatasetExporter(trajectories_dir="./trajectories.jsonl")
exporter.export_sft("./sft_train.jsonl")

# 3. Train policy via CLI
# knowlyr-trainer sft --train-file sft_train.jsonl --model Qwen/Qwen2.5-Coder-7B

# 4. Load updated policy -> next iteration
inference = AgentInference.from_pretrained("./checkpoints/step-1000")
updated_agent = inference.create_agent(system_prompt="You are a coding assistant")
new_trajectories = collect("knowlyr/sandbox", agent=updated_agent, n_episodes=50)
```

<details>
<summary>CLI Workflow</summary>

```bash
# Trajectory recording & reward scoring
knowlyr-recorder convert agent_log.jsonl -f openhands -o trajectory.json
knowlyr-reward score trajectory.json --domain coding

# Dataset export
knowlyr-hub export --format sft -t trajectories.jsonl -o sft_data.jsonl
knowlyr-hub export --format dpo -t trajectories.jsonl -p preferences.jsonl -o dpo_data.jsonl

# Policy optimization
knowlyr-trainer sft --train-file sft_data.jsonl --model Qwen/Qwen2.5-Coder-7B
knowlyr-trainer dpo --train-file dpo_data.jsonl --model ./output/sft/final --beta 0.1
knowlyr-trainer grpo --train-file grpo_data.jsonl --model ./output/sft/final
```

</details>

---

## Components

6 independent PyPI packages corresponding to each part of the RL stack:

| Package | RL Role | Description |
|:---|:---|:---|
| [**knowlyr-core**](packages/core/) | MDP Protocol | `AgentEnv` · `TimeStep` · `EnvWrapper` · `Registry` · `DomainProfile` |
| [**knowlyr-sandbox**](packages/sandbox/) | Environment | Docker sandbox execution · `SandboxEnv` · `ConversationEnv` |
| [**knowlyr-recorder**](packages/recorder/) | Trajectory Buffer | Agent log parsing · standardized trajectories · adapter registry |
| [**knowlyr-reward**](packages/reward/) | Reward Model | Three-layer PRM · Rubric scoring · preference pair builder |
| [**knowlyr-hub**](packages/hub/) | Rollout &amp; Data | `collect()` rollouts · `DatasetExporter` · pipeline orchestration · CAS dedup · GDI ranking |
| [**knowlyr-trainer**](packages/trainer/) | Policy Optimization | SFT · DPO · GRPO · evaluation · inference bridge |

Each package can be installed and used standalone. `knowlyr-hub` connects the data pipeline via optional dependencies, and `knowlyr-trainer` consumes JSONL exported by `knowlyr-hub`.

---

## Architecture

The RL training loop sits at the center: a policy (LLM) interacts with environments to produce trajectories, the process reward model scores each step, scored trajectories are exported as training datasets, and the updated policy feeds back into environment rollouts.

```mermaid
graph LR
    subgraph MDP["MDP Environment Layer"]
        ENV["AgentEnv<br/>reset() / step() / close()"]
        TS["TimeStep<br/>observation · reward<br/>terminated · truncated"]
        ENV --> TS
    end

    subgraph RL["RL Training Loop"]
        PI["Policy π<br/>(LLM Agent)"]
        COL["Rollout<br/>collect()"]
        RM["Process Reward<br/>Model (PRM)"]
        EXP["Dataset<br/>SFT / DPO / GRPO"]
        OPT["Policy<br/>Optimization"]
    end

    PI -->|action| ENV
    TS -->|observation| PI
    COL -->|trajectories| RM
    RM -->|scored trajectories| EXP
    EXP --> OPT
    OPT -->|updated π| PI
    ENV -.->|wrappers| COL

    style MDP fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style RL fill:#0d1b2a,color:#e0e0e0,stroke:#444
    style PI fill:#0969da,color:#fff,stroke:#0969da
    style RM fill:#8b5cf6,color:#fff,stroke:#8b5cf6
```

### Layered Architecture

| Layer | Modules | Responsibilities |
|:---|:---|:---|
| **MDP Protocol** | `AgentEnv` · `TimeStep` · `EnvWrapper` · `Registry` | Gymnasium-compatible protocol, registry discovery, composable wrappers |
| **Domain** | `DomainProfile` · 7 built-in domains | Declarative domain abstraction: toolsets, category mappings, rubric weights |
| **Environment** | `SandboxEnv` · `ConversationEnv` · Docker sandbox | 5 registered environments (`coding`, `conversation`, `engineering`, `advisory`, `discussion`) |
| **Trajectory** | `AgentRecorder` · adapter registry | Agent log parsing, multi-format adapters (OpenHands / SWE-agent / custom), standardized schema |
| **Reward** | `RewardEngine` · `Rubric` · `PreferenceBuilder` | Three-layer PRM + multi-dimensional rubric scoring + preference pair construction |
| **Data** | `collect()` · `DatasetExporter` · Pipeline · CAS · GDI | Rollout sampling, SFT/DPO/GRPO export, content-addressed dedup, GDI quality ranking |
| **Training** | `SFTTrainer` · `DPOTrainer` · `GRPOTrainer` | Three policy optimization methods + 6 agent training enhancements + statistical evaluation |
| **Inference** | `AgentInference` · Checkpoint | Inference bridge: checkpoint load → `create_agent()` → `collect` → `train` loop |

---

## Key Innovations

### 1. Gymnasium-Compatible Environment Protocol

knowlyr-gym adapts the Gymnasium `reset()` / `step()` / `close()` interface to LLM tool-use agents with composable wrappers and a shared registry.

**5 registered environments**:

| `env_id` | Class | Domain | Terminal Condition |
|:---|:---|:---|:---|
| `knowlyr/sandbox` | `SandboxEnv` | `coding` | `submit` / `finish` |
| `knowlyr/conversation` | `ConversationEnv` | `conversation` | `respond` |
| `knowlyr/engineering` | `ConversationEnv` | `engineering` | `submit` / `finish` |
| `knowlyr/advisory` | `ConversationEnv` | `advisory` | `submit` / `finish` |
| `knowlyr/discussion` | `ConversationEnv` | `discussion` | `respond` / `submit` |

**4 composable wrappers**:

```python
from knowlyrcore.wrappers import MaxStepsWrapper, TimeoutWrapper, RewardWrapper, RecorderWrapper

env = make("knowlyr/sandbox")
env = MaxStepsWrapper(env, max_steps=50)           # horizon truncation
env = RewardWrapper(env, reward_fn=my_reward_fn)   # step-level reward injection
env = RecorderWrapper(env, agent_name="my-agent")  # trajectory recording

ts = env.reset(task=my_task)
while not ts.done:
    action = agent(ts.observation)
    ts = env.step(action)

trajectory = env.get_trajectory()
```

<details>
<summary>Registering a custom environment</summary>

```python
from knowlyrcore import AgentEnv, TimeStep, register, make

class MyEnv(AgentEnv):
    domain = "my_domain"

    def reset(self, *, task=None, seed=None) -> TimeStep:
        return TimeStep(observation="ready")

    def step(self, action: dict) -> TimeStep:
        return TimeStep(observation="result", terminated=(action["tool"] == "submit"))

    @property
    def available_tools(self):
        return ["observe", "act", "submit"]

register("my-project/my-env", MyEnv, domain="my_domain")
env = make("my-project/my-env")
```

</details>

### 2. DomainProfile — Domain-Agnostic Abstraction

`DomainProfile` declaratively describes domain toolsets, tool categories, outcome rules, and rubric weights so new agent domains can be added without modifying core code:

| Domain | Typical Tools | Application |
|:---|:---|:---|
| **coding** | `read_file`, `edit_file`, `bash`, `grep`, `submit` | Code agents (SWE-bench style) |
| **browser** | `navigate`, `click`, `type_text`, `scroll`, `screenshot` | Web automation |
| **conversation** | `respond`, `query_stats`, `send_message`, `web_search` | Dialog agents |
| **engineering** | `read_file`, `grep`, `git`, `knowledge_base`, `bash` | Code review and architecture |
| **advisory** | `respond`, `knowledge_base`, `web_search`, `create_note` | Expert consultation |
| **discussion** | `respond`, `knowledge_base`, `think` | Multi-turn discussion |
| **generic** | (empty — heuristic fallback) | Custom domains |

### 3. Three-Layer Process Reward Model

Rather than evaluating only final outcomes (ORM), knowlyr-gym computes step-level rewards $r_t = R(s_t, a_t)$ across three layers:

```text
Layer 1: Rule-based (deterministic)     Layer 2: LLM-as-Judge         Layer 3: Human
┌─────────────────────────────────┐    ┌──────────────────────────┐   ┌──────────────┐
│ Redundancy detection            │    │ Rubric-based scoring     │   │ Calibration  │
│ Regression detection            │ -> │ Multi-dimensional eval   │ -> │ via human    │
│ Information utilization         │    │ Semantic quality judge   │   │ annotations  │
│ Efficiency analysis             │    │ (OpenAI / Anthropic API) │   │              │
└─────────────────────────────────┘    └──────────────────────────┘   └──────────────┘
  Cost: ~0        Latency: <1ms          Cost: ~$0.01/step              Offline
```

**Rubric dimensions** (customizable per `DomainProfile`):

| Rubric | Evaluator | Description |
|:---|:---|:---|
| `goal_progress` | model | Whether the step advances the task objective |
| `tool_selection` | model | Whether the chosen tool fits the current state |
| `param_correctness` | model | Whether tool arguments are valid |
| `info_utilization` | rule | Whether prior observations are used |
| `non_redundancy` | rule | Whether repeated redundant calls are avoided |

### 4. Policy Optimization — SFT / DPO / GRPO

| Method | Algorithm | Data Format | Use Case |
|:---|:---|:---|:---|
| **SFT** | Cross-entropy | instruction → response | Behavioral cloning from expert trajectories |
| **DPO** | Rafailov et al., 2023 | (chosen, rejected) pairs | Preference alignment without a reward model |
| **GRPO** | Shao et al., 2024 | grouped trajectories | Online policy optimization with group advantage |

### 5. Agent Training Enhancements

6 enhancements targeting long-horizon multi-turn agent training:

| Enhancement | Config | Description |
|:---|:---|:---|
| Multi-turn format | `agent_format=True` | Converts trajectories into assistant (thought+action) / user (observation) turns |
| Observation masking | `mask_observations=True` | Sets `labels=-100` on observation tokens so the policy learns decisions, not environment outputs |
| Step-weighted loss | `step_weighted_loss=True` | Weights per-token CE loss by step-level process reward |
| Trajectory chunking | `chunk_long_trajectories=True` | Splits long trajectories on step boundaries with overlapping context |
| Curriculum learning | `curriculum=True` | Progresses from shorter / high-reward trajectories to longer / harder ones |
| Step-level GRPO | `step_level_advantage=True` | Modulates trajectory-level advantage with step rewards |

### 6. Online Training Loop & Statistical Evaluation

`AgentInference` closes the online `collect → score → export → train → collect` loop:

```mermaid
graph LR
    M["Checkpoint"] --> I["AgentInference<br/>from_pretrained()"]
    I --> A["create_agent()"]
    A --> C["collect()<br/>n_episodes × env"]
    C --> R["RewardEngine<br/>score()"]
    R --> E["DatasetExporter<br/>SFT / DPO / GRPO"]
    E --> T["Trainer<br/>SFT / DPO / GRPO"]
    T --> M

    style M fill:#0969da,color:#fff,stroke:#0969da
    style T fill:#0969da,color:#fff,stroke:#0969da
    style I fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style A fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style C fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style R fill:#8b5cf6,color:#fff,stroke:#8b5cf6
    style E fill:#1a1a2e,color:#e0e0e0,stroke:#444
```

`evaluate_agent()` and `compare_agents()` provide built-in statistical testing with no `scipy` dependency:
- **Welch's t-test** / **Mann-Whitney U** for independent comparisons
- **Paired t-test** for same-task comparisons
- **Bootstrap CI** for non-parametric confidence intervals
- **Bonferroni correction** for multiple comparisons
- **Leaderboard** ranked by `avg_reward` with significance markers

---

## Problem Statement

LLM agent training faces three recurring structural gaps:

| Core Problem | Formalization | Limitation of Existing Setups | knowlyr-gym Approach |
|:---|:---|:---|:---|
| **Fragmented Env Protocol** | Non-uniform agent-environment APIs create integration cost $\propto$ number of environments | Each environment suite defines custom interfaces requiring bespoke adapters | Gymnasium-compatible `reset()` / `step()` / `close()` + registry + composable wrappers |
| **Sparse Outcome Reward** | Only terminal outcome $R_T$ is scored; intermediate steps receive no signal ($\forall t < T: r_t = 0$) | Binary pass/fail checks cannot distinguish near-miss reasoning from off-track exploration | Three-layer PRM (rule layer $\sim 0$ cost → LLM-as-Judge → human calibration) providing $r_t = R(s_t, a_t)$ |
| **Domain Lock-in** | Environment and scoring logic are tightly coupled to one domain | Extending beyond coding or browser tasks requires core code rewrites | Declarative `DomainProfile` with 7 built-in profiles and custom extensions |

> knowlyr-gym is training infrastructure for LLM agents: environments emit trajectories, process rewards score step quality, and trainers optimize policies over standardized data schemas.

---

## MDP Formulation

Tool-use agent tasks are modeled as an MDP $\langle \mathcal{S}, \mathcal{A}, T, R, \gamma \rangle$:

| Symbol | Definition | Implementation |
|:---|:---|:---|
| $\mathcal{S}$ | State space (text observations) | `TimeStep.observation: str` |
| $\mathcal{A}$ | Action space (tool calls) | `{"tool": str, "params": dict}` |
| $T(s'\|s,a)$ | Transition dynamics | `AgentEnv.step(action) → TimeStep` |
| $R(s,a)$ | Reward function | `RewardEngine` — three-layer PRM |
| $\pi(a\|s)$ | Policy | LLM agent: `observation → action` |
| $\gamma$ | Horizon | `MaxStepsWrapper` (implicit truncation) |

Adapting Gymnasium (Towers et al., 2024) to LLM agents: actions are structured tool calls rather than fixed vectors, observations are text, and episode endings distinguish `terminated` (task completed) from `truncated` (step or timeout limit reached).

---

## Development

```bash
git clone https://github.com/knowlyr/knowlyr-gym.git
cd knowlyr-gym

make install-dev        # Install all 6 packages in editable mode
make test               # Run all package and integration tests
make test-integration   # Cross-package integration tests
```

CI runs on GitHub Actions across all 6 packages and cross-package integration tests.

---

## Ecosystem

<details>
<summary>Architecture Diagram</summary>

```mermaid
graph LR
    Radar["Radar<br/>Discovery"] --> Recipe["Recipe<br/>Analysis"]
    Recipe --> Synth["Synth<br/>Generation"]
    Recipe --> Label["Label<br/>Annotation"]
    Synth --> Check["Check<br/>Quality"]
    Label --> Check
    Check --> Audit["Audit<br/>Model Audit"]
    Crew["Crew<br/>Deliberation Engine"]
    Agent["Agent<br/>RL Framework"]
    ID["ID<br/>Identity Runtime"]
    Crew -.->|Capability definition| ID
    ID -.->|Identity + memory| Crew
    Crew -.->|Trajectories + rewards| Agent
    Agent -.->|Optimized policies| Crew

    style Agent fill:#0969da,color:#fff,stroke:#0969da
    style Crew fill:#2da44e,color:#fff,stroke:#2da44e
    style ID fill:#8b5cf6,color:#fff,stroke:#8b5cf6
    style Radar fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Recipe fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Synth fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Label fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Check fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Audit fill:#1a1a2e,color:#e0e0e0,stroke:#444
```

</details>

| Layer | Project | Description | Repo |
|:---|:---|:---|:---|
| Discovery | **AI Dataset Radar** | Dataset competitive intelligence and trend tracking | [GitHub](https://github.com/liuxiaotong/ai-dataset-radar) |
| Analysis | **DataRecipe** | Reverse analysis, schema extraction, cost estimation | [GitHub](https://github.com/knowlyr/data-recipe) |
| Production | **DataSynth** / **DataLabel** | LLM batch synthesis / lightweight annotation | [GitHub](https://github.com/knowlyr/data-synth) · [GitHub](https://github.com/knowlyr/data-label) |
| Quality | **DataCheck** | Rule validation, duplicate detection, distribution analysis | [GitHub](https://github.com/knowlyr/data-check) |
| Audit | **ModelAudit** | Distillation detection, model fingerprinting | [GitHub](https://github.com/knowlyr/model-audit) |
| Deliberation | **ensoul** | Structured dialectical deliberation, persistent memory, MCP-native | [GitHub](https://github.com/knowlyr/ensoul) |
| Identity | **knowlyr-id** | Identity system + AI employee runtime | — |
| Agent Training | **knowlyr-gym** | Gymnasium-style RL framework, process reward models, SFT/DPO/GRPO | You are here |

---

## References

- **Gymnasium** — Towers et al., 2024. *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* [arXiv:2407.17032](https://arxiv.org/abs/2407.17032)
- **BrowserGym** — Drouin et al., 2024. *WorkArena: How Capable Are Web Agents at Solving Common Knowledge Work Tasks?* [arXiv:2403.07718](https://arxiv.org/abs/2403.07718)
- **AgentGym** — Xi et al., 2024. *AgentGym: Evolving Large Language Model-based Agents across Diverse Environments.* [arXiv:2406.04151](https://arxiv.org/abs/2406.04151)
- **SWE-bench** — Jimenez et al., 2024. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* [arXiv:2310.06770](https://arxiv.org/abs/2310.06770)
- **Process Reward Models** — Lightman et al., 2023. *Let's Verify Step by Step.* [arXiv:2305.20050](https://arxiv.org/abs/2305.20050)
- **DPO** — Rafailov et al., 2023. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- **GRPO** — Shao et al., 2024. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- **LLM-as-Judge** — Zheng et al., 2023. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)

---

## License

[MIT](LICENSE)

---

<div align="center">
<sub><a href="https://knowlyr.com/en/opensource/knowlyr-gym.html">knowlyr-gym</a> — gymnasium-style RL framework for LLM agent training</sub><br/>
<sub>Built by <a href="https://github.com/knowlyr">Knowlyr（集识光年）</a> · <a href="https://knowlyr.com">knowlyr.com</a> · <a href="https://knowlyrlab.com">Seven Eighths Lab</a></sub>
</div>
