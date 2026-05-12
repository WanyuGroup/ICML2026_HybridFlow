<a name="readme-top"></a>

<h1 align="center">HybridFlow</h1>
<h3 align="center">Resource-Adaptive Subtask Routing for Efficient LLM Inference in Edge-Cloud Collaboration</h3>
<p align="center"><em>ICML 2026</em></p>

<p align="center">
  <a href="https://arxiv.org/abs/2512.22137"><img src="https://img.shields.io/badge/arXiv-2512.22137-B31B1B.svg?logo=arxiv" alt="Arxiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <img src="assets/img/framework.png" alt="HybridFlow Framework" width="85%">
</p>
<p align="center"><em><strong>HybridFlow</strong> overview: (I) <strong>Task Decomposition</strong> — a planner breaks a query into a dependency-aware DAG; (II) <strong>Subtask Allocation</strong> — a learned router assigns each subtask to the edge or cloud model based on quality, latency, and cost.</em></p>

---

## 📣 News

- **[2026.05]** 🎉 HybridFlow has been **accepted by ICML 2026**!
- **[2026.01]** 📝 Paper submitted to ICML 2026. Code and data released.

---

## 🌟 Why HybridFlow?

Deploying LLMs on resource-constrained edge devices is challenging: on-device models often lack sufficient reasoning capability, while cloud-only inference is costly and slow under strict latency and API budgets. Existing edge-cloud methods route per query or at fixed steps using coarse difficulty heuristics, missing opportunities for **parallel execution** and **budget-adaptive routing**.

**HybridFlow** is a resource-adaptive edge-cloud inference framework that overcomes these limitations through:

- **Dependency-aware DAG execution**: A lightweight planner decomposes each query into a directed acyclic graph (DAG) of interdependent subtasks. Newly unlocked subtasks execute in parallel, cutting end-to-end latency.
- **Learned benefit-cost routing**: A utility model dynamically trades accuracy gains against token/API and latency budgets, routing each subtask online to the most cost-effective model.

### Key Results

Evaluated on **GPQA**, **MMLU-Pro**, **AIME24**, and **LiveBench-Reasoning**, HybridFlow improves the **cost-accuracy trade-off**, reducing latency and cloud API usage while maintaining competitive accuracy against strong structured reasoning baselines.

---

## 🚀 Key Features

| Feature | Description |
|---------|-------------|
| 🧩 **Task Decomposition** | Planner model breaks complex queries into manageable subtasks organized as a DAG. |
| 🎯 **Dynamic Model Routing** | Assigns each subtask to the most suitable model (small edge vs. large cloud) via a learned utility model. |
| ⚡ **Parallel Execution** | Multi-threaded scheduler runs independent subtasks concurrently for minimal latency. |
| 📊 **Performance Monitoring** | Tracks execution time, TTFT, token usage, and estimated cost. |
| 🗂️ **Batch Evaluation** | Dataset-level benchmarking with detailed reports and structural metrics. |
| 🏗️ **Dataset Construction** | Auto-generates "question-plan" pairs for planner fine-tuning. |
| 📈 **Theoretical Modeling** | Generates Gantt charts and performance reports to analyze scheduling strategies. |
| 🧪 **Single-Model Benchmark** | Standalone script to compare collaborative inference against single-model baselines. |

---

## 📑 Table of Contents

- [⚙️ Installation](#%EF%B8%8F-installation)
- [🔧 Configuration](#-configuration)
- [⚡ Quick Start](#-quick-start)
  - [Single Query](#1-single-query)
  - [Dataset Evaluation](#2-dataset-evaluation)
  - [Dataset Construction](#3-dataset-construction)
  - [Single-Model Benchmark](#4-single-model-benchmark)
- [📁 Project Structure](#-project-structure)
- [🔬 Evaluation Framework](#-evaluation-framework)
- [📄 License](#-license)
- [📚 Citation](#-citation)

---

## ⚙️ Installation

**Prerequisites:** Python 3.10+, API keys for your LLM providers.

```bash
git clone <repository-url>
cd hybridflow

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp config.example.yaml config.yaml
# Edit config.yaml with your models and API credentials
```

---

## 🔧 Configuration

All settings live in `config.yaml`:

| Section | Description |
|---------|-------------|
| `models` | Small/large executor and planner names; routing threshold; local router settings. |
| `api` | API keys and base URLs for each model. |
| `system` | Number of parallel worker threads. |
| `query` | Target question (single-query mode). |
| `dataset` | Dataset path, limit, and dataset-building options. |
| `evaluation` | LLM-as-a-judge evaluation switches. |

See `config.example.yaml` for a fully documented template.

---

## ⚡ Quick Start

### 1. Single Query

```bash
# config.yaml: dataset.enabled = false
python main.py --config config.yaml
```

Results: `data_reports/single/<config>/<timestamp>/`

### 2. Dataset Evaluation

```bash
# config.yaml:
#   dataset.enabled = true
#   dataset.path = "dataset/TestData/MMLU-STEM.json"
#   dataset.limit = 50
#   dataset.build.enabled = false

python main.py
```

Reports: `data_reports/dataset/<timestamp>/`

**Planning metrics:**
- **Avg. task steps** — Subtasks per problem.
- **Avg. compression ratio** — Critical path depth / total tasks. **Lower = more parallel potential.**
- **Avg. token limit per step** — Budget per subtask.

### 3. Dataset Construction

```bash
# config.yaml:
#   dataset.enabled = true
#   dataset.build.enabled = true

python main.py
```

Output: `data_reports/dataset/<timestamp>/`

### 4. Single-Model Benchmark

```bash
# Single query
python single_model_only.py --query "Your question" --model "gpt-4o" --timeout 60

# Dataset
python single_model_only.py --dataset "dataset/your_dataset.json" --limit 10 --model "gpt-4o" --timeout 120
```

Results: `data_reports/single_model_results/<model>/<timestamp>/`

---

## 📁 Project Structure

| File | Description |
|------|-------------|
| `main.py` | Main entry for collaborative inference. |
| `single_model_only.py` | Single-model benchmarking. |
| `config.yaml` / `config.example.yaml` | Configuration. |
| `execution.py` | Parallel execution, API calls, planner streaming. |
| `dataset_runner.py` | Batch dataset processing and reporting. |
| `evaluation.py` | LLM-as-a-judge evaluation. |
| `performance.py` | Token, cost, and latency tracking. |
| `output_performance.py` | Theoretical modeling and Gantt charts. |
| `task_metrics.py` | DAG structural metrics. |
| `config.py` | Programmatic model and API client config. |
| `api_pricing.py` | LLM API pricing reference. |
| `analyze_model_tasks.py` | Task allocation analysis. |
| `utils.py` | Helper functions. |
| `log_config.py` | Logging setup. |

---

## 🔬 Evaluation Framework

HybridFlow uses a strong LLM as a referee to evaluate:

- **Planner quality** — Are decomposed subtasks valid and helpful?
- **Executor quality** — Do subtask answers correctly address their objectives?

Enable in `config.yaml`:

```yaml
evaluation:
  enabled: true
  planner_enabled: true
  executor_enabled: true
  model: "deepseek-chat"
```

---

## 📄 License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## 📚 Citation

If you find this work useful, please consider citing:

```bibtex
@article{dong2026hybridflow,
  title={HybridFlow: Resource-Adaptive Subtask Routing for Efficient Edge-Cloud LLM Inference},
  author={Dong, Jiangwen and Li, Jiayu and Zheng, Tianhang and Lin, Wanyu},
  journal={arXiv preprint arXiv:2512.22137},
  year={2026}
}
```

---

<p align="right" style="font-size: 14px; margin-top: 20px;">
  <a href="#readme-top" style="text-decoration: none; font-weight: bold;">
    ↑ Back to Top ↑
  </a>
</p>
