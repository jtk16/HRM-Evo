# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a modular research project that implements and compares three reinforcement learning approaches for a key-door-goal gridworld environment:

1. **HRM+LeanRAG** - Hierarchical Reasoning Model with structured retrieval over a latent world model
2. **HRM Classic** - Traditional two-timescale hierarchical reasoning without retrieval  
3. **PPO** - Proximal Policy Optimization with actor-critic architecture

The project is organized into a scalable, modular architecture that fosters quick changes to architecture and training configuration while strictly adhering to the paper methodology.

## Project Structure

```
HRM-Evo/
├── main.py                     # Main experiment entry point
├── main_original.py            # Original monolithic implementation (backup)
├── config_example.json         # Example configuration file
├── src/                        # Source code modules
│   ├── agents/                 # Agent implementations
│   │   ├── base_agent.py       # Abstract base agent class
│   │   ├── hrm_leanrag.py     # HRM+LeanRAG implementation
│   │   ├── hrm_classic.py     # HRM Classic implementation
│   │   └── ppo.py             # PPO implementation
│   ├── environment/           # Environment and dynamics
│   │   └── gridworld.py       # Key-door-goal gridworld
│   ├── utils/                 # Utilities and tools
│   │   ├── metrics.py         # Evaluation metrics
│   │   └── visualization.py   # Plotting and visualization
│   ├── config/                # Configuration management
│   │   ├── experiment_config.py  # Main experiment config
│   │   └── agent_configs.py      # Agent-specific configs
│   └── experiment_runner.py   # Experiment coordination
└── docs/
    └── paradigm.tex           # Technical paper documentation
```

## Commands

### Running Experiments
```bash
# Quick sanity check (default)
python main.py --mode ultra

# Medium-scale experiment
python main.py --mode lite

# Full-scale experiment  
python main.py --mode full

# Run specific agents only
python main.py --agents hrm_leanrag hrm_classic

# Use custom configuration file
python main.py --config config_example.json

# Custom settings
python main.py --mode lite --seed 42 --output custom_results.csv --device cuda

# Disable visualizations for faster runs
python main.py --no-viz --no-plots --quiet

# Launch enhanced interactive dashboard
python dashboard_launcher.py --mode combined

# Launch with specific trained model  
python dashboard_launcher.py --model models/hrm_leanrag_ultra_seed1234.pt

# Quick demo with enhanced visuals
python launch_dashboard_demo.py
```

### Dependencies
The project uses standard ML libraries:
- `torch` (PyTorch with CUDA support)
- `numpy`, `pandas` (data handling)
- `matplotlib`, `networkx` (visualization)
- `seaborn`, `scikit-learn` (dashboard analytics)
- Install with: `pip install -r requirements.txt`

## Architecture Overview

### Environment (`src/environment/gridworld.py`)
- **KeyDoorGridworld class**: 7×7 stochastic gridworld with walls, hazards, key, door, and goal
- **State space**: 98 states (49 positions × 2 key states)
- **Dynamics**: 80% intended move, 10% stay, 10% orthogonal slip
- **Rewards**: -0.01 per step, -0.2 hazard penalty, +1.0 goal reward
- **Ground truth**: Exact value iteration for optimal policy computation

### Agent Implementations

**HRMLeanRAG (`src/agents/hrm_leanrag.py`)**
- Two-timescale architecture with EMA high-level updates every h_period steps
- Adaptive subgraph retrieval using value-anchored 2-hop BFS expansion
- MLP decoder mapping latent embeddings to next-state distributions
- One-step gradient approximation for constant memory training
- Structured value iteration on retrieved subgraphs for planning
- Comprehensive metrics: regret, model TVD, decoder accuracy, calibration (ECE)

**HRMClassic (`src/agents/hrm_classic.py`)**  
- Traditional two-timescale HRM without retrieval mechanisms
- RNN-based low-level and high-level networks with top-K aggregation
- Direct policy gradient updates using ground-truth Q-values
- World model learning via Dirichlet posterior updates

**PPO (`src/agents/ppo.py`)**
- Standard actor-critic with clipped surrogate objective (clip_ratio=0.2)
- GAE (λ=0.95) for variance reduction in advantage estimation
- Tabular embeddings for state representation
- Experience collection and batch updates with configurable epochs

### Configuration System (`src/config/`)

**ExperimentConfig**
- Training budgets for ultra/lite/full modes
- Agent selection and device management
- Visualization and logging controls
- JSON/YAML configuration file support

**Agent-specific configs**
- `HRMLeanRAGConfig`: Architecture (d=24), retrieval (subgraph sizes), EMA decay
- `HRMClassicConfig`: Network dimensions, top-K selection, update frequencies  
- `PPOConfig`: Hyperparameters (lr, clip, entropy coeff, GAE lambda)

### Utilities (`src/utils/`)

**Metrics (`metrics.py`)**
- `total_variation()`: TVD between probability distributions
- `expected_calibration_error()`: ECE for prediction confidence
- Performance metrics: regret, action matching, Brier score, NLL

**Visualization (`visualization.py`)**
- `visualize_decoder_dist()`: Side-by-side true vs decoded transition heatmaps
- `visualize_thought_graph()`: Retrieved subgraph visualization on grid
- `plot_training_curves()`: Multi-agent performance comparisons
- `plot_value_function()`: Optimal value visualization by key state

## Code Patterns

### Modular Design Principles

**Experiment Runner (`src/experiment_runner.py`)**
- Coordinates environment setup, agent instantiation, and evaluation
- Handles device management and random seed setting
- Generates comprehensive results DataFrame and visualizations

**Configuration-driven Architecture**
- All hyperparameters externalized to config classes
- Easy to modify agent behavior without changing core code
- Support for JSON/YAML config files and command-line overrides

**Agent Interface (`src/agents/base_agent.py`)**
- Standardized `BaseAgent` class with consistent `step()` and `run()` methods  
- Unified logging system across all agents
- Abstract interface ensures interchangeable agent implementations

### Key Implementation Details

**State Representation (from `src/environment/gridworld.py`)**
```python
# State indexing: pos + POS_S * has_key
def idx(pos, has_key): return pos + POS_S * int(has_key)

# Position conversion  
def to_p(r, c): return r * W + c
def to_rc(p): return divmod(p, W)
```

**Agent Instantiation Pattern**
```python
# Configuration-based agent creation
agent_config = get_agent_config("hrm_leanrag", d=32, lr=0.02)  # Override defaults
agent = HRMLeanRAG(S_=98, A_=4, **agent_config.to_dict())
```

**Experiment Execution**
```python
# Configurable experiment setup
config = ExperimentConfig(mode="lite", agents_to_run=["hrm_leanrag"])
runner = ExperimentRunner(config)
results_df = runner.run_experiment()
```

## Making Changes to the Architecture

### Adding New Agents
1. Create new agent class in `src/agents/` inheriting from `BaseAgent`
2. Add configuration class in `src/config/agent_configs.py`
3. Register agent in `src/experiment_runner.py._create_agent()`
4. Update command-line choices in `main.py`

### Modifying Training Configuration
1. Edit `src/config/experiment_config.py` for experiment-level settings
2. Modify agent configs in `src/config/agent_configs.py` for hyperparameters
3. Use JSON config files for complex configurations
4. Override via command-line arguments for quick experiments

### Adding New Metrics
1. Implement metric functions in `src/utils/metrics.py`
2. Add logging calls in agent `_log_metrics()` methods
3. Update agent `_init_logs()` to include new metric keys
4. Results automatically included in CSV output

### Environment Modifications
1. Edit `src/environment/gridworld.py` for layout or dynamics changes
2. Key constants (H, W, WALLS, etc.) centrally defined
3. Transition and reward logic in `build_T_R()` function
4. Ground truth computation via `value_iteration()`

## Interactive Dashboard System

### LeanRAG Exploration Dashboard (`src/dashboard/`)
The project includes a comprehensive interactive dashboard for exploring the LeanRAG agent's internal thought processes:

**Enhanced Features:**
- **Real-time exploration**: Watch agent navigate environment step-by-step
- **Subgraph visualization**: See retrieved thought graphs overlaid on grid
- **Advanced decoder analysis**: RGB overlay comparing predicted vs true distributions
  - Red channel: Agent's predicted transitions
  - Blue channel: Ground truth transitions  
  - Green channel: Agreement areas
  - Contour lines and action indicators
- **Frame-by-frame control**: Navigate through exploration sequence with enhanced UI
- **Thought evolution**: Track high-level state dynamics over time
- **Interactive controls**: Play/pause animation, export sequences, detailed metrics

**Advanced Analytics (`thought_visualizer.py`):**
- **Latent space visualization**: PCA/t-SNE projections of state embeddings
- **Attention patterns**: Visualize retrieval and attention mechanisms
- **Similarity analysis**: State embedding similarity heatmaps
- **Internal dynamics**: Track embedding evolution and decoder activations

### Model Persistence
- **Automatic saving**: Models saved post-training with metadata
- **Dashboard integration**: Load trained models for interactive exploration
- **Reproducible analysis**: Complete experimental state preservation

## Experimental Results

The project generates comprehensive CSV outputs with metrics including:
- **Performance**: Success rate, average steps to goal, regret vs optimal
- **Model Fidelity**: TVD between learned and true dynamics  
- **Decoder Accuracy**: NLL, Brier score, calibration (ECE)
- **Retrieval Statistics**: Subgraph sizes, planning differences
- **Internal States**: High/low-level state norms, gradient norms

Visualizations automatically generated:
- Decoder heatmaps comparing predicted vs true transitions
- Thought graph visualizations showing retrieved subgraphs
- Training curves across multiple agents
- Value function visualizations
- **Interactive dashboards** for detailed exploration analysis

## Technical Documentation

The `docs/paradigm.tex` file contains comprehensive mathematical documentation:
- Formal problem setup and HRM+LeanRAG methodology
- Detailed experimental results with LaTeX tables from actual runs
- Algorithm pseudocode and complexity analysis  
- Ablation studies and architectural comparisons
- Limitations and future work recommendations