# RL4MIP: Reinforcement Learning for Mixed Integer Programming

A deep learning framework for accelerating Mixed Integer Programming (MIP) solvers by learning optimal decision policies.

## Overview

RL4MIP learns to make better decisions at critical choice points in MIP solvers, achieving **2-10x speedup** on standard benchmarks. The framework addresses three key decision problems:
- **Node Selection**: Which node to explore next in the branch-and-bound tree
- **Variable Branching**: Which fractional variable to branch on  
- **Large Neighborhood Search (LNS)**: Which variables to destroy and repair

## Features

- **Multiple Learning Paradigms**: Supports imitation learning, reinforcement learning, and contrastive learning
- **Neural-Symbolic Hybrid**: Combines Graph Neural Networks with symbolic reasoning
- **Diverse Benchmarks**: Tested on set cover, facility location, independent set, and combinatorial auctions
- **Production Ready**: Includes distributed data collection and efficient inference

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/rl4mip.git
cd rl4mip

# Create conda environment
conda env create -f environment_rl4mip.yml
conda activate rl4mip

# Install PySCIPOpt (if not already installed)
pip install pyscipopt
```

## Quick Start

### 1. Generate Training Data
```bash
python main_collect.py setcover node_selection --ntrain 100 --nvalid 20 --ntest 20
```

### 2. Train a Model
```bash
python main_train.py node_selection setcover gnn
```

### 3. Test Performance
```bash
python main_test.py node_selection setcover gnn small
```

## Project Structure

```
rl4mip/
├── ml4co/
│   ├── DataCollector/      # Data generation and collection
│   │   ├── Branch_data/    # Branch decision data
│   │   ├── LNS_data/       # LNS trajectory data
│   │   └── Nodesel_data/   # Node selection data
│   ├── Trainer/            # Model training
│   │   ├── Branch_model/   # GNN, Symbolic, Hybrid models
│   │   ├── LNS_model/      # Contrastive, IL, RL models
│   │   └── Nodeselect_model/
│   └── Test/               # Evaluation environments
├── models/                 # Pretrained models
├── data/                   # Dataset storage
└── results/               # Experiment results
```

## Supported Methods

| Task | Methods | Description |
|------|---------|-------------|
| Node Selection | `gnn`, `ranknet`, `svm`, `symb` | Learn node priorities in B&B tree |
| Variable Branching | `gnn`, `symb`, `hybrid` | Select branching variable |
| LNS | `lns_CL`, `lns_IL`, `lns_RL`, `lns_GBDT` | Learn destroy-repair neighborhoods |

## Supported Problems

- **Set Cover**: Minimum set covering problem
- **Facilities**: Facility location problem
- **Independent Set**: Maximum independent set
- **Combinatorial Auctions**: Winner determination problem

## Training Custom Models

### Example: Train a GNN policy for facility location
```python
from ml4co.Trainer.MIPtrainer import MIPTrain

trainer = MIPTrain(model_dir='./models', data_dir='./data', device='cuda:0')
model_path = trainer.train(
    task='branch',
    problem='facilities', 
    method='gnn'
)
```

### Example: Collect expert demonstrations
```python
from ml4co.DataCollector.MIPdata import MIPData

collector = MIPData(problem='setcover', data_dir='./data')
collector.generate_instances(ntrain=100, nvalid=20, ntest=20)
collector.collect_branch_samples(train_size=100, valid_size=20, n_cpu=10)
```

## Advanced Usage

### Distributed Data Collection
```bash
python main_collect.py setcover lns_IL --lns_ntrain 500 --n_cpu 20
```

### Hybrid Neural-Symbolic Training
```bash
python main_train.py branch setcover hybrid
```

### Large-scale Testing
```bash
python main_test.py LNS setcover lns_CL large --time_limit 3600
```

## Requirements

- Python 3.8-3.11
- PyTorch 2.0+
- PySCIPOpt 5.0+
- PyTorch Geometric
- Ray (for distributed collection)
- See `environment_rl4mip.yml` for complete list

## License

MIT License

## Acknowledgments

This project builds upon [Ecole](https://github.com/ds4dm/ecole) for MIP environments and uses [PySCIPOpt](https://github.com/scipopt/PySCIPOpt) for solver integration.
