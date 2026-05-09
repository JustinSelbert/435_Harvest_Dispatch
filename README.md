# Harvest Dispatch: RL for Perishable Goods Routing

Reinforcement learning environment for routing trucks from harvest fields to
packinghouses, minimizing spoilage of perishable bins. Two experiments study
when and why RL outperforms a greedy combinatorial baseline (MIP/Hungarian
assignment).

## Problem

6 fields continuously produce bins of perishable produce. 5 trucks pick up
bins and deliver them to 3 packinghouses before they expire. The fleet is sized
so a near-optimal policy can deliver almost everything, but a careless policy
causes 20–40% spoilage, leaving meaningful room for RL to demonstrate its value.

Can MaskablePPO, trained from scratch, beat an optimal greedy one-step assignment
algorithm (Hungarian method)? And does making the problem structurally harder widen 
that gap?

## Acknowledgements

Justin Selbert wrote the code for the baseline models, the environment, the RL
training, and the evaluations. Claude Sonnet 4.6 generated and interwove code for 
logging, visualizations, and comments for clarity thoughout the codebase.

## Usage

Both experiments share the same interface. Run commands from inside the
relevant subdirectory (`unconstrained/` or `dock_constrained/`).

```bash
cd unconstrained/   # or dock_constrained/

# evaluate all heuristic baselines (no model needed, ~30 seconds)
python evaluate.py

# train a MaskablePPO agent
python train.py

# evaluate baselines + trained agent
python evaluate.py --rl

# regenerate all report figures (dock_constrained only)
cd dock_constrained/
python generate_figures.py
```

**Note:** Trained model weights (`models/best_model.zip`, `models/vecnorm.pkl`)
are not included in this repository due to file size. Run `train.py` to reproduce
them. Evaluation results in `results/` were produced from the canonical 2M-step
runs described in the experiment notes.
