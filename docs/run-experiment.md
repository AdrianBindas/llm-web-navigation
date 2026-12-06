# Experiment Runner
## Purpose
Experiment runner is a module based on Hydra and Omegaconfig for maximum configuration over transformers/pytorch. The aim is to abstract running experiments into reusable config and leverage wandb logging and artifact storage.
Uses only Python with PyTorch and Transformers libraries with data imported from dataset_import module.

## Requirements
- Experiment runner supports loading data (pruned element trees) processed by dataset_import module.
- Both training and evaluation will be supported
- Training is currently out of scope.

### Evaluation
