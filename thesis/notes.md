# Goals
Agent should be "**accessible** (safe, small)", "**robust** (fidelity-agnostic)", and "**selective** (efficient)".
- **Background**, related work, error analysis
- **Multilingual data**  <-- robust
- **Candidate selection** <-- fidelity-agnostic (robust, selective)
- **Generate embeddings**  <-- multimodal (selective)
- **Transformer**/decoding/multi-objective attention/UNet/coarse-to-fine  <-- fast (selective)
- **Bound output head** w/ act/escalate  <-- safe (accessible, robust)
- **Quantization/pruning**  <-- small (accessible, selective)
- **Evaluation** <-- small, fast (accessible, selective)

# Method structure
![image](../images/excalidraw.png)

# Looping
Kept here in case looping returns. Issue: requires too much data and computation.

## Looped transformer
- A looped transformer passes the hidden states through the same layers several times, which increases the depth of computation without adding parameters. 

## Alternatives to looping
Training a looped model may need a lot of data. These options also give the model more reasoning on difficult steps, with less data or less computation at inference:
1. Rationale as a training-only target.  Hsieh et al., Distilling Step-by-Step, arXiv:2305.02301
2. Chain of Draft.  Xu et al., Chain of Draft (2025), arXiv:2502.18600
3. Hidden chain of thought. Hao et al., Coconut (2024), arXiv:2412.06769; Shen et al., CODI (2025), arXiv:2502.21074; Deng et al., implicit CoT (2024), arXiv:2405.14838.

# Timeline
## September
- Implemented page_extractor, action_predictor using OpenRouter and local Qwen

## October
- Read a book on writing - The Craft of Scientific Writing by Michael Alley
- Decided to integrate more hierarchical approaches. Namely sparse to dense, similar to medical imaging
- Implemented eval_pipeline, snapshot_archiver

## November
- Running experiments using Hydra, wandb tracking
- Module to download and import Mind2Web, WebChain, WebLINX, Arguvis
- Support chain of thoughts annotation
- Converted all datasets to parquet, import took too long

## December
- Datasets split into single-step and multi-step
- Pruning simplified
- Browser split into separate module, uses FastAPI
- Scripts for pruning visualisation and stats
