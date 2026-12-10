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

# Timeline
- 
# Papers
- 

# Looping (removed from the method)
Kept here in case looping returns. Removed from `methods.tex` together with its training stage and parameters.

## Looped transformer
- A looped transformer passes the hidden states through the same layers several times, which increases the depth of computation without adding parameters. TODO cite: Dehghani et al., Universal Transformers (2019); Ouro.
- Looping the whole model is a large shift: the last layer's output is shaped for the output head and differs from what the first layer expects. Following *retrofitted recurrence*, the layers are split into a prelude, a looped block and a coda, and only the middle block is looped, since its inputs and outputs look alike. TODO cite: McLeish et al., Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence (NeurIPS 2025), arXiv:2511.07384.
- Proposal: a fixed number of loops R = 2, no adaptive halting. The shared adapter, active in every loop, teaches the model to accept the block's output as its input.
- Open: which layers form the prelude, block and coda. Starting point: first and last quarter of the layers as prelude and coda, the middle half looped.

## Key-value cache
- Every loop computes its own keys and values for each token at each layer of the block. In loop r, a token attends to the keys and values that earlier tokens produced in the same loop r, so the cache keeps a separate entry for every loop.
- For n tokens the cache stores 2 · (L_pre + R · L_loop + L_coda) · n · d_kv numbers. With R = 2 only the block's part doubles. In exchange, the stored page is complete in every loop: a task that reads the page in loop r finds the page's own loop-r keys and values, and nothing is recomputed.
- Open: sharing parts of the cache across loops. The Ouro authors reportedly keep only the last loop's cache for generated tokens at almost no loss, while sharing it for the prompt costs more than ten points on GSM8K; independent replications disagree. Could be considered for the short generated outputs, not for the page. TODO cite: Ouro; arXiv:2610.41825 (KV-cache error in looped LMs); Mixture-of-Recursions, arXiv:2507.10524.

## Where loops touched the rest of the method
- aLoRA limitation: the output tokens pass through all R loops and read the page again in every loop, which softens the fact that task adapters cannot change the page representation.
- Memory: the write-memory states after the last loop become the next read memory.
- Act/escalate classifier: reads the keys and values of the last loop.
- Model pruning: each layer of the block is used R times, so removing a unit affects every loop.

## Looping post-training stage
- If the base model was not pretrained with loops, the block must learn to accept its own output as input. The shared adapter is trained further on general multilingual text with two losses: next-token prediction, and the KL divergence between the looped model and the same model without loops (1:1). The base weights are frozen, so the unlooped model is a free teacher, and the KL loss keeps the looped model at least as good as the original.
- Curriculum: start with R = 1 (the original model) and increase the share of samples with R = 2 over training, as in retrofitted recurrence.
- Success criterion: the looped model beats the unlooped one on held-out text and on step accuracy; otherwise the loop does not pay for its cost.
- Skipped if the base model is natively looped, such as Ouro (2.6B); the shared adapter is then still needed for positions and page representation.
- Open: amount of text. Published conversions of pretrained models into looped ones used billions of tokens while training more than one adapter.

## Alternatives to looping
Training a looped model may need a lot of data. These options also give the model more reasoning on difficult steps, with less data or less computation at inference:
1. **Rationale as a training-only target.** The model learns two outputs from the same encoded page: the action, and a short rationale written by a larger model. At inference only the action is generated, so the rationale costs nothing. The description head could learn the rationale while the selection head learns the action. Distilling Step-by-Step reports that a 770M model trained this way outperformed few-shot PaLM 540B with 80% of the data. TODO cite: Hsieh et al., Distilling Step-by-Step (Findings of ACL 2023), arXiv:2305.02301.
2. **Chain of Draft.** When an explicit rationale is needed, the model writes only a few words per reasoning step. The authors report accuracy equal to or better than full chain-of-thought with as little as 7.6% of its tokens, but a later study reports a sharp drop on harder problems. Fits best as the compact format of a rationale generated only on uncertain steps. TODO cite: Xu et al., Chain of Draft (2025), arXiv:2502.18600; arXiv:2604.21764.
3. **Hidden chain of thought.** The model reasons in hidden states instead of text. Coconut feeds the last hidden state back as the next input but needs a multi-stage curriculum built from chain-of-thought data. CODI trains in a single stage: one model, acting as teacher with an explicit chain of thought and as student with continuous thoughts, is aligned at the hidden state of the answer token. It reports matching explicit chain-of-thought on GSM8K at GPT-2 scale with 3.1 times fewer reasoning positions. Results on harder tasks are mixed. TODO cite: Hao et al., Coconut (2024), arXiv:2412.06769; Shen et al., CODI (2025), arXiv:2502.21074; Deng et al., implicit CoT (2024), arXiv:2405.14838.

All three need rationales for the training steps. A larger model can generate them for the existing datasets; Aguvis and WebChain already include written reasoning.

## Parameters
| Parameter | Value |
|---|---|
| Prelude, block, coda | first and last quarter as prelude and coda, middle half looped† |
| Number of loops R | 2 |
| Adaptive halting | none |
| Key-value cache | separate per loop |
| Looping objective | next-token prediction and KL to the unlooped model, 1:1† |
