# Proposed Method — Summary

Sources, in priority order: `excalidraw/Untitled-2026-12-01-2135.excalidraw`,
`thesis/` (`methods.tex`, `problems.tex`, `notes.md`) and
`docs/model-specification.md`. Statements marked *(inferred)* do not appear in
any source; they are my reading of the notes.

## Goal

I propose a small, local, multilingual web agent that is **accessible** (safe
and small), **robust** (independent of page fidelity) and **selective**
(efficient). Given an instruction and the current page, the agent predicts the
next action and its target element, or hands control back to the user.

## Pipeline

1. **Page to tree.** I parse the DOM into a tree, prune it by rules and select
   candidate nodes heuristically. The selection must be verifiable; the notes
   mention mechanistic interpretability as a possible tool.
2. **Node embedding.** I embed each node from its text, using the LLM
   tokenizer, and from its image crop, using a fine-tuned vision encoder and a
   trained projector. A 2D positional embedding encodes the node's location on
   screen.
3. **Decoder.** The decoder is a pretrained decoder-only LLM whose layers are
   looped, probably twice. Its weights stay frozen, and the model is quantized
   and pruned. I train only task-specific LoRA adapters and output heads.
4. **Tree browsing.** The decoder can request a tree branch to be unpacked;
   the branch is then added to its input. *(inferred: this is a coarse-to-fine
   search. The model first sees collapsed subtrees and expands only the
   branches it asks for, so most nodes are never encoded.)*
5. **One encoding, several outputs.** I encode the page once and reuse the
   encoding with different adapters:
   - Selection adapters feed a **bound output head**. It can emit only valid
     tokens, that is, existing candidates and allowed actions, so it cannot
     select an element that does not exist.
   - Selection adapters also feed an **act/escalate classifier**, a small
     model that reads the KV cache and outputs a score between 0 and 1. A high
     score hands control to the user.
   - Description adapters feed a **description head** that outputs free text.
     *(inferred: it describes a node or branch, or answers questions about the
     page without encoding it again.)*
6. **Step memory.** Following the Recurrent Memory Transformer, I write memory
   tokens at the end of the sequence and read them at the start of the next
   step. These tokens carry history between steps.
7. **Diff loop.** After the action runs, I compare the new page with the
   previous one and replace only the changed nodes in the sequence. Unchanged
   embeddings are reused.

## Training

The thesis outline lists the stages: post-train tree exploration and looping,
fine-tune the adapters and heads for each task, post-train the memory on
multi-step data and train the act/escalate classifier. The datasets and the
supervision signal are not yet chosen.

## Open questions

- A single action can change most of the page, which limits what the diff
  loop saves. The notes ask whether computation can be reduced further.
- The notes do not say what the description head is for.
- The diagram names CLIP as the vision encoder, but the specification proposes
  `embeddinggemma-2` or `nomic-embed-vision-v1.5` with a linear or Q-Former
  projector.

## Changes from `model-specification.md`

- Separate output heads replace the single structured head.
- Memory tokens replace the high-level history of page states.
- Tree browsing is new; the specification treats the page as a flat list of
  candidates.
