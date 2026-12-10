# Glossary

Terms used in `methods.tex`. The first column is the suggested term. The last column lists other names for the same thing found in the text, which are candidates for removal. Part 2 lists duplicates and terms with more than one meaning.

## Part 1: Terms

### Task and agent

| Term | Definition | Other names in the text |
|---|---|---|
| Web agent | The system that predicts the next browser action from an instruction and the current page state. | agent, model, personal assistant |
| Instruction ($I$) | The natural-language request from the user that defines what the agent should do. | user query, prompt |
| Session | One run of the agent on one instruction, from the first step until `finish` or escalation. | task, web task |
| Step ($t$) | One cycle in which the agent observes the page state $s_t$ and outputs one action. | — |
| Page state ($s_t$) | The agent's observation at step $t$, built from the DOM snapshot and the screenshot. | page, web page, website data |
| Action ($a_t$) | A single browser operation, given by its type, target element and arguments. | browser action |
| Action type ($\tau_t$) | The kind of action: `click`, `type`, `scroll`, `hover`, `press_key`, `select`, `drag`, `right_click`, `copy`, `paste`, `navigate_to`, `back` or `finish`. | — |
| Action arguments ($\alpha_t$) | Extra values an action type requires, such as text to type, scroll amount, key name or URL. | attributes, additional arguments |
| Target element | The node an action operates on. | target, target node, $v^*$ |
| Expansion | The output `expand [j]`, which adds the children of collapsed node $j$ to the input without acting in the browser. | expand |
| Escalation | Pausing the session and returning control to the user instead of executing the predicted action. | return control to the user |
| Risky action | An action that needs user approval, such as a payment, a login, submitting personal data or an irreversible action. | — |
| Description | Free text the agent generates about the page or one element, for example to answer a question about it. | natural language response |
| Accessibility (goal) | The agent runs locally on consumer hardware and keeps user data private. | — |
| Robustness (goal) | The agent handles websites in any language and of any complexity, and works with whichever input modalities are available. | robustness to the fidelity of the input |
| Selectivity (goal) | The agent spends computation only on the parts of the page that matter for the task. | — |

### Page capture

| Term | Definition | Other names in the text |
|---|---|---|
| Browser | Chromium controlled through Playwright, which loads pages and executes actions. | — |
| Viewport | The visible area of the browser window, fixed at 1280 × 800 px. | — |
| DOM (Document Object Model) | The tree of elements the browser builds from the HTML source and updates as scripts run. | — |
| DOM snapshot | The rendered DOM captured through CDP, giving each node its tag, attributes, text, parent, bounding box, computed style and interactivity. | snapshot, raw website snapshot |
| Chrome DevTools Protocol (CDP) | The browser interface used to capture the DOM snapshot. | — |
| Screenshot | An image of the viewport as the user sees it. | — |
| AX tree | The accessibility tree exposed by the browser; listed as an input in the problem formulation but not used elsewhere. | — |
| Bounding box ($b_v = (x, y, w, h)$) | The rectangle a rendered node occupies in viewport pixels. | box |
| Computed style | The final CSS values of a node after rendering; `display`, `visibility`, `opacity`, `cursor` and `background-image` are captured. | — |
| Tree parser | The component that rebuilds the tree from the flat snapshot arrays and attaches bounding boxes and computed styles. | parser |

### Tree pruning

| Term | Definition | Other names in the text |
|---|---|---|
| Element | An HTML element of the page as it exists in the DOM. | — |
| Node ($v$) | A vertex of the parsed or pruned tree, representing one element. | element |
| Tree pruning | Rule-based removal of nodes that carry no meaning for the user, applied before any learned model runs. | pruning |
| Pruned tree | The tree left after tree pruning, whose nodes are interactive or have direct content and each have a bounding box. | sparse tree, sparse representation, tree of elements, hierarchical graph, graph, embedded tree |
| Interactive element | An element that satisfies at least one interactivity rule. | interactible |
| Interactive mark | The attribute `data-interactible="true"` added to every interactive element. | — |
| Direct content | Property of an element that is or directly contains `img`/`video`/`canvas`/`audio`, contains non-empty text directly, or has a CSS background image. | carries content |
| Visible element | An element that satisfies all visibility rules. | — |
| Structural element | An element that is neither interactive nor has direct content and only serves layout. | purely structural element, wrapper, layout container |
| Non-content tags | Tags removed with their whole subtree, such as `script`, `style`, SVG and embedding tags. | — |
| Unwrap | Remove an element but keep its children, which take its place in the parent. | — |
| Single-child wrapper | A non-interactive element with exactly one child, no own text and no informative attribute. | — |
| Compacting | Merging a nested interactive element with its child into one node. | merge |
| Informative attribute | An attribute kept after pruning (`href`, `src`, `alt`, `title`, `aria-label`, `role`, `type`, `name`, `placeholder`, `value`, `action`). | kept attribute |
| Pruning error | A step whose ground-truth target element was removed by tree pruning. | — |

### Node embedding

| Term | Definition | Other names in the text |
|---|---|---|
| Node embedding ($h_v$) | The vector or vectors of size $d$ that represent one node in the decoder's input. | node vector, embedded tree |
| Serialized text ($x_v$) | A node written as its tag, informative attributes and direct text, e.g. `<a href="/cart">Cart (2)</a>`. | node text |
| Image crop ($c_v$) | The part of the screenshot inside a node's bounding box. | crop |
| Modality | One kind of node input: text or image. | — |
| Vector variant | Node representation in which each node becomes one vector with a 2D position. | — |
| Token variant | Node representation in which each node becomes a short sequence of decoder tokens with 3D positions. | — |
| Text embedding model | The model that maps serialized text to a vector $t_v$ (`nomic-embed-text-v1.5`). | — |
| Image encoder | The model that maps an image crop to a vector $i_v$ (`nomic-embed-vision-v1.5`). | image embedding model, vision transformer |
| Embedding size ($d_e$) | The output size of the embedding models, 768. | — |
| Minimum text length ($\ell_{\min}$) | The text length below which a node gets an image embedding. | — |
| Modality dropout | Randomly removing a node's image ($p_{\text{img}}$) or text ($p_{\text{txt}}$) during training so the model works with whatever is available. | — |
| Projector ($P$, $P_t$, $P_i$) | A small trained network that maps embedding vectors from size $d_e$ to the decoder's hidden size $d$. | projection |
| Positional embedding | The way the decoder is told where each input is located. | — |
| RoPE (rotary position embedding) | Positional embedding that rotates query and key dimensions by an angle proportional to position, so attention depends on relative distance. | rotary embedding |
| 2D-RoPE | RoPE in which half the dimensions are rotated by $x$ and half by $y$; used in the vector variant. | — |
| 3D-RoPE | RoPE with three dimension groups rotated by $x$, $y$ and the token index $k$ within the node; used in the token variant. | M-RoPE |
| Position grid | The fixed grid to which normalised screen coordinates are scaled before use as positions. | — |

### Decoder

| Term | Definition | Other names in the text |
|---|---|---|
| Base model | The pretrained decoder-only language model, frozen during training, at the core of the agent. | decoder, decoder transformer, language model, pretrained decoder, frozen decoder, shared model |
| Hidden size ($d$) | The vector size the base model works with. | — |
| Input sequence | The decoder input for one step: instruction, node embeddings, read memory, outputs and write memory, in this order. | — |
| Page encoding | The keys and values the decoder computes for the page, stored and reused by all tasks and across steps. | encoded page, stored page |
| Tree traversal | Reading the pruned tree from coarse to fine by expanding only the needed branches. | traversing hierarchical graph, graph exploration |
| Root | The document node; never shown to the model. | — |
| Leaf | A node without children. | — |
| Inner node | A node with children, whose subtree groups the elements below it. | — |
| Collapsed node | A node whose children are not shown and which stands for its whole subtree. | collapsed subtree |
| Level | A depth in the tree; the number of levels shown at the start depends on the number of elements. | depth |
| Task-specific weights | The adapters and output heads that belong to one model task. | task-specific components |
| LoRA (low-rank adapter) | A trainable low-rank update $\frac{\alpha}{r}BA$ added to a frozen weight matrix. | adapter |
| Rank ($r$), scaling ($\alpha$) | The inner dimension of a LoRA update and its scaling constant. | — |
| Shared adapter | The ordinary LoRA active for every token, adapting the base model to positions, looping and web pages. | — |
| Task adapter | An aLoRA used by one model task; there is a selection adapter and a description adapter. | selection adapters, description adapters |
| aLoRA (activated LoRA) | A LoRA that is switched on by an invocation sequence and changes only the tokens that follow it. | activated adapter |
| Invocation sequence | The short token sequence that activates a task adapter. | — |
| Output head | A separate output layer mapping the last hidden state to a distribution over the vocabulary. | head |
| Selection head | The output head that produces the action in the fixed action format. | — |
| Action format | The text form of an action, e.g. `click [14]`, `type [7] "usb-c cable"`, `expand [3]`. | — |
| Bound (constrained) decoding | Masking every token that cannot continue a valid output defined by a regular expression. | bound head |
| Description head | The output head that generates free text about the page or an element. | — |
| Node identifier ($j$) | A number assigned at random to each node so the selection head can name it. | identifier |
| Identifier vector ($u_j$) | A learned vector added to a node's input and used as the embedding of identifier token `[j]`. | — |
| Identifier token (`[j]`) | A vocabulary token that names node $j$ in a single output token. | — |
| Number of identifiers ($K$) | The size of the identifier set, which limits how many nodes can be in the input. | — |
| Set-of-Mark | Prior methods that draw numbered marks on screenshots so a model can name elements. | — |
| Looped transformer | A transformer that passes hidden states through the same layers several times. | looping |
| Retrofitted recurrence | Turning a pretrained model into a looped one by looping only its middle layers. | — |
| Prelude ($f_{\text{pre}}$) | The first layers, run once before the loop. | — |
| Looped block ($f_{\text{loop}}$) | The middle layers, run $R$ times. | block |
| Coda ($f_{\text{coda}}$) | The last layers, run once after the loop. | — |
| Number of loops ($R$) | How many times the looped block runs; fixed at 2. | — |
| Adaptive halting | Choosing the number of loops per input; not used. | — |
| KV cache | Stored keys and values of earlier tokens, kept separately for every loop. | key–value cache |
| Step-level memory | Memory tokens that carry information from earlier steps of the session. | memory |
| Memory tokens ($m$) | Learned vectors placed in the input sequence to hold the memory. | — |
| Read memory ($M^{\text{read}}_t$) | Memory tokens that bring information from the previous step. | — |
| Write memory ($M^{\text{write}}_t$) | Memory tokens at the end of the sequence whose last-loop states become the next read memory. | — |
| Initial memory | The learned read memory used at the first step. | — |
| RMT (Recurrent Memory Transformer) | Prior work that passes memory tokens between segments; the memory design follows it. | — |
| Act/escalate classifier | A separate classifier that reads the last-loop keys and values and outputs $p_{\text{esc}}$. | escalation classifier, classifier |
| Escalation probability ($p_{\text{esc}}$) | The classifier's estimate that the agent should escalate. | — |
| Escalation threshold ($\theta$) | The value of $p_{\text{esc}}$ above which the agent escalates. | threshold |

### Training

| Term | Definition | Other names in the text |
|---|---|---|
| Training stage | One phase of training that trains a defined group of components. | stage |
| Imitation learning | Training on recorded human demonstrations. | — |
| Reinforcement learning (RL) | Training in which the agent acts on its own and is rewarded for correct actions. | — |
| Teacher forcing | Feeding the true next input (children, page) regardless of the model's prediction. | — |
| Alignment stage | The first stage, which trains the projector, identifier vectors and shared adapter so the decoder can read nodes. | first training stage, aligning node embeddings with the decoder |
| Node reconstruction | Alignment objective: generate a node's serialized text from its embedding. | — |
| Spatial questions | Alignment objective: answer layout questions about the page by naming a node. | — |
| Oracle path | The sequence of expansions of the collapsed ancestors of the target, followed by the recorded action. | — |
| Expansion penalty ($\lambda$) | The reward penalty per expansion beyond the oracle path ($n_{\text{extra}}$). | penalty weight |
| GRPO | The proposed RL algorithm. | — |
| Looping post-training | The stage that teaches the looped block to accept its own output, using next-token prediction and KL to the unlooped model. | post-training looping behaviour |
| Curriculum | A schedule that increases difficulty over training (share of $R = 2$; task length). | — |
| Backpropagation through memory ($k$) | Passing gradients through the memory across at most the last $k$ steps. | — |
| Ground truth | The recorded action and target element of a step. | recorded action, $a^*$ |
| Step accuracy | The share of steps where the predicted action matches the ground truth. | — |
| Training datasets | Mind2Web, WebChain and WebLINX, recordings of multi-step web tasks. | — |
| Evaluation split | Data held out from all training stages. | — |

### Optimizations

| Term | Definition | Other names in the text |
|---|---|---|
| Node reuse | Keeping the embeddings and keys/values of unchanged nodes from the previous step instead of recomputing them. | reusing already encoded nodes |
| DOM identity | The browser's stable identifier of a node (`backendNodeId`), used to match nodes between steps. | — |
| Unchanged node | A matched node whose serialized text, bounding box and crop pixels are the same as in the previous step. | — |
| Unchanged prefix | The unchanged nodes placed first in the sequence, whose keys and values are read from the cache. | — |
| Model pruning | Removing whole units of the model (attention heads, feed-forward channels, layers) that contribute little. | pruning, structured pruning |
| Calibration set | Training data used to estimate the importance of units for model pruning. | — |
| Quantization | Storing weights with fewer bits; the base model uses 4-bit NF4 weights. | — |
| Adapter merging | Adding the shared adapter into the base weights after training. | — |
| Compression | Adapter merging, model pruning and quantization applied after training. | — |
| Recovery training | Further training of task adapters and heads on the compressed model, as in QLoRA. | — |

### Alternatives to looping (note box)

| Term | Definition | Other names in the text |
|---|---|---|
| Rationale | A short explanation of an action written by a larger model and used as a training-only target. | — |
| Chain of Draft | Reasoning written with only a few words per step. | — |
| Hidden chain of thought | Reasoning in hidden states instead of text (e.g. Coconut, CODI). | implicit reasoning, continuous thoughts |

## Part 2: Duplicates and collisions

### One concept, several names

| Concept | Names used | Suggested term |
|---|---|---|
| HTML item vs tree vertex | element, node (used interchangeably, e.g. "Each remaining element is encoded" in the overview) | *element* for the DOM, *node* after parsing |
| Tree after pruning | pruned tree, sparse tree, sparse representation, tree of elements, hierarchical graph, graph, embedded tree | pruned tree |
| Coarse-to-fine reading | tree traversal, traversing hierarchical graph, graph exploration | tree traversal |
| Pretrained language model | base model, decoder, decoder transformer, decoder-only language model, language model, frozen decoder, shared model | base model |
| Escalation component | act/escalate classifier, escalation classifier, classifier | act/escalate classifier |
| Content property | direct content, carries content | direct content |
| Kept attributes | informative attribute, kept attribute | informative attribute |
| Free-text output | description, natural language response | description |
| User request | instruction, user query, prompt | instruction |
| One run of the agent | session, task, web task | session |
| Action parameters | arguments, attributes ($\alpha_t$) | arguments |
| Browser capture | DOM snapshot, snapshot, raw website snapshot, website data | DOM snapshot |
| Image model | image encoder, image embedding model, vision transformer | image encoder |
| Interactivity | interactive, interactible (attribute name) | interactive |
| Task adapters | task adapters, selection adapter(s), description adapter(s) — singular and plural mixed | selection adapter, description adapter (singular) |
| Three-axis RoPE | 3D-RoPE, M-RoPE | 3D-RoPE |
| First training stage | alignment stage, first training stage, aligning node embeddings with the decoder | alignment stage |
| Layout-only elements | structural element, purely structural, wrapper, layout container | structural element |
| Embedding vs encoding | "encoding of elements" (introduction) means both node embedding and the decoder's keys/values | *node embedding* for embedding models, *page encoding* for decoder keys/values |

### One name, several concepts

| Name | Meanings | Suggestion |
|---|---|---|
| Pruning | tree pruning (removing DOM nodes) and model pruning (removing model units) | Always qualify: *tree pruning*, *model pruning* |
| Collapse | pruning rule 5 "collapse single-child wrappers" and the *collapsed node* of tree traversal | Rename rule 5, e.g. "Unwrap single-child wrappers" |
| Task | the user's web task and the model's tasks (selection, description, escalation) | *session* for the former, *model task* for the latter |
| Step | agent step, decoding step of the selection head, steps of the compression procedure | Keep *step* for the agent step; use *decoding iteration* and *phase* elsewhere |
| Head | output head and attention head (model pruning) | Always qualify: *output head*, *attention head* |
| Attributes | HTML attributes of an element and action attributes $\alpha_t$ | Use *arguments* for actions |
| Position | screen position of a node and position in the input sequence ("costs one position") | *screen position* vs *sequence position* |
| Stage | training stage and curriculum stage in memory training | *curriculum phase* for the latter |
| Merge | compacting nested elements and merging the adapter into weights | *compact* for elements, *merge* for adapters |
| Projection | projector output and attention query/key/value projections | *projector* for the input mapping |

### Other inconsistencies

- The problem formulation says the agent has two tasks; Section "Task-specific weights" lists three (select an action, describe the page, decide whether to escalate).
- The action list in the problem formulation omits `navigate_to` and `back`, which the table includes; `expand` appears in the action format but not in the table.
- The AX tree is listed as part of the page state but not used anywhere else.
