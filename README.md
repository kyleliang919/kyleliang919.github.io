# Research Statement — Kaizhao Liang

**Efficient training and architectures for frontier models**

I work on making large models cheaper to train and more capable per unit of compute, through better optimizers, better architectures and hardware-aware implementation. I release these methods as open source, and at Microsoft AI I apply them to building frontier coding models end to end.

## Current Work: MAI Code

I am leading **MAI Code 2.1**, Microsoft's in-house coding model, from architecture design through post-training. Artificial Analysis [scored it 53 on its Coding Agent Index](https://x.com/ArtificialAnlys/status/2131058213025894543), 14 points above MAI Code 2 and level with GPT-6.2 Astra. Before that, I worked on [MAI Code 1 Flash](https://microsoft.ai/news/introducingmai-code-1-flash/) and [MAI Code 2 and MAI Code 2 Flash](https://microsoft.ai/models/mai-code-2/), which power GitHub Copilot.

Building a model end to end is where my research threads meet. The architecture decides what is cheap to train and serve. The optimizer decides how far a compute budget goes. Post-training decides how well the model works as an agent on long software-engineering tasks.

## Research Themes

### 1. Optimizers that are safe by construction

Small, principled changes to an optimizer's update rule can buy large, free speed-ups. I look for changes that are one line of code, add no hyperparameters and come with convergence guarantees.

| Work | Key idea | Impact |
| :-- | :-- | :-- |
| [**Cautious Optimizers**](https://arxiv.org/abs/2411.16085) (ICLR 2026) | Mask update coordinates that disagree with the current gradient; one line for any momentum optimizer | Up to 1.47× speed-up on Llama and MAE pretraining; adopted by Hugging Face Transformers and timm; [400+ ★](https://github.com/kyleliang919/C-Optim) |
| [**Cautious Weight Decay**](https://arxiv.org/abs/2510.12402) (ICLR 2026) | Apply weight decay only to coordinates whose sign matches the optimizer update | Drop-in for AdamW, Lion and Muon with no new hyperparameters; preserves the original loss; improves final loss and accuracy from million- to billion-parameter scale |
| [**Online Subspace Descent**](https://arxiv.org/abs/2408.12857) (NeurIPS 2024) | Low-rank gradient updates via online PCA, with no SVD | LLM pretraining on an RTX 4090 with lower perplexity than the previous state of the art; provable convergence |
| [**Lion Secretly Solves Constrained Optimization**](https://arxiv.org/abs/2310.05898) (ICLR 2024) | A Lyapunov function for Lion and the broader Lion-K family | Shows Lion with weight decay solves an ℓ∞-bound-constrained problem |
| [**Distributed Lion**](https://arxiv.org/abs/2404.00438) (NeurIPS 2024) | Workers exchange only binary (sign) updates | Close to Lion and AdamW quality at a fraction of the communication bandwidth |
| [**Super Muon**](https://github.com/kyleliang919/Super_Muon) (open source) | Run Muon's Newton–Schulz step on local shards | Muon under tensor parallelism without an all-gather; a binary-communication variant (Mu-Lion) |

### 2. Efficient architectures and inference

Four and a half years at SambaNova Systems, building training and inference on dataflow accelerators, shaped a *software–hardware co-design* view: an architecture is only efficient if it maps well onto the hardware that runs it.

| Work | Key idea | Impact |
| :-- | :-- | :-- |
| [**Pixelated Butterfly**](https://arxiv.org/abs/2112.00029) (ICLR 2022) | Butterfly-based structured sparsity that is fast on real hardware | 2.5× faster ViT, GPT-2 and MLP-Mixer training on ImageNet and WikiText-103; adopted by Cerebras and SambaNova |
| **Composition of Experts** (IEEE Micro) | Route each request to one of many expert models served from a single SN40L node | Foundation of SambaNova's Samba-1 |
| **Fast inference at SambaNova** | Speculative decoding and structured sparsity on dataflow hardware | Contributed to batch-1 Llama 3 inference at 1,000+ tokens/s |

### 3. Memory, recurrence and adaptive compute

My recent writing connects optimizers to architectures.

- [**Your Linear Layers are Secretly Fast Weights**](https://kyleliang919.github.io/The_Ultimate_Fast_Weights/): a linear layer trained by gradient descent is already a fast-weight memory, and its update amounts to linear attention over the training data. Read this way, an optimizer's update rule is a memory-write rule, which suggests models that keep learning while they generate.
- **Design Memory Mechanism from Optimizers**: deriving memory mechanisms for sequence models from optimizer update rules.
- [**What if a Transformer could think twice?**](https://x.com/KyleLiang5/article/2078543088419840292): looped transformers that reuse their layers to spend more compute on each token.

## Future Directions

1. **Self-improving coding agents.** Post-training that lets agents learn from their own long-horizon software-engineering trajectories, closing the loop between what an agent experiences and what it learns.
2. **Learning at inference time.** Turning the fast-weight view of optimizers into architectures that update their memory as they generate, for continual learning without a separate fine-tuning step.
3. **Adaptive depth and hybrid architectures.** Looped models and hybrids of attention and linear attention that spend compute where a problem needs it.
4. **Optimizers at frontier scale.** Muon-family and cautious updates that hold up under tensor and data parallelism, with communication that stays cheap.

## Why It Matters

Each efficiency gain compounds. Training methods that fit on consumer GPUs let students, startups and independent researchers explore frontier-scale ideas. Savings in memory, compute and communication cut the energy cost of every model trained. Open-source releases put these methods into the tools practitioners already use, such as Hugging Face Transformers and timm.
