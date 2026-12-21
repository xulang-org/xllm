# References & Acknowledgments

> **Maintenance Rule**: This file is audited and updated before every release (and whenever new algorithms, papers, protocols, or technical standards are introduced).

`xllm` (`github.com/xulang-org/xllm`) builds on foundational research in Transformer architectures, efficient attention and KV caching, quantization, multimodal vision-language models, tokenization, and post-training optimization.

## Core Architectures & Attention

- **Transformer**: Ashish Vaswani et al. (NeurIPS 2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) — `main.xu`, `models/`.
- **RoPE & YaRN Context Extension**: Jianlin Su et al. (2021), [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864); Bowen Peng et al. (ICLR 2024), [*YaRN: Efficient Context Window Extension of Large Language Models*](https://arxiv.org/abs/2309.00071) — `main.xu`, `models/`.
- **RMSNorm & SwiGLU**: Biao Zhang & Rico Sennrich (NeurIPS 2019), [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467); Noam Shazeer (2020), [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202) — `mt/`, `gpu_metal/`.
- **Grouped-Query Attention (GQA)**: Joshua Ainslie et al. (EMNLP 2023), [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245) — `models/`.
- **Multi-head Latent Attention (DeepSeek-V2 MLA)**: DeepSeek-AI (2024), [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434) — `models/`.
- **Sparse Mixture-of-Experts (MoE)**: Noam Shazeer et al. (ICLR 2017), [*Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*](https://arxiv.org/abs/1701.06538); Albert Q. Jiang et al. (2024), [*Mixtral of Experts*](https://arxiv.org/abs/2401.04088) — `models/`.
- **Selective State Space Models (Mamba)**: Albert Gu & Tri Dao (2023), [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752) — `models/`.

## Inference, Memory & Quantization

- **Online Softmax & FlashAttention**: Maxim Milakov & Natalia Gimelshein (2018), [*Online Normalizer Calculation for Softmax*](https://arxiv.org/abs/1805.02867); Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré (NeurIPS 2022), [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135) — `mt/`, `gpu_metal/`.
- **PagedAttention**: Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. (ACM SOSP 2023), [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://doi.org/10.1145/3600006.3613165) — `main.xu`.
- **Speculative Decoding**: Yaniv Leviathan, Matan Kalman, Yossi Matias (ICML 2023), [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192); Charlie Chen et al. (2023), [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) — `main.xu`.
- **Low-Bit LUT-GEMM (T-MAC)**: Jianyu Wei, Shijie Cao, Ting Cao, Lingxiao Ma, Lei Wang, Yanyong Zhang, Mao Yang (ACM EuroSys 2025), [*T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge*](https://doi.org/10.1145/3689031.3696099) ([arXiv:2407.00088](https://arxiv.org/abs/2407.00088)) — `quantize/mod.xu`, `mt/`.

## Post-Training & Alignment

- **LoRA**: Edward J. Hu et al. (ICLR 2022), [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) — `main.xu`.
- **AdamW**: Ilya Loshchilov & Frank Hutter (ICLR 2019), [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) — `main.xu`.
- **PPO, DPO & GRPO**: John Schulman et al. (2017), [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347); Rafael Rafailov et al. (NeurIPS 2023), [*Direct Preference Optimization*](https://arxiv.org/abs/2305.18290); Zhihong Shao et al. (2024), [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300) — `main.xu`.
- **Knowledge Distillation**: Geoffrey Hinton, Oriol Vinyals, Jeff Dean (2015), [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531) — `main.xu`.

## Vision-Language, Tokenization & Constrained Decoding

- **Vision Transformer (ViT) & LLaVA**: Alexey Dosovitskiy et al. (ICLR 2021), [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929); Haotian Liu et al. (NeurIPS 2023), [*Visual Instruction Tuning*](https://arxiv.org/abs/2304.08485) — `vision/mod.xu`.
- **SentencePiece & Byte-Pair Encoding (BPE)**: Taku Kudo & John Richardson (EMNLP 2018), [*SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing*](https://arxiv.org/abs/1808.06226); Rico Sennrich, Barry Haddow, Alexandra Birch (ACL 2016), [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909) — `main.xu`, `gbnf/mod.xu`.
