# tiny-gpt-es

A small GPT written from scratch in PyTorch, trained on a Spanish text corpus on a single laptop GPU (RTX 4060 Laptop, 8 GB).

## Goal

Build every piece by hand (tokenizer, self-attention, transformer blocks, training loop) and then train the same model at 3-4 sizes to plot a scaling curve: validation loss vs. number of parameters.

## Status

Work in progress.

- [x] CUDA setup verified (`check_gpu.py` trains a linear model on the GPU)
- [ ] Spanish corpus and character-level tokenizer
- [ ] Bigram baseline
- [ ] Self-attention and transformer block
- [ ] Full model and text generation
- [ ] BPE tokenizer
- [ ] Scaling curve

## Setup

Requires Python 3.13, [uv](https://github.com/astral-sh/uv) and an NVIDIA GPU.

```
uv venv --python 3.13
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy
.venv\Scripts\python check_gpu.py
```
