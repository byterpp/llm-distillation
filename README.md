# llm-distillation

[Polski](README.pl.md)

[![tests](https://github.com/byterpp/llm-distillation/actions/workflows/tests.yml/badge.svg)](https://github.com/byterpp/llm-distillation/actions/workflows/tests.yml)

Qwen3-0.6B with 8 or 14 of its 28 layers removed, then taught to behave like the original again. The smaller models
keep the original file format, so my own inference server,
[tinfer](https://github.com/byterpp/llm-inference-engine), runs them without changes.

Everything runs on one desktop graphics card (RTX 4070 SUPER, 12 GB) in plain PyTorch: no `transformers`, no training
framework.

![Same next token as the teacher](docs/quality.png)

## Results

The **teacher** is the original model, a **student** is a smaller one. "Same next token" is how often the student's most
likely next token equals the teacher's, on text about topics that were not used for training.

| model | layers | weights | same next token | perplexity on real text (lower is better) | quiz EN | quiz PL | tokens/s: 1 / 16 users |
|---|---|---|---|---|---|---|---|
| teacher | 28 | 596 M | 100% | 13.5 | 23/25 | 13/25 | 228 / 2,085 |
| layers removed, no training | 20 | 470 M | 51% | 39.8 | 19/25 | 12/25 | 294 / 2,791 |
| **distilled** | 20 | 470 M | **80%** | **22.1** | **23/25** | 12/25 | 294 / 2,734 |
| layers removed, no training | 14 | 376 M | 21% | 623 | 13/25 | 8/25 | 378 / 3,678 |
| trained on text only (control) | 14 | 376 M | 60% | 95.7 | 22/25 | 12/25 | 374 / 3,622 |
| **distilled** | 14 | 376 M | **74%** | **40.4** | 20/25 | 10/25 | 370 / 3,559 |

- **Removing layers alone breaks the model.** With half of them gone it writes garbage.
- **Distillation brings most of it back.** With 20 layers: 21% fewer weights, 31% more tokens per second for 16 users
  and the same English quiz score, but perplexity goes from 13.5 to 22.1.
- **With 14 layers** the model has 37% fewer weights and is 71% faster, and it is clearly worse.
- **Following the teacher beats only reading text**: 74% against 60%, perplexity 40 against 96, from the same start, the
  same data and the same number of steps.

**Read with care:**
- **The answers are worse than the table suggests.** Decoded greedily, the students often repeat a sentence over and
  over. [`results/samples.md`](results/samples.md) has every model's answer to six questions, unedited.
- **The quiz does not show that distillation teaches more.** The text-only model scored higher than the distilled one
  (22 against 20 of 25 in English). With 25 questions per language a difference of one or two answers is noise. The
  text-only model also learned from text written by a bigger model, Qwen3-1.7B.
- **Polish is weak to begin with**: the teacher gets 13 of 25, where guessing gives about 6.
- "Same next token" is close to what distillation optimises. Perplexity and the quiz are not.
- "Real text" means the descriptions of installed Python packages: English, technical.
- One desktop, one training run per model, one random seed. Speed is the median of 3 runs on a warmed-up engine.

![Speed on the engine](docs/speed.png)

## How it works

1. **Training text.** Qwen3-1.7B, running on tinfer, writes 8 million tokens in Polish and English: answers to requests
   and continuations of openings. Another 290 thousand, on different topics, are held out.
2. **Choosing layers.** One layer is removed at a time, always the one whose absence changes the teacher's output least
   (KL divergence). The first layer stays. The middle goes first: all 8 layers removed for the 20-layer student are
   between 7 and 15.
3. **Distillation.** The student starts as a copy of the teacher without those layers. Each step pulls it towards
   - the teacher's probabilities for the next token (KL divergence), and
   - the hidden state of the teacher layer that each of its layers was copied from (squared error relative to its size).

   Embeddings stay frozen. 3,000 steps of 16 × 384 tokens, AdamW, bf16, warm-up then cosine.
4. **Control.** The same start, data and steps, but only the ordinary next-token loss and no teacher.
5. **Measuring.** Agreement with the teacher on held-out topics, perplexity on real text, a quiz of 50 four-way
   sentence endings ([`distill/quiz.py`](distill/quiz.py)) and speed on tinfer.

![Removing layers](docs/layers.png)

![Recovery during training](docs/training.png)

Two things make it fit in 12 GB: scores for all 151,936 tokens are computed 512 positions at a time and recomputed in
the backward pass, and the layers use gradient checkpointing.

On this card, writing the text takes about an hour and a half, and each training run from 35 minutes (text only) to two
hours (20 layers, with other programs using the card).

## Running it

Needs Python 3.10+, PyTorch with CUDA and tinfer with the Qwen3-0.6B and Qwen3-1.7B weights (see
[its README](https://github.com/byterpp/llm-inference-engine#quick-start)). The commands expect the
`llm-inference-engine` folder next to this one.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ../llm-inference-engine
pip install -e ".[dev]"

python -m distill data                              # Qwen3-1.7B writes the training text
python -m distill prune                             # chooses the layers, saves models/pruned-20 and pruned-14
python -m distill train --layers 20
python -m distill train --layers 14
python -m distill train --layers 14 --mode text     # the control
python -m distill eval models/pruned-20 models/pruned-14 models/kd-20 models/kd-14 models/text-14
python -m distill charts

tinfer chat models/kd-20                            # talk to a student
pytest
```

The tests use a tiny random model, so they need neither weights nor a graphics card.

## Limitations

- Only Qwen3: the model code implements that architecture.
- Layers are removed, not made narrower, and the embeddings (156 M weights) stay, so half the layers is not half the size.
- All training text comes from a Qwen model, none was written by people.
- An interrupted training run starts again from the beginning.
- Compare weights, not file sizes: the original file also stores a second copy of the embeddings as its output layer.

## Licence

MIT. The Qwen3 weights are Apache 2.0 (Alibaba Cloud). Neither weights nor generated text are in this repository.
