# single_letter_transformers

Four small PyTorch decoders learn to spell Turkish colors one character at a time.
Use the same 35 words to explore how each model remembers earlier letters and how DeepSeek routes tokens to different experts.

[Open the training notebook](demo.ipynb) · [Try the tokenizer](#spell-a-color) · [Compare the models](#compare-the-models)

## Spell a color

For `mavi` (blue), the training example looks like this. Each target is one character ahead of its input.
The newline separates words and tells the sampler when to stop.

```text
input    \n  m  a  v  i
target    m  a  v  i  \n
```

Try the [character tokenizer](models/qwen3/tokenizer.py) from the repository root. This step uses only Python's standard library.

```bash
python3 - <<'PY'
from models.qwen3.tokenizer import CharTokenizer

tok = CharTokenizer.from_file("data/temiz_renkler.txt")
ids = tok.encode("mavi\n")
print(tok.vocab_size, ids)
print(repr(tok.decode(ids)))
PY
```

```text
29 [13, 1, 21, 9, 0]
'mavi\n'
```

The vocabulary comes from the characters in [the cleaned list](data/temiz_renkler.txt).
Here it contains 28 letters plus the newline. Changing the corpus can change the IDs.

## Train one model

The project pins [Python 3.13.3](.python-version) for pyenv. In a fresh Python environment, start JupyterLab from the repository root.

```bash
python3 -m pip install torch jupyterlab
jupyter lab
```

1. Open [`demo.ipynb`](demo.ipynb) and run the first code cell. It should find `deepseek3`, `gemma4`, `qwen3` and `qwen3_5`.
2. In a new cell, run `result = train_model("qwen3", steps=200)`. Look for the loss, a few samples and `models/qwen3/tiny_qwen.pt`. Expect rough spelling in a short run.
3. For the full comparison, run the loop under **Hepsini sırayla eğit** and the summary under **Özet tablo**. The loop replaces each model's checkpoint. It runs 3,000 steps per model and 5,000 for DeepSeek.

> The standalone `models/*/train.py` scripts look for `models/data/temiz_renkler.txt`.
> The checked-in file lives in `data/` at the repository root. The notebook reads that path directly.

Use the checkpoint you just trained to sample from a terminal at the repository root.

```bash
cd models/qwen3
python3 generate.py 20 0.7
```

The first argument sets the number of attempts. The second sets the temperature.
Try `1.0` for more variety. Blank samples are skipped. Only load checkpoints you trust.

## Compare the models

Start with [Qwen3's block](models/qwen3/block.py), then follow the links below to see how each decoder handles the same input.
Each directory keeps its own configuration, layers, tokenizer and sampling code. The models use PyTorch directly.

| Decoder | What to trace | Class and checkpoint in its directory |
| --- | --- | --- |
| [Qwen3](models/qwen3/) | [Grouped-query attention](models/qwen3/attention.py) shares key and value heads. Look for QK normalization and RoPE before attention, then SwiGLU in the feed-forward layer. | `TinyQwen` · `tiny_qwen.pt` |
| [Qwen3.5](models/qwen3_5/) | [Gated DeltaNet](models/qwen3_5/gated_deltanet.py) updates a fixed-size memory for three layers. The fourth uses full attention. | `TinyQwen35` · `tiny_qwen35.pt` |
| [Gemma](models/gemma4/) | [Five local layers and one global layer](models/gemma4/model.py) use different RoPE bases. Follow the scaled and per-layer embeddings, sandwich normalization and GeGLU. | `TinyGemma` · `tiny_gemma.pt` |
| [DeepSeek-V3](models/deepseek3/) | [MLA](models/deepseek3/mla.py) compresses keys and values. After the first dense layer, [the router](models/deepseek3/moe.py) selects two of four experts alongside a shared expert and adjusts a load-balancing bias. | `TinyDeepSeek` · `tiny_deepseek.pt` |

These are teaching implementations. They leave out large-scale details such as chunked DeltaNet execution, large expert pools and multi-token prediction.

<details>
<summary>Inspect a CPU run and interpret the loss</summary>

The saved [notebook output](demo.ipynb) shows how closely small models can reproduce this short list.
Uniform guessing across 29 tokens gives a loss of about 3.37. The last training batch measures fit to the training text.
There is no held-out set, and the models have different sizes and training budgets.

| Model | Parameters | Last recorded full-run loss | Sample words |
| --- | ---: | ---: | --- |
| Qwen3 | 19,552 | 0.1666 | vişne, mor, mavi, camgöbeği |
| Qwen3.5 | 41,960 | — | — |
| Gemma | 62,688 | 0.1527 | eflatun, camgöbeği, krem, şampanya |
| DeepSeek-V3 | 47,944 | 0.1667 | turkuaz, mor, gri, haki |

The saved Qwen3.5 output ends at step one. Run the comparison to fill that row.
Try looking up `veflatun` from the DeepSeek samples in the color list. The model can also invent spellings.

</details>

<details>
<summary>Switch architectures or change the data</summary>

The model directories reuse module names such as `config` and `model`.
The notebook clears these imports between runs. Restart the kernel when switching models by hand.
The last notebook cell defines `load_and_sample` for loading a matching checkpoint.

[The color cleaner](data/temizle_renkler.py) maps `I` to `ı` and `İ` to `i`, splits on whitespace and drops duplicates from [the raw colors](data/renkler.txt).
To rebuild the list, run `(cd data && python3 temizle_renkler.py)`.

For the larger [first-name exercise](data/isimler.txt), run `(cd data && python3 temizle_isimler.py)`.
Then call `train_model("qwen3", data_file="data/temiz_isimler.txt")` in the notebook.
Keep a copy of an earlier color checkpoint if you want to compare the two runs.

</details>

## Three more experiments

### Tokenize a phrase with BPE

[Byte-pair encoding](BPE_tokenize.py) starts with characters and repeatedly merges the most frequent adjacent pair.
Load the [saved vocabulary](bpe_ornek.json) from the repository root to see which chunks survived.

```python
from BPE_tokenize import BPETokenizer

tok = BPETokenizer.load("bpe_ornek.json")
ids = tok.encode("Nasreddin Hoca")
print([tok.itos[i] for i in ids])
print(tok.decode(ids))  # Nasreddin Hoca
```

[`bpe_test.ipynb`](bpe_test.ipynb) builds the vocabulary from [the original text](data/ornek_metin.txt), checks the round trip, measures compression and demonstrates saving and loading.
Encoding replays merges in order. An unseen character raises `KeyError`.

### Adapt a frozen decoder

[The LoRA exercises](lora/README.md) compare LoRA, rsLoRA, DoRA, VeRA and PiSSA.
Run `python3 lora/by_hand.py` with PyTorch to check the matrix arithmetic, or follow the [Turkish walkthrough](lora/lora_turkce_anlatim.md).
The [adapter registry](lora/base_model.py) selects which linear layers to wrap.
Its training scripts expect the cleaned first-name data and search for model directories beside `lora/`. This checkout stores those directories under `models/`.

### Turn a letter into a waveform

[The ACE-Step v1.5 exercise](acestep/README.md) uses a Turkish letter as an audio tag.
A planner predicts coarse codes, an FSQ bridge expands them, a diffusion transformer refines the latent signal and a small Oobleck VAE decodes the waveform.
From `acestep/`, run `python3 train.py` and then `python3 generate.py a` to trace the stages and write `out.wav`.
