# Pretrained weights

`load_pretrained` rebuilds the recipe and loads its pretrained weights. `name`
is a subfolder on Hugging Face or a local folder with `config.json`,
`metrics.json`, and `model.safetensors`.

```python
from acorn import load_pretrained

result = load_pretrained("nlp21-acorn")
```

Weights repo: [`acorn-bci/acorn-weights`](https://huggingface.co/acorn-bci/acorn-weights).
Pass `repo_id` to use another. Sequence recipes (`offset36_ctc`) and time-bin
recipes (`offset36_gru`, `offset36_cebra`, etc.) both work.

Published pretrained models:

| `name` | recipe | dataset |
|---|---|---|
| `nlp21-acorn` | `offset36_ctc` | `nlp21` |
| `nlp21-acorn-noadv` | `offset36_ctc` | `nlp21` |

Scores are in the packs’ `metrics.json`.

Next: [Save and resume](save-and-resume.md)
