# DEITA baseline

This directory adds the data-selection baseline from [DEITA](https://arxiv.org/abs/2312.15685) to the HCOT experiment layout. The implementation follows the released DEITA filter logic. It sorts examples by the product of complexity and quality scores, then applies iterative cosine-similarity filtering with the default threshold `0.9`.

The input is a JSON array or JSONL file. Each record must contain `instruction`, `input`, and `output`. Complexity and quality can be scalar fields or lists of turn-level scores. Embeddings are computed with a local causal language model by mean-pooling its last hidden state.

```bash
python select.py \
  --data_path scored.jsonl \
  --output_path selected.jsonl \
  --model_name_or_path /path/to/model \
  --data_size 6000 \
  --threshold 0.9 \
  --local_files_only
```

The released paper uses Evol-Complexity and Evol-Quality scores from a 2K seed set. This baseline accepts those scores as input so the scorer can be swapped without changing the selection procedure. It does not train the score predictors.

