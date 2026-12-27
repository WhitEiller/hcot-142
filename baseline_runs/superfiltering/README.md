# Superfiltering baseline

This directory adds the IFD selection baseline from [Superfiltering](https://arxiv.org/abs/2402.00530). It follows the official repository's selection rule and keeps examples with the largest IFD score. The weak filter model can be GPT-2 or any local causal language model.

The input uses Alpaca-style fields `instruction`, `input`, and `output`. The script computes

```text
IFD = mean_loss(output | instruction, input) / mean_loss(output | response_prefix)
```

and writes `ifd_score` into every record. It then keeps the highest-scoring examples by `--data_size` or `--sample_rate`.

```bash
python select_ifd.py \
  --data_path data.jsonl \
  --output_path selected.jsonl \
  --model_name_or_path gpt2 \
  --sample_rate 0.1 \
  --local_files_only
```

For the HCOT records, convert `question` to `instruction`, leave `input` empty, and use the generated reasoning plus final answer as `output`. The script does not perform teacher scoring or SFT.

