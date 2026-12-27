# Third-party source attribution

The `vendor/` directory contains source snapshots used by the baseline adapter.

- `vendor/LCoT2Tree` comes from `GangweiJiang/LCoT2Tree` at commit `0681bc5b83008ea7d492deec5cea524692825a0f`.
- `vendor/LLM-MindMap` comes from `Eric2i/LLM-MindMap` at commit `f8bc8e7ee04a216e8de58c6ba3be8bab3443a806`.
- `vendor/LLM-StructReasoning-EMNLP26` comes from `BanfiTommasoFelice/LLM-StructReasoning-EMNLP26` at commit `183942d79fb6b7f166ae71dc1fc97154d9d0ad19` and includes its upstream `LICENSE` file.

The project adapter in `methods.py` only connects these implementations to the repository's JSONL experiment runner. It does not change the ownership or licensing terms of the upstream source. Check each upstream repository before redistributing a modified snapshot.
