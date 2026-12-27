# MoRSD baseline

This directory adds the four-stage selection procedure from [MoRSD](https://github.com/Leon221220/MoRSD) to the HCOT baseline layout. The script implements accuracy filtering, rationale diversity selection, rationale-difficulty scoring, and final per-question selection. It is a data-selection baseline and does not run the subsequent SFT step.

Each input record should contain a question, a generated rationale, and a gold answer. The default field names are `question`, `rationale` (with fallbacks to `reasoning`, `prediction`, `response`, and `output`), and `answer` (with fallbacks to `gold_answer`, `gold`, and `final_answer`). Teacher correctness is read from `correct`. Field names can be changed with the CLI options.

Rationale difficulty follows the paper:

```text
RD = PPL(student answer | question + rationale) / PPL(student answer | question)
```

The script keeps only correct teacher candidates by default, removes highly similar rationales within each question using 3-gram Jaccard similarity until at most six remain, then keeps the three lowest-RD rationales per question. The student model is a local causal language model and is used only for scoring.

```bash
python select.py \
  --data_path teacher_candidates.jsonl \
  --output_path morsd_selected.jsonl \
  --diverse_output_path morsd_diverse.jsonl \
  --scores_output_path morsd_scores.jsonl \
  --model_name_or_path /path/to/qwen2.5-3b-base \
  --question_field question \
  --rationale_field prediction \
  --answer_field answer \
  --correct_field correct \
  --group_field row_id \
  --selected_per_group 3 \
  --max_per_group 6 \
  --local_files_only
```

For HCOT records with one candidate path per line, use the source question identifier in `--group_field`. If there is no identifier, the script groups by the normalized question text. Set `--keep_incorrect` to skip the accuracy stage when the input has no teacher correctness labels. All output records retain the original fields and add `rd_score`.

The original MoRSD experiments use a teacher to generate multiple rationales, a student model for RD scoring, and SFT on the selected records. Teacher generation and SFT remain separate so this baseline can consume HCOT, Superfiltering, or other candidate-generation outputs.
