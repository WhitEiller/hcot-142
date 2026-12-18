"""DAG-local adaptation of UmeanNever/RankSurprisalRatio, rsr_cal.py (Eq. 7)."""

import math
from functools import partial

from compute_dag_necessity import (
    clean_step,
    load_student,
    make_answer_nll,
    make_target_scorer,
    prepare_graph,
    score_file,
    score_graph,
    scoring_parser,
)


def rsr_metrics(logits, targets, rank_clip=100):
    """Use one-based competition ranks and natural-log surprisal, as in rsr_cal.py."""
    import torch

    rank_sums = []
    nll_sums = []
    for scores, labels in zip(logits.split(128), targets.split(128)):
        scores = scores.float()
        gold = scores.gather(1, labels[:, None])
        nll = torch.logsumexp(scores, dim=-1) - gold.squeeze(1)
        top = scores.topk(min(rank_clip, scores.size(1)), dim=-1).values
        ranks = (1 + (top > gold).sum(dim=-1)).clamp(max=rank_clip)
        rank_sums.append(ranks.sum())
        nll_sums.append(nll.double().sum())
    sum_rank = torch.stack(rank_sums).sum().item()
    sum_nll = torch.stack(nll_sums).sum().item()
    if not math.isfinite(sum_nll) or sum_nll < 0:
        raise ValueError("Invalid token surprisal")
    ratio = sum_rank / max(sum_nll, 1e-12)
    return {
        "tokens": len(targets),
        "avg_rank_clip": sum_rank / len(targets),
        "avg_surprisal": sum_nll / len(targets),
        "rsr": ratio,
        "L_i": 1.0 / (1.0 + ratio),
    }


def score_learnability(item, step_score, answer_nll, model_name, scope, rank_clip):
    question, answer, original, _ = prepare_graph(item, scope)
    if "necessity" not in item:
        item["necessity"] = {"model": model_name, **score_graph(item, answer_nll, scope)}
    necessity = item["necessity"]
    if necessity.get("model") != model_name or necessity.get("scope") != scope:
        raise ValueError("Necessity model or scope differs. Use matching settings or the raw DAG")
    if necessity.get("N") is None:
        raise ValueError(necessity.get("error", "Missing necessity score"))
    weights = necessity["nodes"]
    if weights.keys() != original.keys():
        raise ValueError("Necessity and DAG have different node IDs")

    steps = {key: clean_step(text, answer) for key, text in original.items()}
    parents = {key: set() for key in steps}
    for edge in item["reasoning_dag"]["edges"]:
        if edge["relation"] == "direct_dependency" and edge["target"] in parents:
            parents[edge["target"]].add(edge["source"])

    results = {}
    for key, text in steps.items():
        parent_ids = [source for source in steps if source in parents[key] and steps[source]]
        weight = weights[key]["N_i"]
        if not isinstance(weight, (float, int)) or not 0 <= weight <= 1:
            raise ValueError(f"Invalid necessity weight for {key}")
        result = {"parent_ids": parent_ids, "N_i": weight}
        if text:
            context = f"Problem:\n{question}\n\nReasoning:\n"
            context += "".join(steps[source] + "\n" for source in parent_ids)
            result.update(step_score(context, text))
        else:
            result.update(tokens=0, rsr=None, L_i=None)
        results[key] = result

    valid = [result for result in results.values() if result["tokens"]]
    if not valid:
        raise ValueError("No reasoning tokens after removing final answers")
    total_weight = math.fsum(result["N_i"] for result in valid)
    if total_weight:
        score = math.fsum(result["N_i"] * result["L_i"] for result in valid) / total_weight
    else:
        score = math.fsum(result["L_i"] for result in valid) / len(valid)
    return {
        "scope": scope,
        "rank_clip": rank_clip,
        "weighting": "necessity" if total_weight else "uniform_zero_weight",
        "nodes": results,
        "L": score,
    }


def main():
    parser = scoring_parser("Score DAG learnability using local Rank-Surprisal Ratio")
    parser.add_argument("--rank-clip", type=int, default=100)
    args = parser.parse_args()
    if args.rank_clip < 1:
        parser.error("--rank-clip must be positive")
    student = load_student(parser, args)
    step_score = make_target_scorer(*student, partial(rsr_metrics, rank_clip=args.rank_clip))
    answer_nll = make_answer_nll(*student)

    def score_item(item):
        return score_learnability(item, step_score, answer_nll, args.model, args.scope, args.rank_clip)

    score_file(args, score_item, "learnability", "L")


if __name__ == "__main__":
    main()
