"""Budget-constrained grouping of V4 Math-CoT graphs. No LLM calls."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from build_dag import (build_candidate_proofs, enumerate_candidate_paths,
                       enumerate_reasoning_routes, validate_dependencies,
                       validate_semantic_nodes)

BOUNDARY = re.compile(r"\b(?:alternatively|another (?:approach|solution)|instead|"
                      r"case \d|backtrack|mistake|correction|verify|verification|"
                      r"check|recheck)\b|检验|验证|另解|分情况", re.I)
CONTINUE = re.compile(r"\b(?:substitut\w*|simplif\w*|hence|thus|therefore|"
                      r"so|combining|since|solving|evaluat\w*)\b|化简|代入", re.I)


def read_rows(dataset):
    for group in ("verified", "review"):
        with (dataset / "03_dag_functional_v4" / (group + ".jsonl")).open(encoding="utf8") as stream:
            for line in stream:
                yield group, json.loads(line)


def source_roles(dataset):
    roles = {}
    with (dataset / "02_rewrites/math-cot-three-way.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            for tier, rewrite in row["rewrites"].items():
                steps = (rewrite.get("response") or {}).get("steps") or []
                roles[row["row_id"], tier] = {f"s{index}": step["type"]
                                              for index, step in enumerate(steps, 1)}
    return roles


def project(path, owner):
    return tuple(owner[key] for pos, key in enumerate(path)
                 if not pos or owner[key] != owner[path[pos - 1]])


def options(graph, roles):
    meta = graph["construction"]
    nodes = {node["id"]: node for node in graph["nodes"][1:-1]}
    parents = meta["dependency_pass"]
    endpoints = set(meta["answer_support_nodes"])
    fixed = {key for key, node in nodes.items()
             if any(roles.get(source) == "check" for source in node["source_ids"])
             or BOUNDARY.match(node["text"])}
    explains = {key for key, node in nodes.items()
                if all(roles.get(source) == "explain" for source in node["source_ids"])}
    original_map = meta["original_to_compact"]
    alternatives = []
    for target, relation in meta["original_dependency_labels"].items():
        if relation["kind"] == "OR" or (relation["kind"] == "UNKNOWN" and relation["evidence"] == "annotation"):
            alternatives.append({original_map[key] for key in [target, *relation["parents"]]})
    proof_sets = [set(proof["node_ids"]) for proof in graph["candidate_proofs"]]
    proof_union = set().union(*proof_sets)
    links = [(parent, key) for key in nodes for parent in parents[key]]
    siblings = {frozenset((left, right)) for sources in parents.values()
                for left in sources for right in sources if left != right}
    groups = [(key,) for key in nodes]
    peak = 0
    while len(groups) > 2:
        choices = []
        for index, (left, right) in enumerate(zip(groups, groups[1:])):
            merged = left + right
            members = set(merged)
            if members & fixed or set(left) & endpoints or any(len(branch & members)>1 for branch in alternatives):
                continue
            if any(members & proof and (members - proof) & proof_union and not (members - proof) <= explains
                   for proof in proof_sets):
                continue
            length = sum(len(nodes[key]["text"]) + 2 for key in merged)
            if length > 3200:
                continue
            coupled = any(parent in left for child in right for parent in parents[child])
            parallel = any(frozenset((first, second)) in siblings for first in left for second in right)
            shared = any(set(parents[first]) == set(parents[second])
                         or set(parents[first]) & set(parents[second])
                         for first in left for second in right)
            if not (coupled or parallel or members & explains or shared or not members <= proof_union):
                continue
            reason = ("continuation" if coupled else "parallel_inputs" if parallel
                      else "explanation" if members & explains else "shared_context" if shared
                      else "auxiliary_context")
            cost = length + 160 * len(merged) + 450 * parallel
            cost -= 450 * bool(members & explains) + 240 * bool(CONTINUE.search(nodes[right[0]]["text"]))
            cost += 260 * sum(src in members and dst not in members for src, dst in links)
            choices.append((cost, index, reason))
        for cost, index, reason in sorted(choices):
            proposal = groups[:index] + [groups[index] + groups[index+1]] + groups[index+2:]
            owner = {key: group[0] for group in proposal for key in group}
            owner.update(question="question", answer="answer")
            if any(len(proof)>1 and len({owner[key] for key in proof})<2 for proof in proof_sets):
                continue
            if links and all(owner[src] == owner[dst] for src, dst in links):
                continue
            projected = {project(path, owner) for path in graph["candidate_paths"]}
            arcs = {(owner[edge["source"]],owner[edge["target"]]) for edge in graph["edges"]
                    if owner[edge["source"]] != owner[edge["target"]]}
            ways = Counter(question=1)
            for dest in [group[0] for group in proposal]+["answer"]:
                ways[dest] = sum(ways[src] for src, child in arcs if child == dest)
            if ways["answer"] != len(projected):
                continue
            peak = max(peak,cost)
            yield peak, index, reason
            groups = proposal
            break
        else:
            break


def plan(dataset, targets):
    roles = source_roles(dataset)
    candidates = {tier: [] for tier in targets}
    paths, before = Counter(), Counter()
    for _, row in read_rows(dataset):
        tier = row["tier"]
        if tier not in targets:
            continue
        graph = row["reasoning_dag"]
        paths[tier] += 1
        before[tier] += len(graph["nodes"])-2
        for order, (cost, index, reason) in enumerate(options(graph, roles[row["row_id"], tier])):
            candidates[tier].append((cost, order, row["tag"], index, reason))
    decisions = {}
    for tier, target in targets.items():
        requested = max(0, before[tier] - round(paths[tier] * target))
        selected = sorted(candidates[tier])[:requested]
        print(tier, "available", len(candidates[tier]), "requested", requested,
              "expected mean", (before[tier]-len(selected))/paths[tier], flush=True)
        for cost, order, tag, index, reason in selected:
            decision = decisions.setdefault(tag, [])
            if order != len(decision):
                raise ValueError("Invalid merge order")
            decision.append((index, reason))
    return decisions


def rebuild(graph, decisions):
    if not decisions:
        return graph
    base = graph["construction"]
    clusters = [[node] for node in graph["nodes"][1:-1]]
    for index, reason in decisions:
        clusters[index].extend(clusters.pop(index+1))
    owner = {"question":"question", "answer":"answer"}
    nodes = []
    for number, parts in enumerate(clusters, 1):
        name = f"v{number}"
        owner.update({part["id"]: name for part in parts})
        nodes.append(dict(id=name, type="step", label="Reasoning "+name, order=number,
                          text="\n\n".join(part["text"] for part in parts),
                          source_ids=[key for part in parts for key in part["source_ids"]],
                          original_nodes=[key for part in parts for key in part["original_nodes"]],
                          v4_nodes=[part["id"] for part in parts]))
    sources = {f"s{pos+1}":None for pos in range(base["source_unit_count"])}
    units, mapping = validate_semantic_nodes(nodes, sources)
    if "\n\n".join(units.values()) != "\n\n".join(part["text"] for part in graph["nodes"][1:-1]):
        raise ValueError("Text coverage mismatch")
    deps = {key: [] for key in units}
    edges = {}
    for edge in graph["edges"]:
        start, end = owner[edge["source"]], owner[edge["target"]]
        if start == end or (start, end) in edges:
            continue
        edges[start, end] = dict(edge,source=start,target=end)
        if start in units and end in units:
            deps[end].append(start)
    validate_dependencies(deps, units)
    support = [owner[key] for key in base["answer_support_nodes"]]
    if len(set(support)) != len(support):
        raise ValueError("Endpoint collision")
    proofs = build_candidate_proofs(units, deps, support)
    for prior, proof in zip(graph["candidate_proofs"], proofs, strict=True):
        if tuple(proof["node_ids"]) != project(prior["node_ids"], owner):
            raise ValueError("Projected proof mismatch")
    selected = next(proof for proof in proofs if proof["candidate_id"] == base["selected_candidate"])
    result = dict(nodes=[graph["nodes"][0], *nodes, graph["nodes"][-1]],
                  edges=list(edges.values()), candidate_proofs=proofs,
                  selected_proof=dict(selected, proof_type="dependency_closed_subgraph",
                                      selection_method="mapped_original_selection",
                                      selection_reason="Retained original endpoint.",
                                      path=["question", *selected["node_ids"], "answer"]))
    result["candidate_paths"] = enumerate_candidate_paths(result)
    result["reasoning_routes"] = enumerate_reasoning_routes(result, support)
    if {tuple(path) for path in result["candidate_paths"]} != {
            project(path, owner) for path in graph["candidate_paths"]}:
        raise ValueError("Projected path mismatch")
    result["construction"] = dict(
        base, method="budget_v5", semantic_node_count=len(nodes),
        semantic_compression_ratio=round(len(nodes)/len(sources),4),
        source_to_semantic_mapping=mapping, answer_support_nodes=support,
        dependency_pass=deps, v4_to_v5=owner, v4_dependencies=base["dependency_pass"],
        v4_endpoints=base["answer_support_nodes"], budget_merges=decisions,
        max_group_nodes=None, max_group_chars=3200,
        original_to_compact={key: owner[value] for key,value in base["original_to_compact"].items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--middle", type=float, default=3)
    parser.add_argument("--hard", type=float, default=4)
    args = parser.parse_args()
    if args.output.resolve() == (args.dataset/"03_dag_functional_v4").resolve():
        parser.error("Choose a fresh directory for the output")
    targets = {"middle":args.middle, "hard":args.hard}
    decisions = plan(args.dataset, targets)
    args.output.mkdir(exist_ok=True, parents=True)
    totals = {tier:Counter() for tier in ("easy","middle","hard","overall")}
    with (args.output/"counts.csv").open("w",newline="",encoding="utf8") as counts, \
            (args.output/"verified.jsonl").open("w",encoding="utf8") as verified, \
            (args.output/"review.jsonl").open("w",encoding="utf8") as review:
        writer = csv.writer(counts)
        writer.writerow(["row_id","tier","before","after","input_sha256","v4"])
        for group, row in read_rows(args.dataset):
            old = row["reasoning_dag"]
            actions = decisions.pop(row["tag"], [])
            graph = rebuild(old, actions)
            row["reasoning_dag"] = graph
            before = len(old["nodes"])-2
            after = len(graph["nodes"])-2
            old_edges = sum(map(len,old["construction"]["dependency_pass"].values()))
            new_edges = sum(map(len,graph["construction"]["dependency_pass"].values()))
            if after>before or (old_edges and not new_edges):
                raise ValueError(row["tag"])
            for tier in (row["tier"], "overall"):
                totals[tier].update(paths=1, v4=before, after=after, changed=int(after<before),
                                    v4_edges=old_edges, edges=new_edges, single=int(after==1))
                totals[tier].update(reason for _,reason in actions)
            writer.writerow([row["row_id"],row["tier"],graph["construction"]["original_node_count"],
                             after,hashlib.sha256(row["prediction"].encode()).hexdigest(),before])
            print(json.dumps(row,ensure_ascii=False,separators=(",",":")),
                  file=verified if group=="verified" else review)
    if decisions:
        raise ValueError("Unmatched IDs")
    for tier, stats in totals.items():
        stats.update(mean_v4=stats["v4"]/stats["paths"], mean_v5=stats["after"]/stats["paths"])
        print(tier, dict(stats))
    (args.output/"summary.json").write_text(json.dumps(dict(targets=targets,statistics=totals),indent=2))


if __name__ == "__main__":
    main()
