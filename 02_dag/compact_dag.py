"""Coarsen existing Math-CoT DAGs by serial or joint-premise contraction."""
import argparse
import csv
import hashlib
import json
import re
from joint_dependencies import joint_groups
from collections import Counter
from pathlib import Path

from build_dag import (build_candidate_proofs, enumerate_candidate_paths,
                       enumerate_reasoning_routes, validate_dependencies,
                       validate_semantic_nodes)

BOUNDARY = re.compile(
    r"\b(?:check|verify|verification|recheck|alternatively|instead|contradiction|"
    r"case\s+\w+|another approach|correction|mistake|backtrack|sanity check)\b|"
    r"检验|验证|另一种|纠正|分情况", re.I)


NEW_GOAL = re.compile(
    r"^(?:next,?\s+)?(?:we (?:now )?)?(?:let\b|define\b|introduce\b|suppose\b|"
    r"consider\b|assume\b|to (?:prove|show|find|determine)\b|by (?:the )?\w+['’]s theorem|"
    r"设|定义|考虑|另取)", re.I)
CONTINUATION = re.compile(
    r"\b(?:substitut\w*|simplif\w*|expand\w*|evaluat\w*|rearrang\w*|factor\w*|"
    r"cancel\w*|multiplying|dividing|adding|subtracting|solving|therefore|thus|"
    r"hence|implies|so|gives|yields|because|since|equivalently|rounding)\b|"
    r"[=⇒≈]|代入|化简|整理|所以|因此", re.I)


def insert_merge(groups, parents, endpoints, blocked, labels, limits, keep_edge):
    consumers = {key: set() for key in parents}
    for child, links in parents.items():
        for parent in links:
            consumers[parent].add(child)
    result = []
    actions = {}
    for group in groups:
        head = group[0]
        key = head["id"]
        text = head["text"].strip()
        action = "insert"
        if result and len(group) == 1 and key not in blocked and not NEW_GOAL.search(text):
            previous = result[-1]
            members = {node["id"] for node in previous}
            previous_outputs = set().union(*(consumers[node] for node in members)) - members
            final_link = keep_edge and key in endpoints and not parents[previous[0]["id"]]
            length = len(text) + sum(len(part["text"]) + 2 for part in previous)
            if (key not in labels and not final_link and not members.intersection(blocked | set(endpoints))
                    and previous_outputs == {key} and set(parents[key]).issubset(members)
                    and len(previous) < limits[0] and length <= limits[1]
                    and CONTINUATION.search(text)):
                action = "merge_continuation"
        if action == "insert":
            result.append(list(group))
        else:
            result[-1].extend(group)
        actions[key] = action
        for sibling in group[1:]:
            actions[sibling["id"]] = "merge_joint_premise"
    return result, actions


COMBINE = re.compile(
    r"\b(?:combin\w*|substitut\w*|sum|difference|product|total|together|jointly|"
    r"subtract\w*|add\w*|multiply\w*|both|ratio|simultaneously|equating|system)\b|相加|相减|联立|代入", re.I)
OPERAND = re.compile(r"\\[a-zA-Z]+|[a-zA-Z](?:_\{?\d+\}?)?|\d+(?:\.\d+)?")


def common_calculation(premises, conclusion):
    def symbols(text):
        math = re.findall(r"\$([^$]+)\$", text)
        expression = " ".join(math) if math else re.sub(r"[A-Za-z]{2,}", " ", text)
        tokens = OPERAND.findall(expression)
        return set(tokens) - {"0", "1", "2", r"\frac", r"\cdot", r"\left", r"\right"}
    if not re.search(r"[=+\-×÷*/]|\\(?:times|cdot|frac)", conclusion):
        return False
    evidence = [symbols(text) for text in premises]
    combined = symbols(conclusion)
    distinctive = [group - set().union(*(other for idx, other in enumerate(evidence) if idx != pos))
                   for pos, group in enumerate(evidence)]
    return (all(symbols_used & combined for symbols_used in distinctive)
            and (COMBINE.search(conclusion) or "$" in conclusion))


def refine_groups(groups, parents, endpoints, blocked, labels, actions, explanations):
    consumers = {key: set() for key in parents}
    for child, inputs in parents.items():
        for source in inputs:
            consumers[source].add(child)
    result = []
    notes = {}
    nodes = {node["id"]: node for group in groups for node in group}
    shared = {}
    for target, label in labels.items():
        inputs = label["parents"]
        if (label["kind"] != "UNKNOWN" or label["evidence"] == "annotation"
                or target in blocked or set(inputs) & (blocked | set(endpoints))
                or any(consumers[source] != {target} for source in inputs)
                or any(set(parents[source]) != set(parents[inputs[0]]) for source in inputs)):
            continue
        if common_calculation([nodes[key]["text"] for key in inputs], nodes[target]["text"]):
            label.update(kind="AND", evidence="shared_formula")
            for source in inputs:
                shared[source] = target
    for group in groups:
        head = group[0]["id"]
        current = {node["id"] for node in group}
        if not result or current & blocked or head in labels:
            result.append(list(group))
            continue
        previous = result[-1]
        earlier = {node["id"] for node in previous}
        inputs = set().union(*(parents[key] for key in current)) - current
        outputs = set().union(*(consumers[key] for key in earlier)) - earlier
        length = sum(len(node["text"]) + 2 for node in previous + group) - 2
        if (earlier & blocked
                or len(previous) + len(group) > 7 or length > 1800):
            result.append(list(group))
            continue
        if (head in shared and all(shared.get(source) == shared[head] for source in earlier | current)
                and set(labels[shared[head]]["parents"]) == earlier | current):
            labels[shared[head]]["merged"] = True
            actions[head] = "merge_formula_inputs"
            previous.extend(group)
            continue
        if not inputs or not inputs <= earlier:
            result.append(list(group))
            continue
        attached_note = (len(group) == 1 and not consumers[head] and head not in endpoints
                         and set(group[0]["source_ids"]) <= explanations and len(inputs) == 1)
        final_link = current.intersection(endpoints) and not parents[previous[0]["id"]]
        serial = (outputs <= current and not earlier.intersection(endpoints) and not final_link
                  and not NEW_GOAL.search(group[0]["text"])
                  and (CONTINUATION.search(group[0]["text"])
                       or set(group[0]["source_ids"]) <= explanations))
        if attached_note:
            notes[head] = next(iter(inputs))
            actions[head] = "attach_explanation"
        elif serial:
            actions[head] = "merge_operation"
        else:
            result.append(list(group))
            continue
        previous.extend(group)
    return result, notes


def compact(graph, checks, max_steps=None, max_chars=None, mode="serial", annotations=None,
            keep_edge=True, explanations=None):
    refine = mode == "refined"
    if refine:
        mode = "functional"
    notes = {}
    if max_steps is None:
        max_steps = 5 if mode == "functional" else 3
    if max_chars is None:
        max_chars = 1200 if mode == "functional" else 600
    meta = graph["construction"]
    steps = [node for node in graph["nodes"] if node["type"] == "step"]
    original = {node["id"]: node["text"] for node in steps}
    parents = validate_dependencies(meta["dependency_pass"], original)
    children = Counter(parent for links in parents.values() for parent in links)
    endpoints = meta["answer_support_nodes"]
    groups = []
    blocked = set()
    for node in steps:
        key = node["id"]
        if checks.intersection(node["source_ids"]) or BOUNDARY.search(node["text"]):
            blocked.add(key)
        if mode in ("joint", "functional"):
            continue
        if groups:
            current = groups[-1]
            last = current[-1]["id"]
            length = sum(len(part["text"]) + 2 for part in current) + len(node["text"])
            if (last not in blocked and key not in blocked and last not in endpoints
                    and children[last] == 1 and parents[key] == [last]
                    and len(current) < max_steps and length <= max_chars):
                current.append(node)
                continue
        groups.append([node])

    if mode in ("joint", "functional"):
        groups, labels = joint_groups(steps, parents, endpoints, blocked, annotations or {},
                                      max_steps, max_chars)
        if mode == "functional":
            groups, actions = insert_merge(groups, parents, endpoints, blocked, labels,
                                           (max_steps, max_chars), keep_edge)
            if refine:
                before_refine = groups
                prior_actions = actions.copy()
                groups, notes = refine_groups(groups, parents, endpoints, blocked, labels,
                                              actions, explanations or set())
                def has_edge(parts):
                    owner = {part["id"]: index for index, group in enumerate(parts) for part in group}
                    return any(owner[source] != owner[target] for target in parents for source in parents[target])
                if not has_edge(groups) and has_edge(before_refine):
                    groups, actions, notes = before_refine, prior_actions, {}
                    for label in labels.values():
                        if label["evidence"] == "shared_formula":
                            label["merged"] = False
    mapping = {"question": "question", "answer": "answer"}
    merged = []
    for index, group in enumerate(groups, 1):
        key = f"v{index}"
        mapping.update({part["id"]: key for part in group})
        merged.append(dict(id=key, type="step", label=f"Reasoning {key}", order=index,
                           text="\n\n".join(part["text"] for part in group),
                           source_ids=[source for part in group for source in part["source_ids"]],
                           original_nodes=[part["id"] for part in group]))
    source_ids = [f"s{index+1}" for index in range(meta["source_unit_count"])]
    units, sources = validate_semantic_nodes(merged, dict.fromkeys(source_ids))
    edges = []
    linked = set()
    dependencies = {key: [] for key in units}
    for edge in graph["edges"]:
        start, end = mapping[edge["source"]], mapping[edge["target"]]
        if start != end and (start, end) not in linked:
            linked.add((start, end))
            edges.append(dict(edge, source=start, target=end))
            if start in units and end in units:
                dependencies[end].append(start)
    validate_dependencies(dependencies, units)
    support = [mapping[key] for key in endpoints]
    proofs = build_candidate_proofs(units, dependencies, support)
    selected = next(proof for proof in proofs if proof["candidate_id"] == meta["selected_candidate"])
    result = dict(nodes=[graph["nodes"][0], *merged, graph["nodes"][-1]], edges=edges,
                  candidate_proofs=proofs,
                  selected_proof=dict(selected, proof_type="dependency_closed_subgraph",
                                      selection_method="mapped_original_selection",
                                      selection_reason="Retained the original proof endpoint.",
                                      path=["question", *selected["node_ids"], "answer"]))
    result["candidate_paths"] = enumerate_candidate_paths(result)
    result["reasoning_routes"] = enumerate_reasoning_routes(result, support)
    result["construction"] = dict(
        meta, method="serial_contraction_v1", base_method=meta["method"],
        original_node_count=len(steps), semantic_node_count=len(merged),
        semantic_compression_ratio=round(len(merged) / len(source_ids), 4),
        source_to_semantic_mapping=sources, dependency_pass=dependencies,
        answer_support_nodes=support, selection_method="mapped_original_selection",
        max_group_nodes=max_steps, max_group_chars=max_chars,
        node_text="joined_original_nodes", extra_llm_calls=0)
    if mode in ("joint", "functional"):
        result["construction"].update(
            method="joint_premise_v2", original_dependency_labels=labels,
            original_to_compact=mapping, original_answer_support=list(endpoints),
            answer_relation="OR" if len(endpoints)>1 else "single")
        if mode == "functional":
            if keep_edge and any(len(old["node_ids"]) > 1 and len(new["node_ids"]) == 1
                   for new, old in zip(proofs, graph["candidate_proofs"])):
                raise ValueError("Contraction erased the last reasoning edge of a proof")
            result["construction"].update(method="functional_insert_merge_v3",
                                          original_actions=actions)
            if not keep_edge:
                result["construction"]["method"] = "functional_insert_merge_v3_min"
            if refine:
                result["construction"].update(method="functional_v4", attached_explanations=notes,
                                              max_group_nodes=7, max_group_chars=1800)
    expanded = {node["id"]: node["original_nodes"] for node in merged}
    def expand(keys):
        return [old for key in keys for old in expanded.get(key, [key])]
    def project(path):
        return [mapping[key] for index, key in enumerate(path)
                if not index or mapping[key] != mapping[path[index-1]]]
    if (expand(list(units)) != list(original)
            or "\n\n".join(original.values()) != "\n\n".join(units.values())
            or {tuple(path) for path in result["candidate_paths"]} !=
               {tuple(project(path)) for path in graph["candidate_paths"]}
            or len(proofs) != len(graph["candidate_proofs"])
            or any([key for key in expand(new["node_ids"]) if key not in notes] != old["node_ids"]
                   for new, old in zip(proofs, graph["candidate_proofs"]))):
        raise ValueError("Graph contraction changed source coverage or proof connectivity")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["refined", "functional", "joint", "serial"], default="serial")
    parser.add_argument("--allow-single", action="store_true",
                        help="Allow single-node serial derivations in functional mode")
    parser.add_argument("--annotations", type=Path, help="JSON keyed by tag then original child ID")
    args = parser.parse_args()
    if args.mode == "refined" and not args.allow_single:
        parser.error("refined builds on V3 --allow-single")
    annotations = json.loads(args.annotations.read_text(encoding="utf8")) if args.annotations else {}
    args.output.mkdir(parents=True, exist_ok=True)
    checks = {}
    explanations = {}
    with (args.dataset / "02_rewrites/math-cot-three-way.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            for tier, rewrite in row["rewrites"].items():
                steps = (rewrite.get("response") or {}).get("steps") or []
                if args.mode == "refined":
                    explanations[row["row_id"], tier] = {f"s{index}" for index, step in enumerate(steps, 1)
                                                          if step["type"] == "explain"}
                checks[row["row_id"], tier] = {f"s{index}" for index, step in enumerate(steps, 1)
                                              if step["type"] == "check"}
    totals = {tier: Counter() for tier in ("easy", "middle", "hard", "overall")}
    with (args.output / "counts.csv").open("w", newline="", encoding="utf8") as counts:
        writer = csv.writer(counts)
        writer.writerow(["row_id", "tier", "before", "after", "input_sha256"])
        for group in ("verified", "review"):
            path = args.dataset / "03_dag" / group / "dag.json"
            with path.open(encoding="utf8") as stream, (args.output / f"{group}.jsonl").open("w", encoding="utf8") as out:
                for line in stream:
                    item = json.loads(line)
                    key = item["row_id"], item["tier"]
                    original = item["reasoning_dag"]
                    mode = "functional" if args.mode == "refined" and item["tier"] == "easy" else args.mode
                    graph = compact(original, checks.pop(key), mode=mode, explanations=explanations.pop(key, None),
                                    annotations=annotations.pop(item["tag"], {}),
                                    keep_edge=not args.allow_single)
                    old_edges = sum(map(len, original["construction"]["dependency_pass"].values()))
                    new_edges = sum(map(len, graph["construction"]["dependency_pass"].values()))
                    item["reasoning_dag"] = graph
                    before = graph["construction"]["original_node_count"]
                    after = graph["construction"]["semantic_node_count"]
                    digest = hashlib.sha256(item["prediction"].encode()).hexdigest()
                    writer.writerow([*key, before, after, digest])
                    for tier in (item["tier"], "overall"):
                        if args.mode in ("functional", "refined"):
                            totals[tier].update(graph["construction"]["original_actions"].values())
                            totals[tier].update(single_node=int(after == 1),
                                                lost_last_edge=int(old_edges > 0 and new_edges == 0))
                        totals[tier].update(paths=1, before=before, after=after, changed=int(before>after),
                                            edges_before=old_edges, edges_after=new_edges,
                                            tasks_before=2*before+old_edges+1,
                                            tasks_after=2*after+new_edges+1)
                    print(json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=out)
            with (path.parent / "failed.jsonl").open(encoding="utf8") as failed:
                for line in failed:
                    row = json.loads(line)
                    checks.pop((row["row_id"], row["tier"]))
    if annotations:
        raise ValueError("Unknown graph annotations")
    if checks:
        raise ValueError("Unaccounted input IDs")
    for stat in totals.values():
        stat.update(mean_before=stat["before"]/stat["paths"], mean_after=stat["after"]/stat["paths"],
                    reduction=1-stat["after"]/stat["before"])
    (args.output / "summary.json").write_text(json.dumps(totals, indent=2), encoding="utf8")
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
