import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path



GRAPH_INDUCTION_PROMPT = """Given a mathematical problem and a sequence of preliminary reasoning fragments, construct a semantically consolidated directed acyclic reasoning graph.

First merge consecutive preliminary fragments when they are parts of one complete semantic reasoning action. Then identify the direct dependencies among the merged semantic nodes.

Rules:
1. A semantic node must express one recognizable and relatively complete reasoning action, such as defining variables, deriving one equation, performing one continuous algebraic transformation, applying one theorem, or reaching one conclusion.
2. Merge consecutive fragments when they merely split the setup, calculation, explanation, and immediate conclusion of the same reasoning action.
3. Do not merge separate solution strategies, separate logical claims that are reused independently, a derivation with a later verification, or fragments across a branch transition.
4. Preserve all supplied fragments: every preliminary-fragment ID must appear in exactly one semantic node, in original order. Semantic nodes must cover contiguous fragments and may not reorder, duplicate, or silently delete content.
5. Write a concise self-contained text for each semantic node. Preserve equations, conditions, intermediate results, uncertainty, corrections, and incorrect reasoning; this pass performs structural consolidation, not quality filtering or correctness repair.
6. Number semantic nodes consecutively as v1, v2, ... in temporal order.
7. Add vj as a dependency of vi only if vi directly uses a fact, conclusion, equation, or intermediate result established in vj.
8. Do not add an edge merely because two semantic nodes are adjacent. Long-range dependencies and multiple direct parents are allowed.
9. If a node starts an alternative solution strategy, connect it only to relevant shared earlier nodes. Return an empty dependency list if it relies only on the original question.
10. Facts stated directly in the original question come from the Question node. Do not create an indirect chain merely because a previous node repeats an original given.
11. Keep alternative strategies structurally separate, including incorrect branches that cannot support the answer.
12. Every dependency vj of vi must satisfy j < i. Include every semantic-node ID exactly once in dependencies.

Question:
{question}

Preliminary reasoning fragments:
{source_units}

Final answer (context only; do not create answer edges in this pass):
{answer}

Return only JSON:
{{
  "semantic_nodes": [
    {{"id": "v1", "source_ids": ["s1", "s2"], "text": "A concise, self-contained reasoning action."}},
    {{"id": "v2", "source_ids": ["s3"], "text": "The next reasoning action."}}
  ],
  "dependencies": {{
    "v1": [],
    "v2": ["v1"]
  }}
}}
"""


ANSWER_SUPPORT_PROMPT = """Given a mathematical problem, its reasoning units, the final answer, and a previously constructed dependency graph, identify every reasoning node whose conclusion is sufficient to support the final answer.

Rules:
1. Select all endpoints that reach the complete final answer, including endpoints from alternative solution routes.
2. A selected endpoint, together with its dependency ancestors, must establish every required part of the final answer. Do not select a node that establishes only one component of a multi-part answer.
3. Select the earliest endpoint at which a route has established the complete answer.
4. Do not select a verification-only descendant when the complete answer was already established by an earlier node.
5. Do not select both an ancestor and its descendant as endpoints of the same route. Alternative routes should branch through the dependency graph and have separate endpoints.
6. "Independently" means an endpoint and its ancestors form an answer-supporting route; it does not require graph-disjoint routes.
7. Do not score correctness, coherence, redundancy, necessity, or quality.
8. Return only IDs from the supplied reasoning units.

Question:
{question}

Reasoning units:
{reasoning_units}

Dependencies:
{dependencies}

Final answer:
{answer}

Return only JSON:
{{
  "route_endpoints": [
    {{"node": "v4", "reason": "This node derives the final answer."}}
  ],
  "answer_support_nodes": ["v4"]
}}
"""


PATH_SELECTION_PROMPT = """Given a mathematical problem, its final answer, and several dependency-closed candidate reasoning proofs, select exactly one proof for SFT use.

Selection criteria, in priority order:
1. Answer sufficiency and logical validity: the proof must establish the complete final answer and must not rely on an invalid inference.
2. Dependency completeness: every intermediate conclusion must retain all premises it directly requires.
3. Path coherence: the reasoning should progress naturally, with clear and logically connected transitions from the question to the answer.
4. High thought density: prefer a proof where most nodes contribute new information or necessary transformations. Avoid repeated setup, detours, self-talk, duplicated conclusions, and verification after the answer is already established.
5. Concision without gaps: among equally valid and coherent proofs, prefer the shorter proof, but never remove a premise needed for correctness.

Do not assign numerical scores. Do not rewrite, merge, or delete nodes. Select only one supplied candidate ID and briefly explain the choice.

Question:
{question}

Final answer:
{answer}

Candidate proofs:
{candidate_proofs}

Return only JSON:
{{
  "selected_candidate": "proof-1",
  "reason": "This proof is complete, coherent, and reaches the answer without unnecessary detours."
}}
"""


def extract_json_object(text):
    if not isinstance(text, str):
        raise ValueError("The LLM response is empty or is not text.")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        if start < 0:
            raise ValueError(f"The LLM response does not contain JSON: {text!r}")
        depth = 0
        in_string = False
        escaped = False
        end = None
        for index, character in enumerate(text[start:], start=start):
            if escaped:
                escaped = False
                continue
            if character == "\\" and in_string:
                escaped = True
                continue
            if character == '"':
                in_string = not in_string
            elif not in_string and character == "{":
                depth += 1
            elif not in_string and character == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is None:
            raise ValueError(f"The LLM response contains incomplete JSON: {text!r}")
        candidate = text[start:end]
    result = json.loads(candidate)
    if not isinstance(result, dict):
        raise ValueError("The LLM response must be a JSON object.")
    return result


def reasoning_units(item):
    raw_units = item.get("thoughts_list")
    if isinstance(raw_units, str):
        raw_units = json.loads(raw_units)
    if not isinstance(raw_units, dict) or not raw_units:
        raise ValueError("Each item must contain a non-empty thoughts_list object.")

    def unit_number(key):
        match = re.search(r"\d+", str(key))
        if match is None:
            raise ValueError(f"Invalid reasoning-unit key: {key!r}")
        return int(match.group())

    ordered = sorted(raw_units.items(), key=lambda pair: unit_number(pair[0]))
    return {f"v{index}": str(text).strip() for index, (_, text) in enumerate(ordered, start=1)}


def source_reasoning_units(item):
    return {
        f"s{index}": text
        for index, text in enumerate(reasoning_units(item).values(), start=1)
    }


def format_units(units):
    return "\n".join(f"{node_id}: {text}" for node_id, text in units.items())


def node_number(node_id):
    match = re.fullmatch(r"v(\d+)", str(node_id).strip())
    return int(match.group(1)) if match else None


def source_number(node_id):
    match = re.fullmatch(r"s(\d+)", str(node_id).strip())
    return int(match.group(1)) if match else None


def validate_semantic_nodes(raw_nodes, source_units):
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("semantic_nodes must be a non-empty JSON array.")
    expected_sources = list(source_units)
    consumed_sources = []
    units = {}
    source_mapping = {}
    for index, raw_node in enumerate(raw_nodes, start=1):
        if not isinstance(raw_node, dict):
            raise ValueError("Every semantic node must be a JSON object.")
        node_id = str(raw_node.get("id", "")).strip()
        expected_node_id = f"v{index}"
        if node_id != expected_node_id:
            raise ValueError(f"Expected semantic node {expected_node_id}, received {node_id!r}.")
        raw_source_ids = raw_node.get("source_ids")
        if not isinstance(raw_source_ids, list) or not raw_source_ids:
            raise ValueError(f"{node_id} must contain at least one source ID.")
        source_ids = [str(source_id).strip() for source_id in raw_source_ids]
        if any(source_id not in source_units for source_id in source_ids):
            unknown = [source_id for source_id in source_ids if source_id not in source_units]
            raise ValueError(f"{node_id} references unknown source IDs: {unknown}")
        source_positions = [source_number(source_id) for source_id in source_ids]
        if source_positions != list(range(source_positions[0], source_positions[0] + len(source_positions))):
            raise ValueError(f"{node_id} must merge a contiguous source-fragment range.")
        text = str(raw_node.get("text", "")).strip()
        if not text:
            raise ValueError(f"{node_id} must contain non-empty semantic text.")
        consumed_sources.extend(source_ids)
        units[node_id] = text
        source_mapping[node_id] = source_ids
    if consumed_sources != expected_sources:
        raise ValueError(
            "Semantic nodes must cover every source fragment exactly once in original order; "
            f"expected {expected_sources}, received {consumed_sources}."
        )
    return units, source_mapping


def validate_dependencies(raw_dependencies, units):
    if not isinstance(raw_dependencies, dict):
        raise ValueError("dependencies must be a JSON object.")
    valid_ids = set(units)
    missing_children = valid_ids - set(raw_dependencies)
    if missing_children:
        raise ValueError(f"Missing dependency targets: {sorted(missing_children, key=node_number)}")
    dependencies = {}
    for child_id in units:
        raw_parents = raw_dependencies.get(child_id, [])
        if raw_parents is None:
            raw_parents = []
        if not isinstance(raw_parents, list):
            raise ValueError(f"Dependencies for {child_id} must be a list.")
        child_number = node_number(child_id)
        parents = []
        for raw_parent in raw_parents:
            parent_id = str(raw_parent).strip()
            if parent_id.lower() in {"question", "vq", "v_q"}:
                continue
            parent_number = node_number(parent_id)
            if parent_id not in valid_ids:
                raise ValueError(f"Unknown dependency {parent_id!r} for {child_id}.")
            if parent_number >= child_number:
                raise ValueError(f"Dependency {parent_id} -> {child_id} violates temporal order.")
            if parent_id not in parents:
                parents.append(parent_id)
        dependencies[child_id] = sorted(parents, key=node_number)
    unknown_children = set(raw_dependencies) - valid_ids
    if unknown_children:
        raise ValueError(f"Unknown dependency targets: {sorted(unknown_children)}")
    return dependencies


def validate_answer_support(payload, units):
    raw_support = payload.get("answer_support_nodes")
    endpoints = payload.get("route_endpoints", [])
    reasons = {}
    if isinstance(endpoints, list):
        endpoint_ids = []
        for endpoint in endpoints:
            if isinstance(endpoint, dict):
                endpoint_ids.append(endpoint.get("node"))
                if endpoint.get("node") and endpoint.get("reason"):
                    reasons[str(endpoint["node"])] = str(endpoint["reason"])
            elif isinstance(endpoint, str):
                endpoint_ids.append(endpoint)
        if raw_support is None:
            raw_support = endpoint_ids
    if not isinstance(raw_support, list) or not raw_support:
        raise ValueError("The answer-support pass must return at least one support node.")
    support_nodes = []
    for raw_node_id in raw_support:
        node_id = str(raw_node_id).strip()
        if node_id not in units:
            raise ValueError(f"Unknown answer support node: {node_id!r}")
        if node_id not in support_nodes:
            support_nodes.append(node_id)
    return sorted(support_nodes, key=node_number), reasons


def build_candidate_proofs(units, dependencies, support_nodes):
    candidates = []
    for index, endpoint_id in enumerate(support_nodes, start=1):
        closure = set()
        pending = [endpoint_id]
        while pending:
            node_id = pending.pop()
            if node_id in closure:
                continue
            closure.add(node_id)
            pending.extend(dependencies[node_id])
        node_ids = [node_id for node_id in units if node_id in closure]
        candidates.append(
            {
                "candidate_id": f"proof-{index}",
                "answer_endpoint": endpoint_id,
                "node_ids": node_ids,
                "step_count": len(node_ids),
                "steps": [{"id": node_id, "text": units[node_id]} for node_id in node_ids],
                "dependencies": {
                    node_id: [parent_id for parent_id in dependencies[node_id] if parent_id in closure]
                    for node_id in node_ids
                },
            }
        )
    return candidates


def validate_path_selection(payload, candidates):
    if not isinstance(payload, dict):
        raise ValueError("The path-selection response must be a JSON object.")
    selected_id = str(payload.get("selected_candidate", "")).strip()
    candidate_ids = {candidate["candidate_id"] for candidate in candidates}
    if selected_id not in candidate_ids:
        raise ValueError(f"Unknown selected candidate {selected_id!r}; expected one of {sorted(candidate_ids)}.")
    reason = str(payload.get("reason", "")).strip()
    if not reason:
        raise ValueError("The path-selection response must include a non-empty reason.")
    return selected_id, reason


def call_llm(prompt, attempts=3):
    from openai_client import OPENAI_MODEL, client

    last_error = None
    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
                temperature=0,
            )
            usage = getattr(response, "usage", None)
            token_usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
            }
            return response.choices[0].message.content, token_usage
        except Exception as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(attempt + 1)
    raise RuntimeError(f"LLM request failed after {attempts} attempts: {last_error}") from last_error


def enumerate_candidate_paths(graph, max_paths=10000):
    children = defaultdict(list)
    for edge in graph["edges"]:
        children[edge["source"]].append(edge["target"])
    for targets in children.values():
        targets.sort(key=lambda node_id: (node_id == "answer", node_number(node_id) or 10**9))
    paths = []

    def visit(node_id, path):
        if len(paths) >= max_paths:
            raise RuntimeError(f"Candidate path count exceeds max_paths={max_paths}.")
        if node_id == "answer":
            paths.append(path)
            return
        for child_id in children[node_id]:
            visit(child_id, path + [child_id])

    visit("question", ["question"])
    return paths


def enumerate_reasoning_routes(graph, answer_support_nodes, max_paths=10000):
    children = defaultdict(list)
    for edge in graph["edges"]:
        if edge["target"] != "answer":
            children[edge["source"]].append(edge["target"])
    for targets in children.values():
        targets.sort(key=lambda node_id: node_number(node_id) or 10**9)
    support_nodes = set(answer_support_nodes)
    routes = []

    def visit(node_id, path):
        if len(routes) >= max_paths:
            raise RuntimeError(f"Reasoning route count exceeds max_paths={max_paths}.")
        if node_id in support_nodes:
            routes.append({"status": "answer_support", "node_ids": path + ["answer"]})
            return
        if not children[node_id]:
            routes.append({"status": "dead_end", "node_ids": path})
            return
        for child_id in children[node_id]:
            visit(child_id, path + [child_id])

    visit("question", ["question"])
    for index, route in enumerate(routes, start=1):
        route["route_id"] = f"route-{index}"
    return routes


def induce_reasoning_dag(item, completion=call_llm):
    source_units = source_reasoning_units(item)
    question = str(item.get("question", "")).strip()
    answer = str(item.get("answer", item.get("gold", ""))).strip()
    if not question or not answer:
        raise ValueError("Each item must contain a non-empty question and answer (or gold).")
    source_unit_text = format_units(source_units)

    dependency_prompt = GRAPH_INDUCTION_PROMPT.format(
        question=question,
        source_units=source_unit_text,
        answer=answer,
    )
    dependency_text, dependency_usage = completion(dependency_prompt)
    dependency_payload = extract_json_object(dependency_text)
    units, source_mapping = validate_semantic_nodes(dependency_payload.get("semantic_nodes"), source_units)
    dependencies = validate_dependencies(dependency_payload.get("dependencies"), units)
    unit_text = format_units(units)

    support_prompt = ANSWER_SUPPORT_PROMPT.format(
        question=question,
        reasoning_units=unit_text,
        dependencies=json.dumps(dependencies, ensure_ascii=False, indent=2),
        answer=answer,
    )
    support_text, support_usage = completion(support_prompt)
    support_payload = extract_json_object(support_text)
    support_nodes, support_reasons = validate_answer_support(support_payload, units)

    candidate_proofs = build_candidate_proofs(units, dependencies, support_nodes)
    selection_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    if len(candidate_proofs) > 1:
        selection_prompt = PATH_SELECTION_PROMPT.format(
            question=question,
            answer=answer,
            candidate_proofs=json.dumps(candidate_proofs, ensure_ascii=False, indent=2),
        )
        selection_text, selection_usage = completion(selection_prompt)
        selection_payload = extract_json_object(selection_text)
        selected_candidate_id, selection_reason = validate_path_selection(selection_payload, candidate_proofs)
        selection_method = "llm_coherence_and_thought_density_selection"
    else:
        selected_candidate_id = candidate_proofs[0]["candidate_id"]
        selection_reason = "Only one dependency-complete answer-supporting proof was available."
        selection_method = "single_candidate"
    selected_candidate = next(
        candidate for candidate in candidate_proofs if candidate["candidate_id"] == selected_candidate_id
    )

    nodes = [
        {"id": "question", "type": "question", "label": "Question", "text": question},
        *[
            {
                "id": node_id,
                "type": "step",
                "label": f"Reasoning {node_id}",
                "text": text,
                "order": node_number(node_id),
                "source_ids": source_mapping[node_id],
            }
            for node_id, text in units.items()
        ],
        {"id": "answer", "type": "answer", "label": "Answer", "text": answer},
    ]
    edges = []
    for child_id, parent_ids in dependencies.items():
        if parent_ids:
            edges.extend(
                {"source": parent_id, "target": child_id, "relation": "direct_dependency"}
                for parent_id in parent_ids
            )
        else:
            edges.append({"source": "question", "target": child_id, "relation": "question_context"})
    edges.extend(
        {
            "source": node_id,
            "target": "answer",
            "relation": "supports_answer",
            **({"reason": support_reasons[node_id]} if node_id in support_reasons else {}),
        }
        for node_id in support_nodes
    )
    graph = {"nodes": nodes, "edges": edges}
    candidate_paths = enumerate_candidate_paths(graph)
    if not candidate_paths:
        raise ValueError("The induced graph contains no path from question to answer.")
    graph["candidate_paths"] = candidate_paths
    graph["reasoning_routes"] = enumerate_reasoning_routes(graph, support_nodes)
    graph["candidate_proofs"] = candidate_proofs
    graph["selected_proof"] = {
        **selected_candidate,
        "proof_type": "dependency_closed_subgraph",
        "selection_method": selection_method,
        "selection_reason": selection_reason,
        "path": ["question", *selected_candidate["node_ids"], "answer"],
    }
    graph["construction"] = {
        "method": "llm_semantic_merge_and_dependency_induced_reasoning_dag",
        "source_unit_count": len(source_units),
        "semantic_node_count": len(units),
        "semantic_compression_ratio": round(len(units) / len(source_units), 4),
        "source_to_semantic_mapping": source_mapping,
        "dependency_pass": dependencies,
        "answer_support_nodes": support_nodes,
        "candidate_proof_count": len(candidate_proofs),
        "selected_candidate": selected_candidate_id,
        "selection_method": selection_method,
        "llm_calls": 3 if len(candidate_proofs) > 1 else 2,
        "token_usage": {
            "prompt_tokens": dependency_usage["prompt_tokens"] + support_usage["prompt_tokens"] + selection_usage["prompt_tokens"],
            "completion_tokens": dependency_usage["completion_tokens"] + support_usage["completion_tokens"] + selection_usage["completion_tokens"],
        },
    }
    return graph


def build_file(input_path, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with input_path.open(encoding="utf-8") as input_file, output_path.open("w", encoding="utf-8") as output_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            try:
                item["reasoning_dag"] = induce_reasoning_dag(item)
            except Exception as error:
                raise RuntimeError(f"Failed to build DAG for line {line_number}: {error}") from error
            output_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Induce a multi-route reasoning DAG with two LLM passes.")
    parser.add_argument("output_dir", type=Path, help="Directory containing process1.json")
    parser.add_argument("--input", type=Path, help="Override the input JSONL path")
    parser.add_argument("--output", type=Path, help="Override the output JSONL path")
    args = parser.parse_args()
    input_path = args.input or args.output_dir / "process1.json"
    output_path = args.output or args.output_dir / "dag.json"
    count = build_file(input_path, output_path)
    print(f"Saved {count} LLM-induced reasoning DAGs to {output_path}")


if __name__ == "__main__":
    main()
