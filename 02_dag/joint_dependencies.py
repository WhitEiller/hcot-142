"""Identify exclusive co-premises without conflating parallel branches."""
import re
from collections import defaultdict

ALTERNATIVE = re.compile(
    r"\b(?:alternatively|alternative (?:method|solution)|either|another (?:way|solution)|"
    r"independently|second approach|other method|instead|or equivalently|or)\b|或者|另解|另一种", re.I)
JOINT = re.compile(
    r"\b(?:combining (?:these|the two|both)|using both|solving (?:the system|simultaneously)|"
    r"subtracting the first from the second|adding the two|multiplying the two|"
    r"by the two equations|from both)\b|联立|结合两|两式相", re.I)
NUMBER = re.compile(r"(?<![\w_])\d+(?:\.\d+)?(?!\w)")


def uses_operands(premises, conclusion):
    values = [set(NUMBER.findall(text.rsplit("=", 1)[-1])) - {"0", "1"} for text in premises]
    for expression in re.split(r"[\n;。]", conclusion):
        if not re.search(r"[+\-×÷*/]|\\(?:times|cdot|frac)", expression):
            continue
        numbers = set(NUMBER.findall(expression))
        if all((group & numbers) - set().union(*(other for pos, other in enumerate(values)
                                                 if pos != index))
               for index, group in enumerate(values)):
            return True
    return False


def joint_groups(steps, parents, endpoints, blocked, annotated, max_steps, max_chars):
    labels = {}
    nodes = {node["id"]: node for node in steps}
    positions = {key: index for index, key in enumerate(nodes)}
    consumers = defaultdict(set)
    for target, inputs in parents.items():
        for source in inputs:
            consumers[source].add(target)
    if set(annotated) - {key for key, inputs in parents.items() if len(inputs) >= 2}:
        raise ValueError("Relation annotation must reference a multi-parent target")
    alternatives = set()
    for target, inputs in parents.items():
        if len(inputs) < 2:
            continue
        ordered = sorted(inputs, key=positions.get)
        premises = [nodes[key]["text"] for key in ordered]
        conclusion = nodes[target]["text"]
        kind = annotated.get(target)
        evidence = "annotation"
        if kind is None:
            if any(ALTERNATIVE.search(text) for text in [*premises, conclusion]):
                kind, evidence = "OR", "alternative_cue"
            elif JOINT.search(conclusion):
                kind, evidence = "AND", "joint_cue"
            elif uses_operands(premises, conclusion):
                kind, evidence = "AND", "distinct_operands"
            else:
                kind, evidence = "UNKNOWN", "insufficient_evidence"
        if kind not in {"AND", "OR", "UNKNOWN"}:
            raise ValueError(f"Invalid relation for {target}")
        labels[target] = dict(kind=kind, evidence=evidence, parents=ordered, merged=False)
        if kind != "AND":
            alternatives.update(ordered)
    protected = blocked | set(endpoints) | alternatives
    groups = {}
    for target, label in labels.items():
        inputs = label["parents"]
        first = inputs[0]
        if (label["kind"] != "AND" or protected.intersection(inputs) or target in blocked
                or len(inputs) > max_steps or positions[inputs[-1]]-positions[first]+1 != len(inputs)
                or any(consumers[key] != {target} for key in inputs)
                or any(set(parents[key]) != set(parents[first]) for key in inputs)
                or len("\n\n".join(nodes[key]["text"] for key in inputs)) > max_chars):
            continue
        groups[first] = [nodes[key] for key in inputs]
        label["merged"] = True
    result = []
    index = 0
    while index < len(steps):
        group = groups.get(steps[index]["id"], [steps[index]])
        result.append(group)
        index += len(group)
    return result, labels
