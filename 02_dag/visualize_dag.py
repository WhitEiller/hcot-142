import html
import json
import sys
from collections import defaultdict, deque
from pathlib import Path


TYPE_COLORS = {
    "question": "#7c3aed",
    "thought": "#2563eb",
    "step": "#059669",
    "answer": "#dc2626",
}


def layout_dag(dag):
    nodes = {node["id"]: node for node in dag["nodes"]}
    children = defaultdict(list)
    indegree = {node_id: 0 for node_id in nodes}
    for edge in dag["edges"]:
        children[edge["source"]].append(edge["target"])
        indegree[edge["target"]] += 1

    queue = deque(node_id for node_id, degree in indegree.items() if degree == 0)
    ranks = {node_id: 0 for node_id in queue}
    visited = 0
    while queue:
        source = queue.popleft()
        visited += 1
        for target in children[source]:
            ranks[target] = max(ranks.get(target, 0), ranks[source] + 1)
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    if visited != len(nodes):
        raise ValueError("The reasoning graph contains a cycle.")

    layers = defaultdict(list)
    for node_id, rank in ranks.items():
        layers[rank].append(node_id)
    positions = {}
    for rank, node_ids in layers.items():
        for index, node_id in enumerate(node_ids):
            positions[node_id] = (rank, index)
    return positions, max(ranks.values(), default=0), max((len(layer) for layer in layers.values()), default=1)


def render_html(item):
    dag = item["reasoning_dag"]
    selected_proof = dag.get("selected_proof") or {}
    selected_node_ids = set(selected_proof.get("node_ids", [])) | {"question", "answer"}
    selected_edge_pairs = set()
    for child_id, parent_ids in selected_proof.get("dependencies", {}).items():
        if parent_ids:
            selected_edge_pairs.update((parent_id, child_id) for parent_id in parent_ids)
        else:
            selected_edge_pairs.add(("question", child_id))
    if selected_proof.get("answer_endpoint"):
        selected_edge_pairs.add((selected_proof["answer_endpoint"], "answer"))
    positions, max_rank, max_layer_size = layout_dag(dag)
    horizontal_gap = 260
    vertical_gap = 170
    padding = 100
    width = max(900, max_rank * horizontal_gap + 2 * padding)
    height = max(500, (max_layer_size - 1) * vertical_gap + 2 * padding)

    def coordinate(node_id):
        rank, index = positions[node_id]
        return padding + rank * horizontal_gap, padding + index * vertical_gap

    edge_elements = []
    for edge in dag["edges"]:
        x1, y1 = coordinate(edge["source"])
        x2, y2 = coordinate(edge["target"])
        label_x = (x1 + x2) / 2
        label_y = (y1 + y2) / 2 - 8
        edge_class = "edge selected-edge" if (edge["source"], edge["target"]) in selected_edge_pairs else "edge"
        edge_elements.append(
            f'<path d="M {x1 + 58:.1f} {y1:.1f} L {x2 - 58:.1f} {y2:.1f}" class="{edge_class}" marker-end="url(#arrow)" />'
            f'<text x="{label_x:.1f}" y="{label_y:.1f}" class="edge-label">{html.escape(edge["relation"])}</text>'
        )

    node_elements = []
    detail_elements = []
    route_elements = []
    for node in dag["nodes"]:
        x_value, y_value = coordinate(node["id"])
        color = TYPE_COLORS[node["type"]]
        tooltip = html.escape(f'{node["label"]}\n{node["text"]}')
        node_class = "node selected-node" if node["id"] in selected_node_ids else "node"
        node_elements.append(
            f'<g class="{node_class}">'
            f"<title>{tooltip}</title>"
            f'<rect x="{x_value - 58:.1f}" y="{y_value - 38:.1f}" width="116" height="76" rx="12" fill="{color}" />'
            f'<text x="{x_value:.1f}" y="{y_value - 5:.1f}" class="node-label">{html.escape(node["label"])}</text>'
            f'<text x="{x_value:.1f}" y="{y_value + 17:.1f}" class="node-detail">{html.escape(node["type"])}</text>'
            "</g>"
        )
        if node["type"] in {"thought", "step"}:
            category = node.get("category_name")
            category_text = f" · {category}" if category else ""
            detail_elements.append(
                "<article class=\"card reasoning-node\">"
                f"<strong>{html.escape(node['label'])}</strong>"
                f"<span class=\"node-type\">{html.escape(node['type'])}{html.escape(category_text)}</span>"
                f"<div>{html.escape(node['text'])}</div>"
                "</article>"
            )

    for route in dag.get("reasoning_routes", []):
        status = route.get("status", "unknown")
        route_elements.append(
            f'<article class="card route-card {html.escape(status)}">'
            f'<strong>{html.escape(route.get("route_id", "Route"))}</strong>'
            f'<span class="route-status">{html.escape(status)}</span>'
            f'<div>{html.escape(" → ".join(route.get("node_ids", [])))}</div>'
            "</article>"
        )

    selected_proof_html = ""
    if selected_proof:
        selected_proof_html = (
            '<section><h2>Selected High-Density Proof</h2><article class="card selected-proof-card">'
            f'<strong>{html.escape(selected_proof.get("candidate_id", "Selected proof"))}</strong>'
            f'<span class="route-status">{html.escape(selected_proof.get("selection_method", ""))}</span>'
            f'<div class="selected-path">{html.escape(" → ".join(selected_proof.get("path", [])))}</div>'
            f'<div>{html.escape(selected_proof.get("selection_reason", ""))}</div>'
            '</article></section>'
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Question-to-Answer Reasoning DAG</title>
<style>
body {{ margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; color: #172033; }}
header, section {{ max-width: 1320px; margin: auto; padding: 20px 28px; }}
header {{ background: white; border-bottom: 1px solid #e2e8f0; }} h1 {{ margin: 0 0 8px; }}
.canvas {{ overflow: auto; background: white; }} svg {{ min-width: 900px; display: block; margin: auto; }}
.edge {{ stroke: #94a3b8; stroke-width: 2; fill: none; }} .selected-edge {{ stroke: #f59e0b; stroke-width: 4; }} .edge-label {{ font-size: 11px; fill: #475569; text-anchor: middle; }}
.node {{ cursor: help; }} .node-label {{ fill: white; font-weight: 700; font-size: 13px; text-anchor: middle; dominant-baseline: middle; }}
.selected-node rect {{ stroke: #fbbf24; stroke-width: 5; }}
.node-detail {{ fill: #e0f2fe; font-size: 11px; text-anchor: middle; dominant-baseline: middle; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; }}
.card {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; line-height: 1.5; white-space: pre-wrap; }}
.reasoning-nodes {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
.reasoning-node {{ border-left: 5px solid #2563eb; }} .reasoning-node:nth-child(even) {{ border-left-color: #059669; }}
.node-type {{ display: block; color: #64748b; font-size: 12px; margin: 4px 0 10px; }}
.routes {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
.route-card {{ border-left: 5px solid #059669; }} .route-card.dead_end {{ border-left-color: #dc2626; }}
.route-status {{ display: inline-block; margin-left: 10px; color: #64748b; font-size: 12px; }}
.selected-proof-card {{ border-left: 6px solid #f59e0b; }} .selected-path {{ margin: 12px 0; font-weight: 700; color: #92400e; }}
</style></head><body>
<header><h1>Question-to-Answer Reasoning DAG</h1><div>{html.escape(item.get("tag", ""))}</div></header>
<div class="canvas"><svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 Z" fill="#64748b" /></marker></defs>
{''.join(edge_elements)}{''.join(node_elements)}</svg></div>
<section class="cards"><article class="card"><strong>Question</strong><br>{html.escape(item.get("question", "Not provided"))}</article>
<article class="card"><strong>Answer</strong><br>{html.escape(item.get("answer", "Not provided"))}</article></section>
{selected_proof_html}
<section><h2>Reasoning Routes</h2><div class="routes">{''.join(route_elements)}</div></section>
<section><h2>Reasoning Units</h2><div class="reasoning-nodes">{''.join(detail_elements)}</div></section>
</body></html>"""


def load_first_item(input_path):
    content = input_path.read_text(encoding="utf-8").strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        first_line = next((line for line in content.splitlines() if line.strip()), None)
        if first_line is None:
            raise ValueError(f"Input file is empty: {input_path}")
        return json.loads(first_line)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: python visualize_dag.py <dag.json> [output.html]")
    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) == 3 else input_path.with_suffix(".html")
    item = load_first_item(input_path)
    output_path.write_text(render_html(item), encoding="utf-8")
    print(f"Saved DAG visualization to {output_path}")


if __name__ == "__main__":
    main()
