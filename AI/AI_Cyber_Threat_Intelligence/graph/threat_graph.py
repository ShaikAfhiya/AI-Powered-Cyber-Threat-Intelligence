"""
Phase 8: Cybersecurity Threat Knowledge Graph (NetworkX + Plotly)

Represents relationships between:
- Vulnerabilities (CVE nodes)
- Vendors & Software Products (Vendor / Product nodes)
- Weaknesses (CWE nodes)
- Known Exploitation Catalog (CISA_KEV node)
- Malware Threat Indicators from URLhaus (Threat nodes, if collected)

No Graph Neural Networks are used here — NetworkX gives clean, interpretable
relationship exploration and interactive visual graphs.

Run from the project root folder:
    python -m graph.threat_graph
"""

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from database.db import get_connection
from utils.config import DATA_DIR, DB_PATH

GRAPH_REPORTS_DIR = DATA_DIR / "graph_reports"

NODE_COLORS = {
    "CVE": "#38bdf8",
    "Vendor": "#a855f7",
    "Product": "#22c55e",
    "Weakness": "#eab308",
    "Exploitation": "#ef4444",
    "ThreatIndicator": "#f97316",
}


def build_threat_graph(max_cves=40, only_kev=False, search_term=None):
    """
    Build a NetworkX graph from SQLite vulnerability and URLhaus tables.
    Limits to `max_cves` nodes so the visualization stays clean and readable.
    """
    G = nx.Graph()
    if not DB_PATH.exists():
        print(f"Database not found at: {DB_PATH}. Run `python main.py` first.")
        return G

    conn = get_connection()
    vuln_df = pd.read_sql_query("SELECT * FROM vulnerabilities", conn)
    url_df = pd.read_sql_query("SELECT * FROM malicious_urls", conn)
    conn.close()

    if vuln_df.empty:
        return G

    if only_kev:
        vuln_df = vuln_df[vuln_df["is_known_exploited"] == 1]

    if search_term:
        term = search_term.strip().lower()
        mask = (
            vuln_df["cve_id"].fillna("").str.lower().str.contains(term, regex=False)
            | vuln_df["vendor"].fillna("").str.lower().str.contains(term, regex=False)
            | vuln_df["product"].fillna("").str.lower().str.contains(term, regex=False)
            | vuln_df["cwe_id"].fillna("").str.lower().str.contains(term, regex=False)
        )
        vuln_df = vuln_df[mask]

    # Prioritize known exploited & higher CVSS CVEs for clearer graphs
    vuln_df = vuln_df.copy()
    vuln_df["cvss_sort"] = pd.to_numeric(vuln_df["cvss_score"], errors="coerce").fillna(-1)
    vuln_df = vuln_df.sort_values(
        by=["is_known_exploited", "cvss_sort"],
        ascending=[False, False],
    ).head(max_cves)

    for _, row in vuln_df.iterrows():
        cve_id = row["cve_id"]
        severity = row.get("cvss_severity") or "UNSCORED"
        G.add_node(
            cve_id,
            node_type="CVE",
            label=cve_id,
            info=f"CVSS: {row.get('cvss_score')} ({severity})",
        )

        vendor = str(row.get("vendor") or "").strip().lower()
        product = str(row.get("product") or "").strip().lower()
        cwe_id = str(row.get("cwe_id") or "").strip()

        if vendor:
            vendor_node = f"vendor:{vendor}"
            G.add_node(vendor_node, node_type="Vendor", label=vendor, info="Software Vendor")
            G.add_edge(cve_id, vendor_node, relation="affects_vendor")

        if product:
            product_node = f"product:{product}"
            G.add_node(product_node, node_type="Product", label=product, info="Affected Product")
            G.add_edge(cve_id, product_node, relation="affects_product")
            if vendor:
                G.add_edge(f"vendor:{vendor}", product_node, relation="publishes")

        if cwe_id:
            G.add_node(cwe_id, node_type="Weakness", label=cwe_id, info="Weakness (CWE)")
            G.add_edge(cve_id, cwe_id, relation="has_weakness")

        if int(row.get("is_known_exploited") or 0) == 1:
            kev_node = "CISA_KEV_CATALOG"
            G.add_node(kev_node, node_type="Exploitation", label="CISA KEV", info="Known Exploited Vulnerabilities")
            G.add_edge(cve_id, kev_node, relation="known_exploited")

    # Add URLhaus malware threat indicator cluster (kept concise)
    if not url_df.empty and not search_term:
        threat_counts = url_df["threat"].fillna("malware").value_counts().head(8)
        hub_node = "URLHAUS_FEED"
        G.add_node(hub_node, node_type="ThreatIndicator", label="URLhaus Feed", info="Recent Malware URL Indicators")
        for threat_name, count in threat_counts.items():
            t_node = f"threat:{threat_name}"
            G.add_node(t_node, node_type="ThreatIndicator", label=str(threat_name), info=f"URLs observed: {int(count)}")
            G.add_edge(hub_node, t_node, relation="observes_threat")

    return G


def get_graph_summary(G):
    """Return node counts by type and the most connected hubs."""
    type_counts = {}
    for _, attrs in G.nodes(data=True):
        ntype = attrs.get("node_type", "Other")
        type_counts[ntype] = type_counts.get(ntype, 0) + 1

    top_hubs = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:10]
    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "node_types": type_counts,
        "top_hubs": [(node, deg) for node, deg in top_hubs],
    }


def create_plotly_graph(G, title="Cyber Threat Intelligence Knowledge Graph"):
    """Convert a NetworkX graph into an interactive dark-theme Plotly figure."""
    if G.number_of_nodes() == 0:
        return go.Figure().update_layout(
            title="No graph data available. Run `python main.py` first.",
            template="plotly_dark",
        )

    pos = nx.spring_layout(G, seed=42, k=0.75)

    edge_x = []
    edge_y = []
    for src, dst in G.edges():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line={"width": 0.9, "color": "#475569"},
        hoverinfo="none",
        mode="lines",
        showlegend=False,
    )

    # Group nodes by type so the legend lets users toggle layers on/off!
    traces = [edge_trace]
    nodes_by_type = {}
    for node_id, attrs in G.nodes(data=True):
        ntype = attrs.get("node_type", "Other")
        nodes_by_type.setdefault(ntype, []).append((node_id, attrs))

    for ntype, items in nodes_by_type.items():
        node_x = [pos[nid][0] for nid, _ in items]
        node_y = [pos[nid][1] for nid, _ in items]
        labels = [attrs.get("label", nid) for nid, attrs in items]
        hover_texts = [
            f"<b>{attrs.get('label', nid)}</b><br>Type: {ntype}<br>{attrs.get('info', '')}<br>Connections: {G.degree(nid)}"
            for nid, attrs in items
        ]
        sizes = [min(34, 12 + G.degree(nid) * 2.5) for nid, _ in items]

        traces.append(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                name=ntype,
                text=labels if len(G.nodes()) <= 55 else "",
                textposition="top center",
                textfont={"size": 9, "color": "#e2e8f0"},
                hoverinfo="text",
                hovertext=hover_texts,
                marker={
                    "size": sizes,
                    "color": NODE_COLORS.get(ntype, "#94a3b8"),
                    "line": {"width": 1, "color": "#0f172a"},
                },
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        template="plotly_dark",
        hovermode="closest",
        margin={"b": 20, "l": 10, "r": 10, "t": 45},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        legend={"title": "Node Types"},
    )
    return fig


def save_graph_html(fig, filename="threat_knowledge_graph.html"):
    """Save the interactive knowledge graph HTML report."""
    GRAPH_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GRAPH_REPORTS_DIR / filename
    fig.write_html(out_path)
    return out_path


def run_knowledge_graph():
    """Build, summarize, and export the Phase 8 Knowledge Graph."""
    print("=" * 70)
    print("PHASE 8: CYBER THREAT KNOWLEDGE GRAPH (NETWORKX)")
    print("=" * 70)

    G = build_threat_graph(max_cves=35)
    summary = get_graph_summary(G)

    print(f"Total nodes : {summary['total_nodes']}")
    print(f"Total edges : {summary['total_edges']}")
    if summary["total_nodes"] == 0:
        print("No data found. Run `python main.py` first.")
        return

    print("\nNodes by Type:")
    for ntype, count in summary["node_types"].items():
        print(f"  {ntype:<16}: {count}")

    print("\nTop Connected Nodes (Hubs):")
    for node, deg in summary["top_hubs"]:
        print(f"  {node:<26}: {deg} connection(s)")

    fig = create_plotly_graph(G)
    out_path = save_graph_html(fig)
    print(f"\nSaved interactive Knowledge Graph HTML to: {out_path}")
    print("Phase 8 Knowledge Graph complete!")


if __name__ == "__main__":
    run_knowledge_graph()
