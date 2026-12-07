import networkx as nx
import pandas as pd

def analyze_graph(df: pd.DataFrame, name: str):
    G = nx.Graph()
    for _, row in df.iterrows():
        src = str(row["source_id"])
        tgt = str(row["target_id"]) if pd.notna(row["target_id"]) and str(row["target_id"]) not in ("None", "nan", "-") else None
        G.add_node(src)
        if tgt and tgt != src:
            G.add_edge(src, tgt)

    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    largest_pct = (len(comps[0]) / G.number_of_nodes() * 100) if comps else 0.0
    print(f"\n[{name}] Identity Swap Graph:")
    print(f"  Total unique identities (nodes): {G.number_of_nodes()}")
    print(f"  Swap pairs (edges): {G.number_of_edges()}")
    print(f"  Connected components: {len(comps)}")
    print(f"  Largest component size: {len(comps[0])} ({largest_pct:.1f}% of all nodes)")
    print(f"  Top 5 component sizes: {[len(c) for c in comps[:5]]}")

    # Save component assignment per source_id
    node_to_comp = {}
    for idx, c in enumerate(comps):
        for node in c:
            node_to_comp[node] = idx
    comp_df = pd.DataFrame([
        {"source_id": k, "component_id": v, "component_size": len(comps[v])}
        for k, v in node_to_comp.items()
    ])
    comp_df.to_csv(f"results/eda/{name.lower().replace(' ', '_')}_components.csv", index=False)
    return comps

if __name__ == "__main__":
    fav = pd.read_csv("results/eda/manifest_fakeavceleb_clean.csv")
    ff = pd.read_csv("results/eda/manifest_ffpp_clean.csv", dtype={"source_id": str, "target_id": str})

    print("=" * 60)
    print("STEP 5: IDENTITY GRAPH & LEAKAGE STRUCTURE")
    print("=" * 60)

    analyze_graph(fav, "FakeAVCeleb")
    analyze_graph(ff, "FFpp_c23")