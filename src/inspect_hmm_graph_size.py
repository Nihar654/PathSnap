
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data/Student folder/student_test")
CANDIDATES = Path("results/student_test_candidates.csv")

df = pd.read_csv(
    CANDIDATES,
    dtype={"trip_id": str}
)

results = []

folders = sorted(
    p for p in DATA.iterdir()
    if p.is_dir()
)

print("Inspecting graph sizes for", len(folders), "trips...\n")

for folder in folders:

    trip_id = folder.name

    try:
        arcs = np.atleast_2d(
            np.loadtxt(
                folder / f"{trip_id}.arcs",
                dtype=int
            )
        )

        nodes = np.atleast_2d(
            np.loadtxt(
                folder / f"{trip_id}.nodes"
            )
        )

        trip_df = df[df["trip_id"] == trip_id]

        candidate_arc_ids = np.unique(
            trip_df["arc_id"].to_numpy(dtype=int)
        )

        candidate_arcs = arcs[candidate_arc_ids]

        candidate_nodes = np.unique(
            candidate_arcs.flatten()
        )

        results.append({
            "trip_id": trip_id,
            "total_nodes": len(nodes),
            "total_arcs": len(arcs),
            "candidate_rows": len(trip_df),
            "unique_candidate_arcs": len(candidate_arc_ids),
            "unique_candidate_nodes": len(candidate_nodes),
            "candidate_arc_pct": (
                100 * len(candidate_arc_ids) / len(arcs)
            ),
            "candidate_node_pct": (
                100 * len(candidate_nodes) / len(nodes)
            )
        })

    except Exception as error:
        print("Error in", trip_id, ":", error)


result_df = pd.DataFrame(results)

print("\n========== PER-TRIP GRAPH SIZE ==========")
print(result_df.round(2).to_string(index=False))

print("\n========== OVERALL SUMMARY ==========")

for column in [
    "total_nodes",
    "total_arcs",
    "unique_candidate_arcs",
    "unique_candidate_nodes"
]:
    print(
        column,
        "mean:",
        round(result_df[column].mean(), 2),
        "max:",
        int(result_df[column].max())
    )

output = Path("results/hmm_graph_size_inspection.csv")
result_df.to_csv(output, index=False)

print("\nSaved results to:", output)
