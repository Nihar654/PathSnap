
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data/Student folder/train")

results = []

folders = sorted(p for p in DATA.iterdir() if p.is_dir())

print("Inspecting", len(folders), "training trips...\n")

for folder in folders:

    trip_id = folder.name

    try:
        track = np.atleast_2d(
            np.loadtxt(folder / f"{trip_id}.track")
        )

        arcs = np.atleast_2d(
            np.loadtxt(folder / f"{trip_id}.arcs", dtype=int)
        )

        route = np.atleast_1d(
            np.loadtxt(folder / f"{trip_id}.route", dtype=int)
        ).astype(int)

        nodes = np.atleast_2d(
            np.loadtxt(folder / f"{trip_id}.nodes")
        )

        # GPS timing and movement
        time_gaps = np.diff(track[:, 2])

        lat0 = np.mean(track[:, 1])
        scale_x = 111320 * np.cos(np.radians(lat0))
        scale_y = 110540

        gps_x = track[:, 0] * scale_x
        gps_y = track[:, 1] * scale_y

        gps_distances = np.hypot(
            np.diff(gps_x),
            np.diff(gps_y)
        )

        # Validate route arc IDs
        valid_route = (
            np.all(route >= 0)
            and np.all(route < len(arcs))
        )

        # Check consecutive route connectivity
        if valid_route and len(route) > 1:
            connected = np.sum(
                arcs[route[:-1], 1]
                == arcs[route[1:], 0]
            )
            route_pairs = len(route) - 1
        else:
            connected = 0
            route_pairs = 0

        # Validate arc node references
        valid_arcs = (
            np.all(arcs[:, 0] >= 0)
            and np.all(arcs[:, 1] >= 0)
            and np.all(arcs[:, 0] < len(nodes))
            and np.all(arcs[:, 1] < len(nodes))
        )

        results.append({
            "trip_id": trip_id,
            "gps_observations": len(track),
            "arcs": len(arcs),
            "route_arcs": len(route),
            "valid_route": valid_route,
            "valid_arc_nodes": valid_arcs,
            "connected_pairs": connected,
            "total_route_pairs": route_pairs,
            "time_gap_max": (
                np.max(time_gaps) if len(time_gaps) else 0
            ),
            "gps_step_median": (
                np.median(gps_distances)
                if len(gps_distances) else 0
            ),
            "gps_step_p95": (
                np.percentile(gps_distances, 95)
                if len(gps_distances) else 0
            )
        })

    except Exception as error:
        print("Error in", trip_id, ":", error)


df = pd.DataFrame(results)

print("\n========== TRIP SUMMARY ==========")
print("Successfully inspected:", len(df))
print("Trips with valid route IDs:", df["valid_route"].sum())
print("Trips with valid arc nodes:", df["valid_arc_nodes"].sum())

print(
    "Overall route connectivity:",
    round(
        100 * df["connected_pairs"].sum()
        / max(1, df["total_route_pairs"].sum()),
        2
    ),
    "%"
)

print("\n========== GPS SUMMARY ==========")
print(df[[
    "gps_observations",
    "time_gap_max",
    "gps_step_median",
    "gps_step_p95"
]].describe().round(2))

print("\n========== ROUTE CONNECTIVITY ==========")
print(
    df[[
        "trip_id",
        "connected_pairs",
        "total_route_pairs"
    ]].to_string(index=False)
)

output = Path("results/hmm_data_inspection.csv")
df.to_csv(output, index=False)

print("\nSaved inspection results to:", output)
