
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

print("Inspecting transition density across", len(folders), "trips...\n")

for folder in folders:

    trip_id = folder.name

    try:
        arcs = np.atleast_2d(
            np.loadtxt(
                folder / f"{trip_id}.arcs",
                dtype=int
            )
        )

        trip_df = df[df["trip_id"] == trip_id]

        observations = sorted(
            trip_df["observation"].unique()
        )

        total_candidate_pairs = 0
        connected_candidate_pairs = 0
        total_possible_pairs = 0

        correct_pairs_checked = 0
        correct_pairs_connected = 0

        for obs in observations[:-1]:

            current = trip_df[
                trip_df["observation"] == obs
            ]

            next_obs = obs + 1

            following = trip_df[
                trip_df["observation"] == next_obs
            ]

            if following.empty:
                continue

            current_ids = current["arc_id"].to_numpy(dtype=int)
            next_ids = following["arc_id"].to_numpy(dtype=int)

            # Check all candidate-to-candidate transitions.
            connected = (
                arcs[current_ids, 1][:, None]
                == arcs[next_ids, 0][None, :]
            )

            possible = connected.size
            connected_count = int(np.sum(connected))

            total_possible_pairs += possible
            connected_candidate_pairs += connected_count

            if connected_count > 0:
                total_candidate_pairs += 1

            # Check approximate correct-label transitions.
            current_correct = current[
                current["label"] == 1
            ]["arc_id"].to_numpy(dtype=int)

            next_correct = following[
                following["label"] == 1
            ]["arc_id"].to_numpy(dtype=int)

            if len(current_correct) and len(next_correct):

                correct_matrix = (
                    arcs[current_correct, 1][:, None]
                    == arcs[next_correct, 0][None, :]
                )

                correct_pairs_checked += correct_matrix.size
                correct_pairs_connected += int(
                    np.sum(correct_matrix)
                )

        results.append({
            "trip_id": trip_id,
            "observation_pairs": len(observations) - 1,
            "pairs_with_connection": total_candidate_pairs,
            "candidate_pair_coverage_pct": (
                100 * total_candidate_pairs
                / max(1, len(observations) - 1)
            ),
            "all_possible_pairs": total_possible_pairs,
            "connected_pairs": connected_candidate_pairs,
            "transition_density_pct": (
                100 * connected_candidate_pairs
                / max(1, total_possible_pairs)
            ),
            "correct_pairs_checked": correct_pairs_checked,
            "correct_pairs_connected": correct_pairs_connected,
            "correct_pair_density_pct": (
                100 * correct_pairs_connected
                / max(1, correct_pairs_checked)
            )
        })

    except Exception as error:
        print("Error in", trip_id, ":", error)


result_df = pd.DataFrame(results)

print("\n========== PER-TRIP TRANSITION DENSITY ==========")
print(result_df.round(3).to_string(index=False))

total_possible = result_df["all_possible_pairs"].sum()
total_connected = result_df["connected_pairs"].sum()

correct_total = result_df["correct_pairs_checked"].sum()
correct_connected = result_df["correct_pairs_connected"].sum()

print("\n========== OVERALL RESULTS ==========")

print(
    "Overall candidate-pair transition density:",
    round(100 * total_connected / max(1, total_possible), 3),
    "%"
)

print(
    "Overall correct-label pair connectivity:",
    round(100 * correct_connected / max(1, correct_total), 3),
    "%"
)

output = Path("results/transition_density_inspection.csv")
result_df.to_csv(output, index=False)

print("\nSaved results to:", output)
