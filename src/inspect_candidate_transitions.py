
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

folders = sorted(p for p in DATA.iterdir() if p.is_dir())

print("Inspecting candidate transitions across", len(folders), "trips...\n")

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

        direct_pairs = 0
        total_pairs = 0

        correct_candidate_present = 0
        total_observations = 0

        correct_transition_connected = 0
        valid_correct_transitions = 0

        for obs in observations:

            current = trip_df[
                trip_df["observation"] == obs
            ]

            current_ids = current["arc_id"].to_numpy()

            total_observations += 1

            # Candidate coverage
            correct = current[current["label"] == 1]

            if len(correct) > 0:
                correct_candidate_present += 1

            if obs == observations[-1]:
                continue

            next_obs = obs + 1

            next_candidates = trip_df[
                trip_df["observation"] == next_obs
            ]

            if next_candidates.empty:
                continue

            next_ids = next_candidates["arc_id"].to_numpy()

            total_pairs += 1

            # Direct candidate connectivity:
            # end node of current arc == start node of next arc
            connected_matrix = (
                arcs[current_ids, 1][:, None]
                == arcs[next_ids, 0][None, :]
            )

            if np.any(connected_matrix):
                direct_pairs += 1

            # Check approximate correct-label transition connectivity
            next_correct = next_candidates[
                next_candidates["label"] == 1
            ]

            if len(correct) > 0 and len(next_correct) > 0:

                valid_correct_transitions += 1

                current_correct_ids = correct["arc_id"].to_numpy()
                next_correct_ids = next_correct["arc_id"].to_numpy()

                correct_matrix = (
                    arcs[current_correct_ids, 1][:, None]
                    == arcs[next_correct_ids, 0][None, :]
                )

                if np.any(correct_matrix):
                    correct_transition_connected += 1

        results.append({
            "trip_id": trip_id,
            "observations": total_observations,
            "candidate_pairs": total_pairs,
            "pairs_with_direct_connection": direct_pairs,
            "direct_connection_pct": (
                100 * direct_pairs / max(1, total_pairs)
            ),
            "correct_candidate_coverage_pct": (
                100 * correct_candidate_present
                / max(1, total_observations)
            ),
            "correct_transitions_checked": valid_correct_transitions,
            "correct_transitions_connected_pct": (
                100 * correct_transition_connected
                / max(1, valid_correct_transitions)
            )
        })

    except Exception as error:
        print("Error in", trip_id, ":", error)


result_df = pd.DataFrame(results)

print("\n========== PER-TRIP RESULTS ==========")
print(result_df.round(2).to_string(index=False))

print("\n========== OVERALL RESULTS ==========")

total_pairs = result_df["candidate_pairs"].sum()
connected_pairs = result_df["pairs_with_direct_connection"].sum()

print(
    "Candidate pairs with at least one direct connection:",
    round(100 * connected_pairs / max(1, total_pairs), 2),
    "%"
)

print(
    "Mean candidate coverage:",
    round(result_df["correct_candidate_coverage_pct"].mean(), 2),
    "%"
)

print(
    "Mean correct-transition connectivity:",
    round(result_df["correct_transitions_connected_pct"].mean(), 2),
    "%"
)

output = Path("results/candidate_transition_inspection.csv")
result_df.to_csv(output, index=False)

print("\nSaved results to:", output)
