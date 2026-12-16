"""Report score differences only when the candidate pool has a reference."""


def baseline_delta(pool, score, direction):
    # compute_candidate_pool already resolves a declared metric baseline.
    base = pool.get("baseline_score")
    if base is None:
        return None, "no baseline available"
    delta = round((float(score) - float(base)) * (1 if direction == "maximize" else -1), 4)
    return delta, f"Δ={delta:+.4f} vs baseline"
