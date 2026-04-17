from typing import Dict, Mapping, Sequence, Tuple


def schedule_job(
    forecast: Sequence[float],
    duration: int,
    deadline: int,
    power: float = 1.0,
    earliest_start: int = 0,
    force_nonzero_start: bool = False,
) -> Tuple[int, float]:
    if duration <= 0:
        raise ValueError("duration must be > 0")
    if deadline <= 0:
        raise ValueError("deadline must be > 0")
    if power <= 0:
        raise ValueError("power must be > 0")
    if earliest_start < 0:
        raise ValueError("earliest_start must be >= 0")

    horizon = min(deadline, len(forecast))
    max_start = horizon - duration
    if max_start < 0:
        raise ValueError("duration exceeds available forecast window")

    candidate_starts = []
    for t in range(earliest_start, max_start + 1):
        if force_nonzero_start and t == 0:
            continue
        candidate_starts.append(t)

    if not candidate_starts:
        raise ValueError("No valid start times under the provided constraints")

    best_start = candidate_starts[0]
    min_carbon = float("inf")

    for t in candidate_starts:
        window = forecast[t : t + duration]
        carbon = float(sum(window)) * power

        if carbon < min_carbon:
            min_carbon = carbon
            best_start = t

    return best_start, min_carbon


def schedule_multi_region(
    region_forecasts: Mapping[str, Sequence[float]],
    duration: int,
    deadline: int,
    power: float = 1.0,
    earliest_start: int = 0,
    force_nonzero_start: bool = False,
) -> Dict[str, float]:
    if not region_forecasts:
        raise ValueError("region_forecasts cannot be empty")

    best = {"region": None, "time": None, "carbon": float("inf")}

    for region, forecast in region_forecasts.items():
        start_time, carbon = schedule_job(
            forecast,
            duration,
            deadline,
            power,
            earliest_start=earliest_start,
            force_nonzero_start=force_nonzero_start,
        )
        if carbon < best["carbon"]:
            best = {"region": region, "time": start_time, "carbon": carbon}

    return best
