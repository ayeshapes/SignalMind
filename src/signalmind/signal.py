"""Illustrative fixed-time signal planning with Webster's method."""

# Assumptions
SAT_FLOW = 1800  # saturation flow per approach, vehicles per hour of green
LOST_PER_PHASE = 4  # lost time per phase, seconds; one phase per approach
MIN_CYCLE = 40  # seconds
MAX_CYCLE = 120  # seconds
MIN_GREEN = 7  # seconds of effective green
MAX_Y = 0.90  # cap on the sum of flow ratios, keeps the cycle formula finite
MAX_X = 0.98  # cap on degree of saturation, keeps the delay formula finite
FIXED_CYCLE = 60  # seconds


def webster_plan(flows):
    """Return (cycle, greens) for approach flows in vehicles per hour."""
    ratios = [q / SAT_FLOW for q in flows]
    lost = LOST_PER_PHASE * len(flows)
    cycle = (1.5 * lost + 5) / (1 - min(sum(ratios), MAX_Y))
    cycle = min(max(cycle, MIN_CYCLE), MAX_CYCLE)

    # Split green in proportion to flow ratios; pin short phases at the minimum.
    greens = [None] * len(flows)
    while None in greens:
        free = [i for i, g in enumerate(greens) if g is None]
        available = cycle - lost - sum(g for g in greens if g is not None)
        total = sum(ratios[i] for i in free)
        share = {i: available * (ratios[i] / total if total else 1 / len(free)) for i in free}
        short = [i for i in free if share[i] < MIN_GREEN]
        for i in short or free:
            greens[i] = MIN_GREEN if short else share[i]
    return cycle, greens


def fixed_plan(n_phases=2):
    """Return (cycle, greens) with a fixed cycle and equal greens."""
    green = (FIXED_CYCLE - LOST_PER_PHASE * n_phases) / n_phases
    return FIXED_CYCLE, [green] * n_phases


def avg_delay(flows, cycle, greens):
    """Return (flow-weighted delay in s/vehicle, oversaturated flag).

    Two-term Webster delay: uniform plus random arrivals. Above MAX_X the delay is
    computed at the cap, so it understates real delay and ignores queue carry-over.
    """
    total_delay = 0.0
    oversaturated = False
    for flow, green in zip(flows, greens, strict=True):
        if flow <= 0:
            continue
        lam = green / cycle
        x = flow / (SAT_FLOW * lam)
        oversaturated = oversaturated or x > MAX_X
        x = min(x, MAX_X)
        uniform = cycle * (1 - lam) ** 2 / (2 * (1 - lam * x))
        random = x**2 / (2 * (flow / 3600) * (1 - x))
        total_delay += flow * (uniform + random)
    total_flow = sum(q for q in flows if q > 0)
    return (total_delay / total_flow if total_flow else 0.0), oversaturated
