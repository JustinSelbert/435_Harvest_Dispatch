# MIP-style assignment baseline using the Hungarian algorithm.
#
# For empty trucks: solves a min-cost assignment problem — each truck gets a
# unique field, chosen to minimize travel_time / (urgency * inventory). For
# loaded trucks: greedy, picks the least-congested PH independently per truck.
#
# "MIP" is a slight misnomer — it's really just linear assignment (no integer
# programming). Uses scipy.optimize.linear_sum_assignment (O(n^3)).

import math
import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e6


def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def mip_policy(env):
    action = np.full(env.n_trucks, env.STAY, dtype=int)

    empty_trucks  = [t for t in env.trucks if t.is_idle and t.current_load == 0]
    loaded_trucks = [t for t in env.trucks if t.is_idle and t.current_load > 0]

    for truck in loaded_trucks:
        best = min(range(env.n_ph),
                   key=lambda j: (len(env.packinghouses[j].queue),
                                  _dist(truck.x, truck.y,
                                        env.packinghouses[j].x,
                                        env.packinghouses[j].y)))
        action[truck.truck_id] = env.n_fields + best

    fields_with_bins = [(j, f) for j, f in enumerate(env.fields) if f.bins]
    if not empty_trucks or not fields_with_bins:
        return action

    n_e = len(empty_trucks)
    n_f = len(fields_with_bins)
    t   = env.step_count
    sl  = env.shelf_life

    cost = np.full((n_e, n_f), _BIG, dtype=np.float64)
    for r, truck in enumerate(empty_trucks):
        for c, (j, field) in enumerate(fields_with_bins):
            travel  = max(1.0, _dist(truck.x, truck.y, field.x, field.y)
                          / env.cfg["truck_speed"])
            oldest    = t - min(field.bins)
            remaining = max(1, sl - oldest)
            emergency = sl / remaining
            if travel >= remaining:
                emergency = sl * 5.0
            benefit    = emergency * (1.0 + len(field.bins) / 10.0)
            cost[r, c] = travel / benefit

    if n_e <= n_f:
        # fewer trucks than fields: Hungarian gives unique global optimum
        row_idx, col_idx = linear_sum_assignment(cost)
        for r, c in zip(row_idx, col_idx):
            action[empty_trucks[r].truck_id] = fields_with_bins[c][0]
    else:
        # more trucks than fields: assign first n_f trucks optimally, rest greedily
        row_idx, col_idx = linear_sum_assignment(cost[:n_f])
        assigned = set()
        for r, c in zip(row_idx, col_idx):
            action[empty_trucks[r].truck_id] = fields_with_bins[c][0]
            assigned.add(c)
        for r in range(n_f, n_e):
            adjusted = cost[r].copy()
            for c in assigned:
                adjusted[c] += 3.0
            best_c = int(np.argmin(adjusted))
            action[empty_trucks[r].truck_id] = fields_with_bins[best_c][0]

    return action
