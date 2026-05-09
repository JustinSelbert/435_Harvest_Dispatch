# MIP-style assignment baseline using the Hungarian algorithm (dock-constrained variant).
#
# Loaded truck routing accounts for dock congestion: the cost function includes
# "effective load" = queue bins + bins from en-route and waiting trucks, plus a
# dock_wait penalty for PHs already at capacity. This prevents piling trucks onto
# the nearest PH.

import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from env.entities import TruckState

_BIG = 1e6


def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def _ph_effective_load(env, ph_idx):
    """Queue length + bins from all trucks already heading to this PH."""
    ph = env.packinghouses[ph_idx]
    in_transit = sum(t.current_load for t in env.trucks
                     if t.dest_type == "ph" and t.dest_id == ph_idx
                     and t.state in (TruckState.EN_ROUTE_TO_PH,
                                     TruckState.WAITING_AT_DOCK))
    return len(ph.queue) + in_transit


def _dock_wait_count(env, ph_idx):
    """Number of trucks currently queued at this dock."""
    return sum(1 for t in env.trucks
               if t.state == TruckState.WAITING_AT_DOCK and t.dest_id == ph_idx)


def mip_policy(env):
    action = np.full(env.n_trucks, env.STAY, dtype=int)

    empty_trucks  = [t for t in env.trucks if t.is_idle and t.current_load == 0]
    loaded_trucks = [t for t in env.trucks if t.is_idle and t.current_load > 0]

    # loaded trucks: pick PH with least effective congestion, breaking ties by travel time
    for truck in loaded_trucks:
        def ph_cost(j):
            eff_load  = _ph_effective_load(env, j) / env.packinghouses[j].queue_capacity
            dock_wait = _dock_wait_count(env, j) / max(1, env.packinghouses[j].dock_capacity)
            dist      = _dist(truck.x, truck.y,
                               env.packinghouses[j].x, env.packinghouses[j].y)
            travel    = dist / env.cfg["truck_speed"]
            # weight dock congestion heavily — a full dock means the truck waits and
            # its bins age toward expiry without any progress on unloading
            return eff_load + 2.0 * dock_wait + 0.1 * travel

        best = min(range(env.n_ph), key=ph_cost)
        action[truck.truck_id] = env.n_fields + best

    # empty trucks: Hungarian assignment over fields with bins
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
            travel    = max(1.0, _dist(truck.x, truck.y, field.x, field.y)
                            / env.cfg["truck_speed"])
            oldest    = t - min(field.bins)
            remaining = max(1, sl - oldest)
            emergency = sl / remaining
            if travel >= remaining:
                emergency = sl * 5.0
            benefit    = emergency * (1.0 + len(field.bins) / 10.0)
            cost[r, c] = travel / benefit

    if n_e <= n_f:
        row_idx, col_idx = linear_sum_assignment(cost)
        for r, c in zip(row_idx, col_idx):
            action[empty_trucks[r].truck_id] = fields_with_bins[c][0]
    else:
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
