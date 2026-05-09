# Nearest-neighbor greedy baseline.
#
# Logic:
#   Empty idle truck  -> go to the closest field that actually has bins waiting.
#   Loaded idle truck -> go to the nearest packinghouse.
#
# This is the simplest sensible heuristic and a standard benchmark in
# vehicle routing (see e.g. Nazari et al. 2018 "Reinforcement Learning for
# Solving the Vehicle Routing Problem").

import math
import numpy as np


def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def nearest_policy(env):
    action = np.full(env.n_trucks, env.STAY, dtype=int)

    for i, truck in enumerate(env.trucks):
        if not truck.is_idle:
            continue

        if truck.current_load > 0:
            best = min(range(env.n_ph),
                       key=lambda j: _dist(truck.x, truck.y,
                                           env.packinghouses[j].x,
                                           env.packinghouses[j].y))
            action[i] = env.n_fields + best
        else:
            fields_with_bins = [(j, f) for j, f in enumerate(env.fields) if f.bins]
            if not fields_with_bins:
                continue
            best = min(fields_with_bins,
                       key=lambda jf: _dist(truck.x, truck.y, jf[1].x, jf[1].y))
            action[i] = best[0]

    return action
