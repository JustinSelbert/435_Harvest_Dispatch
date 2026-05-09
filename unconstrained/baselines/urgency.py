# Urgency-weighted greedy baseline.
#
# Empty trucks: go to the field with the highest (urgency * bin_count) score,
# where urgency = oldest_age / shelf_life. This prioritizes fields whose bins
# are closest to spoiling over simply the nearest field.
#
# Loaded trucks: same as nearest (go to nearest PH).

import math
import numpy as np


def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def urgency_policy(env):
    action = np.full(env.n_trucks, env.STAY, dtype=int)
    shelf_life = env.shelf_life
    t = env.step_count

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
            def score(jf):
                j, f = jf
                oldest_age = t - min(f.bins)
                urgency    = min(1.0, oldest_age / shelf_life)
                return urgency * len(f.bins)

            best = max(fields_with_bins, key=score)
            action[i] = best[0]

    return action
