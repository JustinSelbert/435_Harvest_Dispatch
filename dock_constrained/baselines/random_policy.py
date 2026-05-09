# Random baseline — picks a uniformly random valid action each step.

import numpy as np


def random_policy(env):
    action = np.zeros(env.n_trucks, dtype=int)
    for i, truck in enumerate(env.trucks):
        if not truck.is_idle:
            action[i] = env.STAY
        elif truck.current_load > 0:
            action[i] = env.n_fields + np.random.randint(0, env.n_ph)
        else:
            action[i] = np.random.randint(0, env.n_fields)
    return action
