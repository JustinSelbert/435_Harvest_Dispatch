"""
Harvest dispatch Gymnasium environment.

Trucks route harvested bins from fields to packinghouses to minimize spoilage.
Bins carry a harvest timestamp; any bin that exceeds shelf_life steps is discarded.

MDP:
  State  : field bin counts + ages, truck positions/states/loads, PH queue levels
  Action : MultiDiscrete([n_fields + n_ph + 1] * n_trucks)
           0..n_fields-1 = go to field, n_fields..n_fields+n_ph-1 = go to PH,
           last = stay/idle
  Reward : -spoilage_penalty * bins_expired
           -urgency_penalty * sum(urgency * bins per field)
           -overflow_penalty * bins_lost_to_full_queue
           -idle_truck_penalty * idle_trucks_when_bins_exist

Action masking (for MaskablePPO):
  - Empty idle truck  -> can only go to fields or stay
  - Loaded idle truck -> can only go to PHs or stay
  - Non-idle truck    -> stay only
"""

import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import yaml

from env.entities import Field, Truck, Packinghouse, TruckState


class HarvestDispatchEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self, config_path="config.yaml", config_override=None):
        super().__init__()

        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        if config_override:
            cfg.update(config_override)
        self.cfg = cfg

        self.n_fields      = cfg["n_fields"]
        self.n_trucks      = cfg["n_trucks"]
        self.n_ph          = cfg["n_packinghouses"]
        self.episode_steps = cfg["episode_steps"]
        self.shelf_life    = cfg["shelf_life"]

        self.n_act = self.n_fields + self.n_ph + 1
        self.STAY  = self.n_act - 1

        obs_dim = 3*self.n_fields + 5*self.n_trucks + 3*self.n_ph + 2
        self.observation_space = spaces.Box(0.0, 1.0, (obs_dim,), dtype=np.float32)
        self.action_space      = spaces.MultiDiscrete([self.n_act] * self.n_trucks)

        grid  = cfg["grid_size"]
        speed = cfg["truck_speed"]
        self.max_travel = math.ceil(grid * math.sqrt(2) / speed) + 1

        self.fields        = []
        self.trucks        = []
        self.packinghouses = []
        self.step_count    = 0
        self.total_spoiled = 0
        self.rng           = None

    # -------------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.rng           = np.random.default_rng(seed)
        self.step_count    = 0
        self.total_spoiled = 0

        grid = self.cfg["grid_size"]

        if self.cfg.get("fixed_field_positions") is not None:
            f_pos = self.cfg["fixed_field_positions"]
        else:
            f_pos = [(float(self.rng.uniform(1, grid - 1)),
                      float(self.rng.uniform(1, grid - 1)))
                     for _ in range(self.n_fields)]

        self.fields = []
        for i, (x, y) in enumerate(f_pos[:self.n_fields]):
            rate = float(max(0.1, self.rng.normal(
                self.cfg["harvest_rate_mean"], self.cfg["harvest_rate_std"])))
            self.fields.append(Field(field_id=i, x=x, y=y, harvest_rate=rate))

        if self.cfg.get("fixed_ph_positions") is not None:
            ph_pos = self.cfg["fixed_ph_positions"]
        else:
            ph_pos = [(float(self.rng.uniform(1, grid - 1)),
                       float(self.rng.uniform(1, grid - 1)))
                      for _ in range(self.n_ph)]

        self.packinghouses = []
        for i, (x, y) in enumerate(ph_pos[:self.n_ph]):
            self.packinghouses.append(Packinghouse(
                ph_id=i, x=x, y=y,
                queue_capacity=self.cfg["queue_capacity"],
                service_rate=self.cfg["service_rate"],
            ))

        self.trucks = []
        for i in range(self.n_trucks):
            self.trucks.append(Truck(
                truck_id=i,
                x=float(self.rng.uniform(0, grid)),
                y=float(self.rng.uniform(0, grid)),
            ))

        return self._get_obs(), {}

    # -------------------------------------------------------------------------

    def step(self, action):
        self.step_count += 1

        step_overflow = self._advance_trucks()
        self._process_packinghouses()
        self._generate_bins()

        # urgency signal computed BEFORE expiry so the agent gets a gradient
        # toward acting before bins cross the threshold, not only after
        urgency_pressure = self._urgency_pressure()

        step_spoiled = self._expire_bins()
        self.total_spoiled += step_spoiled

        self._dispatch(action)
        self._auto_load()

        reward = self._compute_reward(step_spoiled, step_overflow, urgency_pressure)
        obs    = self._get_obs()

        terminated = False
        truncated  = self.step_count >= self.episode_steps

        info = {
            "step_spoiled":   step_spoiled,
            "step_overflow":  step_overflow,
            "total_spoiled":  self.total_spoiled,
            "bins_in_fields": sum(len(f.bins) for f in self.fields),
        }
        return obs, float(reward), terminated, truncated, info

    # -------------------------------------------------------------------------
    # Internal dynamics
    # -------------------------------------------------------------------------

    def _advance_trucks(self):
        overflow = 0
        for truck in self.trucks:
            s = truck.state

            if s == TruckState.EN_ROUTE_TO_FIELD:
                truck.steps_remaining -= 1
                if truck.steps_remaining <= 0:
                    dest = self.fields[truck.dest_id]
                    truck.x, truck.y = dest.x, dest.y
                    truck.state = TruckState.LOADING
                    truck.timer = self.cfg["loading_time"]

            elif s == TruckState.LOADING:
                truck.timer -= 1
                if truck.timer <= 0:
                    field = self.fields[truck.dest_id]
                    space = self.cfg["truck_capacity"] - truck.current_load
                    take  = min(len(field.bins), space)
                    truck.load.extend(field.bins[:take])
                    field.bins = field.bins[take:]
                    truck.state = TruckState.IDLE

            elif s == TruckState.EN_ROUTE_TO_PH:
                truck.steps_remaining -= 1
                if truck.steps_remaining <= 0:
                    ph = self.packinghouses[truck.dest_id]
                    truck.x, truck.y = ph.x, ph.y
                    space        = ph.queue_capacity - len(ph.queue)
                    overflow_here = max(0, len(truck.load) - space)
                    ph.queue.extend(truck.load[:space])
                    overflow    += overflow_here
                    truck.load   = []
                    truck.state  = TruckState.IDLE

        return overflow

    def _process_packinghouses(self):
        for ph in self.packinghouses:
            n = min(self.cfg["service_rate"], len(ph.queue))
            ph.queue = ph.queue[n:]
            ph.total_processed += n

    def _generate_bins(self):
        """Harvest rate tapers linearly from morning_peak to afternoon_low."""
        t_frac     = self.step_count / self.episode_steps
        rate_scale = (self.cfg["morning_peak"]
                      - (self.cfg["morning_peak"] - self.cfg["afternoon_low"]) * t_frac)

        max_q = self.cfg["max_field_queue"]
        for field in self.fields:
            n_new = int(self.rng.poisson(field.harvest_rate * rate_scale))
            n_new = min(n_new, max_q - len(field.bins))
            if n_new > 0:
                field.bins.extend([self.step_count] * n_new)

    def _urgency_pressure(self):
        """Sum of (urgency × bin_count) per field; urgency = oldest_age / shelf_life."""
        pressure = 0.0
        t        = self.step_count
        sl       = self.shelf_life
        for field in self.fields:
            if field.bins:
                oldest  = t - min(field.bins)
                urgency = min(1.0, oldest / sl)
                pressure += urgency * len(field.bins)
        return pressure

    def _expire_bins(self):
        t         = self.step_count
        threshold = self.shelf_life
        total     = 0
        for field in self.fields:
            before     = len(field.bins)
            field.bins = [ts for ts in field.bins if t - ts < threshold]
            total     += before - len(field.bins)
        for ph in self.packinghouses:
            before   = len(ph.queue)
            ph.queue = [ts for ts in ph.queue if t - ts < threshold]
            total   += before - len(ph.queue)
        return total

    def _dispatch(self, action):
        for i, truck in enumerate(self.trucks):
            if not truck.is_idle:
                continue
            dest = int(action[i])
            if dest == self.STAY:
                continue

            if dest < self.n_fields:
                field  = self.fields[dest]
                dist   = math.hypot(truck.x - field.x, truck.y - field.y)
                travel = max(1, math.ceil(dist / self.cfg["truck_speed"]))
                truck.state           = TruckState.EN_ROUTE_TO_FIELD
                truck.dest_type       = "field"
                truck.dest_id         = dest
                truck.steps_remaining = travel
            else:
                ph_idx = dest - self.n_fields
                ph     = self.packinghouses[ph_idx]
                dist   = math.hypot(truck.x - ph.x, truck.y - ph.y)
                travel = max(1, math.ceil(dist / self.cfg["truck_speed"]))
                truck.state           = TruckState.EN_ROUTE_TO_PH
                truck.dest_type       = "ph"
                truck.dest_id         = ph_idx
                truck.steps_remaining = travel

    def _auto_load(self):
        """Start loading if an idle truck is parked at a field with bins.

        Prevents a deadlock where a truck waits an extra step after new bins
        arrive at its current field before it starts loading.
        """
        cap = self.cfg["truck_capacity"]
        for truck in self.trucks:
            if not truck.is_idle:
                continue
            if truck.dest_type != "field" or truck.dest_id is None:
                continue
            field = self.fields[truck.dest_id]
            if len(field.bins) > 0 and truck.current_load < cap:
                truck.state = TruckState.LOADING
                truck.timer = self.cfg["loading_time"]

    def _compute_reward(self, step_spoiled, step_overflow, urgency_pressure):
        cfg = self.cfg
        r   = 0.0
        r  -= cfg["spoilage_penalty"]  * step_spoiled
        r  -= cfg["overflow_penalty"]  * step_overflow
        r  -= cfg["urgency_penalty"]   * urgency_pressure
        if sum(len(f.bins) for f in self.fields) > 0:
            idle = sum(1 for t in self.trucks if t.is_idle)
            r   -= cfg["idle_truck_penalty"] * idle
        return r

    # -------------------------------------------------------------------------
    # Observation
    # -------------------------------------------------------------------------

    def _get_obs(self):
        cfg       = self.cfg
        grid      = cfg["grid_size"]
        max_q     = cfg["max_field_queue"]
        cap       = cfg["truck_capacity"]
        threshold = self.shelf_life
        t         = self.step_count

        obs = []

        for field in self.fields:
            n = len(field.bins)
            obs.append(n / max_q)
            if n > 0:
                oldest   = t - min(field.bins)
                mean_age = t - sum(field.bins) / n
            else:
                oldest = mean_age = 0.0
            obs.append(min(oldest / threshold, 1.0))
            obs.append(min(mean_age / threshold, 1.0))

        n_states = len(TruckState)
        for truck in self.trucks:
            obs.append(int(truck.state) / (n_states - 1))
            obs.append(truck.current_load / cap)
            obs.append(truck.x / grid)
            obs.append(truck.y / grid)
            obs.append(min(truck.steps_remaining / self.max_travel, 1.0))

        for ph in self.packinghouses:
            obs.append(len(ph.queue) / ph.queue_capacity)
            obs.append(ph.x / grid)
            obs.append(ph.y / grid)

        obs.append(t / self.episode_steps)
        obs.append(min(self.total_spoiled / max(1, self.n_fields * max_q), 1.0))

        return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

    # -------------------------------------------------------------------------
    # Action masking (for MaskablePPO)
    # -------------------------------------------------------------------------

    def action_masks(self):
        """Flat bool array of shape (n_trucks * n_act,)."""
        masks = np.zeros((self.n_trucks, self.n_act), dtype=bool)
        for i, truck in enumerate(self.trucks):
            if not truck.is_idle:
                masks[i, self.STAY] = True
            elif truck.current_load > 0:
                masks[i, self.n_fields : self.n_fields + self.n_ph] = True
                masks[i, self.STAY] = True
            else:
                masks[i, : self.n_fields] = True
                masks[i, self.STAY] = True
        return masks.flatten()

    # -------------------------------------------------------------------------

    def render(self):
        pass

    def close(self):
        pass
