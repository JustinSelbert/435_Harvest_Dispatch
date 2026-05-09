from dataclasses import dataclass, field
from enum import IntEnum


class TruckState(IntEnum):
    IDLE              = 0
    EN_ROUTE_TO_FIELD = 1
    LOADING           = 2   # at field, loading bins (loading_time steps)
    EN_ROUTE_TO_PH    = 3
    WAITING_AT_DOCK   = 4   # arrived at PH but dock is at capacity; queued to unload


@dataclass
class Field:
    field_id: int
    x: float
    y: float
    harvest_rate: float  # Poisson lambda (bins/step) at baseline time-of-day
    temp_factor: float = 1.0
    bins: list = field(default_factory=list)  # harvest timestamp for each bin waiting


@dataclass
class Truck:
    truck_id: int
    x: float
    y: float
    state: TruckState = TruckState.IDLE
    load: list = field(default_factory=list)   # harvest timestamps of bins on board
    dest_type: str = None    # 'field' or 'ph'
    dest_id: int = None
    steps_remaining: int = 0
    timer: int = 0           # counts down during LOADING

    @property
    def current_load(self):
        return len(self.load)

    @property
    def is_idle(self):
        return self.state == TruckState.IDLE


@dataclass
class Packinghouse:
    ph_id: int
    x: float
    y: float
    queue_capacity: int
    service_rate: int
    dock_capacity: int = 2              # max trucks unloading simultaneously
    queue: list = field(default_factory=list)   # harvest timestamps of bins waiting
    total_processed: int = 0
