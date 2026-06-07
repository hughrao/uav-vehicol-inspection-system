from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class BaseStation:
    name: str
    x: float
    y: float
    priority: int


DEFAULT_STATIONS = [
    BaseStation("S-01", 2500, 3000, 3),
    BaseStation("S-02", 4300, 6400, 2),
    BaseStation("S-03", 6900, 4700, 1),
    BaseStation("S-04", 9300, 8500, 2),
    BaseStation("S-05", 11800, 5600, 3),
    BaseStation("S-06", 13600, 7600, 2),
    BaseStation("S-07", 14900, 5200, 1),
    BaseStation("S-08", 17100, 7200, 3),
    BaseStation("S-09", 18600, 5900, 2),
    BaseStation("S-10", 20900, 8100, 1),
    BaseStation("S-11", 22600, 6200, 2),
    BaseStation("S-12", 24700, 7600, 3),
    BaseStation("S-13", 26300, 5400, 2),
    BaseStation("S-14", 28300, 6900, 1),
    BaseStation("S-15", 5400, 11800, 3),
    BaseStation("S-16", 7600, 13800, 2),
    BaseStation("S-17", 9800, 12000, 1),
    BaseStation("S-18", 12100, 14600, 2),
    BaseStation("S-19", 14200, 12600, 3),
    BaseStation("S-20", 15800, 15300, 2),
    BaseStation("S-21", 17600, 13500, 1),
    BaseStation("S-22", 19800, 16000, 3),
    BaseStation("S-23", 21900, 13900, 2),
    BaseStation("S-24", 23600, 16600, 1),
    BaseStation("S-25", 25800, 14700, 2),
    BaseStation("S-26", 27900, 17100, 3),
    BaseStation("S-27", 30400, 15600, 2),
    BaseStation("S-28", 32800, 18100, 3),
    BaseStation("S-29", 6400, 18400, 3),
    BaseStation("S-30", 9100, 20500, 1),
    BaseStation("S-31", 11800, 17600, 2),
    BaseStation("S-32", 14600, 21200, 3),
    BaseStation("S-33", 17400, 18600, 2),
    BaseStation("S-34", 20100, 21800, 1),
    BaseStation("S-35", 23000, 19500, 2),
    BaseStation("S-36", 26000, 21400, 1),
    BaseStation("S-37", 28900, 18900, 3),
    BaseStation("S-38", 31600, 20800, 2),
    BaseStation("S-39", 34000, 19200, 1),
    BaseStation("S-40", 15800, 2500, 1),
    BaseStation("S-41", 18400, 3400, 3),
    BaseStation("S-42", 21400, 2100, 2),
    BaseStation("S-43", 24100, 4100, 1),
    BaseStation("S-44", 26800, 2800, 3),
    BaseStation("S-45", 30100, 2100, 2),
    BaseStation("S-46", 31400, 3900, 3),
    BaseStation("S-47", 32700, 1700, 1),
    BaseStation("S-48", 33900, 4700, 2),
    BaseStation("S-49", 35100, 3000, 3),
    BaseStation("S-50", 33300, 6900, 1),
]


def clone_stations(stations: Iterable[BaseStation]) -> List[BaseStation]:
    return [BaseStation(station.name, station.x, station.y, station.priority) for station in stations]
