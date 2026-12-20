from __future__ import annotations

import struct
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MtsNode:
    x: int
    y: int
    z: int
    name: str
    param1: int
    param2: int


@dataclass(frozen=True)
class MtsSchematic:
    path: Path
    version: int
    size: tuple[int, int, int]
    yslice_probabilities: tuple[int, ...]
    names: tuple[str, ...]
    nodes: tuple[MtsNode, ...]

    @property
    def non_air_nodes(self) -> tuple[MtsNode, ...]:
        return tuple(node for node in self.nodes if node.name != "air" and node.name != "ignore")

    @property
    def material_counts(self) -> Counter[str]:
        return Counter(node.name for node in self.non_air_nodes)

    @property
    def bbox(self) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
        nodes = self.non_air_nodes
        if not nodes:
            return None
        return (
            (min(node.x for node in nodes), min(node.y for node in nodes), min(node.z for node in nodes)),
            (max(node.x for node in nodes), max(node.y for node in nodes), max(node.z for node in nodes)),
        )


def read_mts(path: Path) -> MtsSchematic:
    data = path.read_bytes()
    offset = 0
    magic = data[offset:offset + 4]
    offset += 4
    if magic != b"MTSM":
        raise ValueError(f"{path} is not an MTS schematic")
    version = struct.unpack(">H", data[offset:offset + 2])[0]
    offset += 2
    size = struct.unpack(">HHH", data[offset:offset + 6])
    offset += 6
    sx, sy, sz = size
    yslice_probabilities = tuple(data[offset:offset + sy])
    offset += sy
    name_count = struct.unpack(">H", data[offset:offset + 2])[0]
    offset += 2
    names = []
    for _ in range(name_count):
        length = struct.unpack(">H", data[offset:offset + 2])[0]
        offset += 2
        names.append(data[offset:offset + length].decode("utf-8"))
        offset += length
    payload = zlib.decompress(data[offset:])
    expected = sx * sy * sz * 4
    if len(payload) != expected:
        raise ValueError(f"{path} payload has {len(payload)} bytes, expected {expected}")
    node_count = sx * sy * sz
    content_ids = [
        struct.unpack(">H", payload[index * 2:index * 2 + 2])[0]
        for index in range(node_count)
    ]
    param1_start = node_count * 2
    param2_start = param1_start + node_count
    nodes = []
    for z in range(sz):
        for y in range(sy):
            for x in range(sx):
                index = z * sy * sx + y * sx + x
                content_id = content_ids[index]
                param1 = payload[param1_start + index]
                param2 = payload[param2_start + index]
                name = names[content_id] if content_id < len(names) else f"unknown:{content_id}"
                nodes.append(MtsNode(x=x, y=y, z=z, name=name, param1=param1, param2=param2))
    return MtsSchematic(
        path=path,
        version=version,
        size=(sx, sy, sz),
        yslice_probabilities=yslice_probabilities,
        names=tuple(names),
        nodes=tuple(nodes),
    )
