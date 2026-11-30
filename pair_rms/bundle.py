"""交换包解析：把每像素的物理排列解释成复数对。

只负责把 ``inputs/exchange.json`` 这样的交换包读成内存结构，
不做任何数值运算。字段含义见仓库根目录的《交换格式.md》。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Format:
    """一个外部定点码档位：有符号整数，最近偶数舍入并饱和，再乘尺度解码。"""

    name: str
    bits: int
    scale: float
    tolerance: float

    @property
    def cells_per_code(self) -> int:
        """每个数码占的单元数：8 位一个单元，12 位两个单元。"""
        return -(-self.bits // 8)

    @property
    def qmin(self) -> int:
        return -(1 << (self.bits - 1))

    @property
    def qmax(self) -> int:
        return (1 << (self.bits - 1)) - 1


@dataclass(frozen=True)
class GroupSpec:
    """像素组：按复通道顺序给出槽位，逐像素独立运算。"""

    id: str
    channels: tuple[str, ...]
    min_pairs: int
    max_norm: float
    slots: tuple[str, ...]


@dataclass(frozen=True)
class RequestSpec:
    """一次部署/训练请求：选择捕获、标定版本，以及是否启用更完整的有效位。"""

    id: str
    capture: str
    cal: str
    extra_valid: bool


@dataclass(frozen=True)
class ConsumerSpec:
    """训练调用方：按自己的解码误差门槛和声明的完整范围决定领取资格。"""

    id: str
    train_tolerance: float
    complete: tuple[str, ...]


@dataclass
class Bundle:
    """解析后的交换包。数组保持原始物理排列，解释发生在算子内部。"""

    channels: list[str]
    captures: dict[str, dict[str, Any]]
    additional_valid: list[list[int]]
    calibration: dict[str, dict[str, dict[str, list[float]]]]
    groups: list[GroupSpec]
    formats: list[Format]
    cell_cap: int
    priority: dict[str, float]
    work_cells: int
    epsilon: float
    requests: list[RequestSpec]
    upstream: dict[str, list[list[float]]]
    consumers: list[ConsumerSpec]
    default_train_tolerance: float

    def request(self, request_id: str) -> RequestSpec:
        for req in self.requests:
            if req.id == request_id:
                return req
        raise KeyError(f"未知请求: {request_id!r}")

    def consumer(self, consumer_id: str) -> ConsumerSpec:
        for con in self.consumers:
            if con.id == consumer_id:
                return con
        raise KeyError(f"未知训练调用方: {consumer_id!r}")


def parse_bundle(raw: dict[str, Any]) -> Bundle:
    """把 JSON 字典解析成 :class:`Bundle`，并做结构性校验。"""
    device = raw["consumer"]
    formats = [
        Format(name=str(name), bits=int(bits), scale=float(scale),
               tolerance=float(device["tolerance"][i]))
        for i, (name, bits, scale) in enumerate(device["formats"])
    ]
    groups = []
    for g in raw["groups"]:
        slots = tuple(g["slots"])
        channels = tuple(g["channels"])
        if len(slots) != len(channels):
            raise ValueError(f"组 {g['id']!r} 的 slots 与 channels 数量不一致")
        groups.append(GroupSpec(
            id=str(g["id"]), channels=channels, min_pairs=int(g["min_pairs"]),
            max_norm=float(g["max_norm"]), slots=slots,
        ))
    requests = [
        RequestSpec(id=str(r["id"]), capture=str(r["capture"]), cal=str(r["cal"]),
                    extra_valid=bool(r["extra_valid"]))
        for r in raw["requests"]
    ]
    consumers = [
        ConsumerSpec(id=str(c["id"]), train_tolerance=float(c["train_tolerance"]),
                     complete=tuple(c["complete"]))
        for c in raw.get("consumers", [])
    ]
    bundle = Bundle(
        channels=list(raw["channels"]),
        captures={c["id"]: c for c in raw["captures"]},
        additional_valid=raw["additional_valid"],
        calibration=raw["calibration"],
        groups=groups,
        formats=formats,
        cell_cap=int(device["cell_cap"]),
        priority={k: float(v) for k, v in device["priority"].items()},
        work_cells=int(device["work_cells"]),
        epsilon=float(device["epsilon"]),
        requests=requests,
        upstream=raw["upstream"],
        consumers=consumers,
        default_train_tolerance=float(device.get("train_tolerance", 0.0)),
    )
    _check_references(bundle)
    return bundle


def _check_references(bundle: Bundle) -> None:
    for req in bundle.requests:
        if req.capture not in bundle.captures:
            raise KeyError(f"请求 {req.id!r} 引用了未知捕获 {req.capture!r}")
        if req.cal not in bundle.calibration:
            raise KeyError(f"请求 {req.id!r} 引用了未知标定 {req.cal!r}")
    known_channels = set(bundle.channels)
    for g in bundle.groups:
        unknown = [c for c in g.channels if c not in known_channels]
        if unknown:
            raise KeyError(f"组 {g.id!r} 引用了未知通道 {unknown}")
        if len(bundle.upstream.get(g.id, ())) != len(g.channels):
            raise ValueError(f"组 {g.id!r} 的 upstream 与通道数不一致")
    for cap in bundle.captures.values():
        if set(cap["bindings"]) != known_channels:
            raise KeyError(f"捕获 {cap['id']!r} 的 bindings 与通道表不一致")


def load_bundle(path: str | Path) -> Bundle:
    """从磁盘读取交换包。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_bundle(raw)
