"""网络拓扑：节点、区域、双向链路、前缀附着。"""
from __future__ import annotations

from dataclasses import dataclass, field

from .prefix import Prefix, parse_prefix


@dataclass
class Node:
    name: str
    area: str
    # 是否启用 LFA 替代路径（影响该节点能否提供无环备份下一跳）
    lfa_enabled: bool = True
    # ABR 标志：连接多个区域的节点由拓扑自动识别，也可手工指定
    abr: bool = False


@dataclass
class Link:
    a: str
    b: str
    cost: int
    delay: float  # 单向传播时延（仿真时间单位）
    up: bool = True


@dataclass
class AttachedPrefix:
    node: str
    prefix: Prefix
    withdrawn: bool = False  # 控制面撤销标记（物理拓扑仍记录，GT 据此排除）


@dataclass
class Topology:
    nodes: dict[str, Node] = field(default_factory=dict)
    links: list[Link] = field(default_factory=list)
    attached: list[AttachedPrefix] = field(default_factory=list)
    # 聚合前缀 -> 被覆盖的区域（由该区域的 ABR 生成）
    aggregates: dict[str, Prefix] = field(default_factory=dict)

    # ---- 构造辅助 ----
    def add_node(self, name: str, area: str, lfa_enabled: bool = True,
                 abr: bool = False) -> None:
        self.nodes[name] = Node(name, area, lfa_enabled, abr)

    def add_link(self, a: str, b: str, cost: int = 10,
                 delay: float = 1.0) -> None:
        self.links.append(Link(a, b, cost, delay, True))

    def attach_prefix(self, node: str, text: str) -> Prefix:
        pfx = parse_prefix(text)
        self.attached.append(AttachedPrefix(node, pfx))
        return pfx

    def add_aggregate(self, covered_area: str, text: str) -> None:
        self.aggregates[covered_area] = parse_prefix(text)

    # ---- 查询 ----
    def adjacency(self, name: str) -> list[tuple[str, int, float]]:
        """当前 up 的邻接：(邻居, 代价, 单向时延)。"""
        out = []
        for lk in self.links:
            if not lk.up:
                continue
            if lk.a == name:
                out.append((lk.b, lk.cost, lk.delay))
            elif lk.b == name:
                out.append((lk.a, lk.cost, lk.delay))
        return out

    def find_link(self, a: str, b: str) -> Link | None:
        for lk in self.links:
            if {lk.a, lk.b} == {a, b}:
                return lk
        return None

    def node_areas(self, name: str) -> set[str]:
        """节点通过 up 链路实际可达的区域集合（用于识别 ABR）。"""
        areas = {self.nodes[name].area}
        for nb, _, _ in self.adjacency(name):
            areas.add(self.nodes[nb].area)
        return areas

    def is_abr(self, name: str) -> bool:
        return self.nodes[name].abr or len(self.node_areas(name)) > 1

    def prefixes_of(self, node: str) -> tuple[Prefix, ...]:
        return tuple(ap.prefix for ap in self.attached
                     if ap.node == node and not ap.withdrawn)

    def mark_withdrawn(self, node: str, pfx: Prefix) -> None:
        for ap in self.attached:
            if ap.node == node and ap.prefix == pfx:
                ap.withdrawn = True
                return
        raise KeyError(f"{node} 未附着 {pfx}")
