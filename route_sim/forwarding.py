"""数据面：逐跳转发模拟与报文审计（不只看控制面表）。"""
from __future__ import annotations

from dataclasses import dataclass, field

from .engine import Engine
from .prefix import Prefix
from .router import DISCARD


@dataclass
class Hop:
    node: str
    next_hop: str | None
    matched: str | None       # 命中的前缀（字符串形式）
    via_lfa: bool
    stale: bool
    aggregate: bool


@dataclass
class Trace:
    flow_id: str
    src: str
    dest: int
    dest_text: str
    t: float
    outcome: str              # delivered / blackhole / loop / ttl_exceeded / dead
    hops: list[Hop] = field(default_factory=list)
    reason: str = ""

    @property
    def anomaly(self) -> bool:
        return self.outcome != "delivered"


class ForwardingPlane:
    """在给定虚拟时刻，按各节点当前 FIB 实际逐跳转发。"""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.traces: list[Trace] = []

    def send(self, flow_id: str, src: str, dest: int,
             dest_text: str = "", max_hops: int = 12) -> Trace:
        eng = self.engine
        tr = Trace(flow_id, src, dest, dest_text, eng.now, "dead")
        if src in eng.dead_nodes:
            tr.outcome = "dead"
            tr.reason = f"入口 {src} 已失效"
            self.traces.append(tr)
            return tr

        cur = src
        visited: dict[str, int] = {}
        for _ in range(max_hops):
            if cur in eng.dead_nodes:
                tr.outcome = "dead"
                tr.reason = f"路径经过失效节点 {cur}"
                self.traces.append(tr)
                return tr
            entry = eng.routers[cur].fib_lookup(dest)
            if entry is None:
                tr.outcome = "blackhole"
                tr.reason = f"{cur} 无匹配路由（LPM 未命中）"
                self.traces.append(tr)
                return tr
            tr.hops.append(Hop(
                node=cur,
                next_hop=entry.next_hop,
                matched=str(entry.prefix),
                via_lfa=entry.via_lfa,
                stale=entry.stale,
                aggregate=entry.aggregate,
            ))
            if entry.next_hop == DISCARD:
                tr.outcome = "blackhole"
                tr.reason = f"{cur} 聚合 Null0（汇总区内无存活成员）"
                self.traces.append(tr)
                return tr
            if entry.next_hop is None:
                # 本地直连：该节点即目的附着点
                tr.outcome = "delivered"
                self.traces.append(tr)
                return tr
            # 校验下一跳是否真的是当前 up 的物理邻接
            if entry.next_hop not in eng.routers[cur].local_links:
                tr.outcome = "blackhole"
                tr.reason = (f"{cur} 的下一跳 {entry.next_hop} "
                             f"不是有效邻接（转发表与拓扑不一致）")
                self.traces.append(tr)
                return tr
            if entry.next_hop in visited:
                tr.outcome = "loop"
                tr.reason = (f"下一跳 {entry.next_hop} 重复，"
                             f"转发环路：{' -> '.join(visited)} -> {cur}")
                self.traces.append(tr)
                return tr
            visited[cur] = len(tr.hops) - 1
            cur = entry.next_hop

        tr.outcome = "ttl_exceeded"
        tr.reason = f"超过 {max_hops} 跳仍未到达"
        self.traces.append(tr)
        return tr


@dataclass
class ProbeFlow:
    flow_id: str
    src: str
    dest: int
    dest_text: str
    interval: float
    start: float
    end: float


def schedule_probes(engine: Engine, fp: ForwardingPlane,
                    flows: list[ProbeFlow]):
    """把周期性探针注册到事件引擎：每个 tick 真实逐跳转发一次。"""
    for flow in flows:
        t = flow.start
        while t <= flow.end + 1e-9:
            engine.schedule(
                t - engine.now,
                lambda fid, s, d, tx: fp.send(fid, s, d, tx),
                flow.flow_id, flow.src, flow.dest, flow.dest_text)
            t += flow.interval
