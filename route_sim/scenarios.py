"""实验场景：前缀撤销、下一跳失效、事件交错、重连重放旧表。"""
from __future__ import annotations

from dataclasses import dataclass

from .engine import Engine
from .forwarding import ForwardingPlane, ProbeFlow, schedule_probes
from .lsp import LSP
from .router import Policy
from .topology import Topology

# 探针周期（仿真时间单位）
PROBE_INTERVAL = 8.0


def build_topology() -> Topology:
    """双区域拓扑：

    area1 环：C1-R1-C2-R2-C1（R1/R2 是区域内业务接入节点）
    ABR：C1、C2（同时接入 area0/area1）
    area0：C1-C3-C2 三角 + R3、R4 挂在 C3 两侧
    汇总：10.1.0.0/16 覆盖 area1，由 C1/C2 在仍有 area1 邻接时通告。
    """
    t = Topology()
    for name, area in (
        ("R1", "area1"), ("R2", "area1"),
        ("C1", "area0"), ("C2", "area0"),
        ("C3", "area0"), ("R3", "area0"), ("R4", "area0"),
    ):
        t.add_node(name, area)

    t.add_link("C1", "R1", cost=10, delay=1.0)
    t.add_link("C2", "R1", cost=10, delay=1.0)
    t.add_link("C2", "R2", cost=10, delay=1.0)
    t.add_link("R2", "C1", cost=50, delay=1.0)
    t.add_link("C1", "C3", cost=20, delay=2.0)
    t.add_link("C3", "C2", cost=20, delay=2.0)
    t.add_link("C1", "C2", cost=80, delay=2.0)
    t.add_link("R3", "C3", cost=5, delay=1.0)
    t.add_link("R4", "C3", cost=5, delay=1.0)

    t.attach_prefix("R1", "10.1.1.0/24")   # P1
    t.attach_prefix("R2", "10.1.2.0/24")   # P2
    t.attach_prefix("R2", "10.1.3.0/24")   # P3（同区域内第二个成员）
    t.add_aggregate("area1", "10.1.0.0/16")  # AGG
    return t


def make_probes() -> list[ProbeFlow]:
    # 探针源选 C3：它有两个等价邻居方向(C1/C2)，是 LFA 可观测点；
    # R3/R4 为单邻接叶子，物理上不存在 LFA 候选（覆盖率报告中可见）。
    return [
        ProbeFlow("F_P1[10.1.1.1]", "C3", 0x0A010101, "10.1.1.1",
                  PROBE_INTERVAL, 80, 1000),
        ProbeFlow("F_P2[10.1.2.2]", "C3", 0x0A010202, "10.1.2.2",
                  PROBE_INTERVAL, 80, 1000),
        ProbeFlow("F_P3[10.1.3.3]", "C3", 0x0A010303, "10.1.3.3",
                  PROBE_INTERVAL, 80, 1000),
    ]


@dataclass
class ScenarioResult:
    name: str
    policy: str
    engine: Engine
    fp: ForwardingPlane
    checkpoints: list[float]
    replay_holder: str = ""


def _new_engine(topo: Topology, policy_name: str, strict: bool,
                holddown: float) -> Engine:
    pol = Policy(name=policy_name, holddown=holddown)
    return Engine(topo, pol, strict_replay=strict)


def run_scenario(kind: str, policy_name: str = "eager",
                 strict_replay: bool = True, lfa_disabled: bool = False,
                 holddown: float = 120.0, seed: int = 0) -> ScenarioResult:
    topo = build_topology()
    if lfa_disabled:
        for n in topo.nodes.values():
            n.lfa_enabled = False

    eng = _new_engine(topo, policy_name, strict_replay, holddown)
    fp = ForwardingPlane(eng)
    eng.bootstrap()

    flows = make_probes()
    schedule_probes(eng, fp, flows)
    checkpoints = sorted({f.start + i * f.interval
                          for f in flows
                          for i in range(int((f.end - f.start) / f.interval) + 1)})

    if kind == "S1_withdraw":
        # 控制面撤销更具体前缀：汇总在邻区有替代成员时接管
        def do_withdraw():
            eng.log("withdraw", "R1 撤销 10.1.1.0/24")
            eng.routers["R1"].withdraw_prefix(
                next(p for p in eng.routers["R1"].local_prefixes
                     if str(p) == "10.1.1.0/24"))
        eng.schedule(300 - eng.now, do_withdraw)
        eng.run_until(1050)

    elif kind == "S2_nexthop_fail":
        # 下一跳直断：LFA 立即接管 vs 无 LFA 等待 SPF
        eng.schedule(300 - eng.now, lambda: (
            eng.link_down("C1", "R1"),
            eng.log("nexthop_fail", "C1-R1 链路中断")))
        eng.schedule(650 - eng.now, lambda: eng.link_up("C1", "R1"))
        eng.run_until(1050)

    elif kind == "S3_interleave":
        # 撤销与下一跳失效交错，graceful 临时保留路径接受检验
        def do_withdraw():
            eng.log("withdraw", "R1 撤销 10.1.1.0/24")
            eng.routers["R1"].withdraw_prefix(
                next(p for p in eng.routers["R1"].local_prefixes
                     if str(p) == "10.1.1.0/24"))
        eng.schedule(280 - eng.now, do_withdraw)
        eng.schedule(340 - eng.now, lambda: (
            eng.link_down("C1", "R1"),
            eng.log("nexthop_fail", "C1-R1 链路中断（撤销后 60 单位）")))
        eng.schedule(700 - eng.now, lambda: eng.link_up("C1", "R1"))
        eng.run_until(1050)

    elif kind == "S4_replay":
        # 节点失效 -> 重连时重放旧全量表（自身条目序号回绕，模拟重启陈旧缓存）
        eng.routers["C2"].originate()  # 先把当前序号推进，旧表才“更旧”
        eng.run_until(eng.now + 50)
        old_table = eng.capture_lsdb_snapshot("C2", rollback_seq=1)
        eng.schedule(300 - eng.now, lambda: (
            eng.node_fail("C2"),
            eng.log("nexthop_fail", "C2 节点失效")))
        eng.schedule(620 - eng.now,
                     lambda: eng.node_recover("C2", replay=old_table))
        eng.run_until(1050)
        return ScenarioResult(kind, policy_name, eng, fp, checkpoints, "C2")

    else:
        raise ValueError(kind)

    return ScenarioResult(kind, policy_name, eng, fp, checkpoints)
