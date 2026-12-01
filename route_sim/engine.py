"""离散事件引擎：虚拟时钟、链路时延泛洪、故障检测、定时器、FIB 快照。"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, replace
from typing import Callable, Optional

from .lsp import LSP
from .router import Policy, Router
from .topology import Topology


@dataclass
class FibSnapshot:
    t: float
    node: str
    fib: dict  # Prefix -> (next_hop, distance, stale, via_lfa, aggregate) 的快照


class Engine:
    def __init__(self, topo: Topology, policy: Policy,
                 strict_replay: bool = True, detect_delay: float = 3.0):
        self.topo = topo
        self.policy = policy
        self.detect_delay = detect_delay
        self.routers: dict[str, Router] = {}
        for name in topo.nodes:
            self.routers[name] = Router(name, self, policy, strict_replay)
        self._queue: list = []
        self._seq = 0
        self.now = 0.0
        self._timers: dict[int, bool] = {}
        self.snapshots: list[FibSnapshot] = []
        self.event_log: list[tuple[float, str, str]] = []
        self.dead_nodes: set[str] = set()
        # 拓扑状态时间线，供 ground truth 还原任意历史时刻：
        # (时刻, 链路键, up)；节点失效/恢复；前缀撤销时刻
        self.link_timeline: list[tuple[float, frozenset, bool]] = []
        self.node_timeline: list[tuple[float, str, bool]] = []
        self.withdraw_times: dict[tuple[str, str], float] = {}
        # LSDB 序号时间线：(时刻, 节点, {origin: seq})，供重放污染离线审计
        self.lsdb_seq_log: list[tuple[float, str, dict]] = []

    # ---------- 时间与事件 ----------
    def schedule(self, delay: float, fn: Callable, *args) -> int:
        self._seq += 1
        tid = self._seq
        self._timers[tid] = True
        heapq.heappush(self._queue, (self.now + delay, tid, fn, args))
        return tid

    def cancel(self, tid: Optional[int]):
        if tid is not None:
            self._timers.pop(tid, None)

    def log(self, kind: str, detail: str):
        self.event_log.append((self.now, kind, detail))

    def run_until(self, end: float):
        while self._queue and self.now <= end:
            t, tid, fn, args = heapq.heappop(self._queue)
            if not self._timers.get(tid):
                continue  # 已取消的定时器
            if t > end:
                heapq.heappush(self._queue, (t, tid, fn, args))
                break
            self.now = t
            self._timers.pop(tid, None)
            fn(*args)
            # 每个事件处理完后记录一次全网 FIB 快照，供离线收敛分析，
            # 时间戳精确到事件执行时刻（不受探针周期粒度限制）
            self.note_fib_change(self.now)
            self._log_lsdb_seqs(self.now)
        self.now = max(self.now, end)

    def _log_lsdb_seqs(self, t: float):
        for name, r in self.routers.items():
            self.lsdb_seq_log.append(
                (t, name, {o: l.seq for o, l in r.lsdb.lsps.items()}))

    # ---------- 网络 ----------
    def flood(self, src: str, lsp: LSP,
              except_neighbor: Optional[str] = None,
              is_replay: bool = False):
        for nb, _, delay in self.topo.adjacency(src):
            if nb == except_neighbor or nb in self.dead_nodes:
                continue
            # 携带发送方做水平分割；replay 标记只在第一跳有效，
            # 后续网络传播回归普通 LSP（受实例去重约束，不引发风暴）
            self.schedule(delay, self._deliver, nb, lsp, src, is_replay)

    def _deliver(self, node: str, lsp: LSP, sender: Optional[str] = None,
                 is_replay: bool = False):
        if node in self.dead_nodes:
            return
        self.routers[node].receive_lsp(
            lsp, sender=sender, is_replay=is_replay)

    # ---------- 初始化 ----------
    def bootstrap(self):
        """建邻并让每个节点起源初始 LSP，随后等待全网收敛。"""
        for name, r in self.routers.items():
            for nb, cost, delay in self.topo.adjacency(name):
                r.local_links[nb] = (cost, delay)
            r.local_prefixes = list(self.topo.prefixes_of(name))
        for r in self.routers.values():
            r.originate()
        self.run_until(self.now + 200)

    # ---------- 故障与恢复 ----------
    def link_down(self, a: str, b: str):
        lk = self.topo.find_link(a, b)
        assert lk is not None and lk.up
        lk.up = False
        self.link_timeline.append((self.now, frozenset((a, b)), False))
        self.log("link_down", f"{a}<->{b}")
        if a not in self.dead_nodes:
            self.schedule(self.detect_delay, self.routers[a].neighbor_down, b)
        if b not in self.dead_nodes:
            self.schedule(self.detect_delay, self.routers[b].neighbor_down, a)

    def link_up(self, a: str, b: str):
        lk = self.topo.find_link(a, b)
        assert lk is not None and not lk.up
        lk.up = True
        self.link_timeline.append((self.now, frozenset((a, b)), True))
        self.log("link_up", f"{a}<->{b}")
        if a not in self.dead_nodes and b not in self.dead_nodes:
            self.schedule(self.detect_delay,
                          self.routers[a].neighbor_up, b, lk.cost, lk.delay)
            self.schedule(self.detect_delay,
                          self.routers[b].neighbor_up, a, lk.cost, lk.delay)

    def node_fail(self, name: str):
        self.dead_nodes.add(name)
        self.node_timeline.append((self.now, name, False))
        self.log("node_fail", name)
        for lk in self.topo.links:
            other = None
            if lk.a == name and lk.up:
                other = lk.b
            elif lk.b == name and lk.up:
                other = lk.a
            if other:
                lk.up = False
                self.link_timeline.append(
                    (self.now, frozenset((lk.a, lk.b)), False))
                if other not in self.dead_nodes:
                    self.schedule(
                        self.detect_delay,
                        self.routers[other].neighbor_down, name)

    def node_recover(self, name: str, replay: list[LSP] | None = None,
                     reoriginate_delay: float = 1.0):
        """节点重连：重建本地视图，可选重放旧全量表。

        reoriginate_delay: 重连后重新起源当前 LSP 的延迟。真实设备重启后
        需要重新发现邻接、重建 LSDB 才能发出新序号 LSP，在此窗口内它可能
        先把本地缓存的旧全量表泛洪给邻居（重放危害的来源）。
        """
        r = self.routers[name]
        self.dead_nodes.discard(name)
        self.node_timeline.append((self.now, name, True))
        self.log("node_recover", name)
        # 重连节点先按物理链路重建本地视图（adjacency 只返回 up 链路，
        # 此处必须遍历全部链路，否则失效期间被置 down 的链路永远不会恢复）
        r.local_links = {}
        for lk in self.topo.links:
            if lk.a == name:
                nb = lk.b
            elif lk.b == name:
                nb = lk.a
            else:
                continue
            if nb in self.dead_nodes:
                continue  # 对端仍失效，链路保持 down
            lk.up = True
            self.link_timeline.append(
                (self.now, frozenset((lk.a, lk.b)), True))
            r.local_links[nb] = (lk.cost, lk.delay)
            self.schedule(self.detect_delay,
                          self.routers[nb].neighbor_up, name,
                          lk.cost, lk.delay)
        r.local_prefixes = list(self.topo.prefixes_of(name))
        # 重放旧全量表（旧序列号）：strict 节点应全部拒绝；
        # 朴素节点会接受并继续泛洪，造成污染窗口
        if replay:
            self.log("replay", f"{name} replays {len(replay)} stale LSPs")
            self.schedule(0.5, r.replay_full_table, replay)
        # 邻接重建完成后才起源当前 LSP（新序列号）
        self.schedule(reoriginate_delay, r.originate)

    def capture_lsdb_snapshot(self, node: str,
                              rollback_seq: int | None = None) -> list[LSP]:
        """抓取某节点当前 LSDB 全量副本（供日后重放）。

        rollback_seq 给定时，把该节点自身起源的 LSP 序号替换为更小值，
        模拟设备重启/序号回绕后缓存的“旧全量表”。
        """
        out = []
        for lsp in self.routers[node].lsdb.lsps.values():
            if rollback_seq is not None and lsp.origin == node:
                # 独立副本，避免污染 LSDB 中正在使用的对象
                lsp = replace(lsp, seq=rollback_seq)
            out.append(lsp)
        return out

    # ---------- FIB 变更追踪 ----------
    def note_fib_change(self, t: float):
        # 注意：该方法在事件回调中被调用，t 即事件执行时刻 self.now
        for name, r in self.routers.items():
            snap = {
                pfx: (e.next_hop, e.distance, e.stale, e.via_lfa, e.aggregate)
                for pfx, e in r.fib.items()
            }
            self.snapshots.append(FibSnapshot(t, name, snap))
