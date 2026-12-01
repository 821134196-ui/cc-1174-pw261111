"""路由器：本地 SPF 计算、LFA 无环替代、RIB/FIB 与两种收敛策略。"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Optional

from .lsp import LSP, LSDB
from .prefix import Prefix, lpm

DISCARD = "__discard__"  # 聚合在 ABR 上的 Null0 语义：无存活成员时丢弃


@dataclass
class FibEntry:
    prefix: Prefix
    next_hop: Optional[str]       # None=本地直连; DISCARD=聚合空接口
    distance: int
    via_lfa: bool = False         # 当前下一跳是 LFA 备份
    lfa_backup: Optional[str] = None
    stale: bool = False           # 临时保留的旧路径（graceful 策略）
    aggregate: bool = False       # 是否为聚合（汇总）路由
    installed_at: float = 0.0
    last_updated: float = 0.0


@dataclass
class Policy:
    """收敛策略。

    eager:    事件后立即按新 SPF 结果重建 FIB，失效/撤销路由立刻清除。
    graceful: 对下一跳仍可达的丢失路由临时保留（stale + hold-down 定时器），
              到期仍未重新学到才删除；链路直断且无 LFA 时仍立即失效。
    """

    name: str = "eager"
    spf_delay: float = 5.0          # 控制面处理/SPF 调度延迟
    holddown: float = 40.0          # graceful 旧路径保留时长

    @property
    def graceful(self) -> bool:
        return self.name == "graceful"


@dataclass
class _Route:
    """SPF 产出的 RIB 候选路由。"""

    prefix: Prefix
    next_hop: Optional[str]
    distance: int
    lfa_backup: Optional[str]
    aggregate: bool


class Router:
    def __init__(self, name: str, engine, policy: Policy,
                 strict_replay: bool = True):
        self.name = name
        self.engine = engine
        self.policy = policy
        self.strict_replay = strict_replay
        self.lsdb = LSDB()
        # 已泛洪过的 LSP 实例键 (origin, seq)：水平分割之外的第二道抑制，
        # 防止带环拓扑中同一实例经替代路径绕回后被重复泛洪/重复触发 SPF
        self._flooded: set[tuple[str, int]] = set()
        self.seq = 0
        # 本地链路视图：邻居 -> (代价, 时延)；down 的邻居被删除
        self.local_links: dict[str, tuple[int, float]] = {}
        # 本地直连前缀（撤销即从中删除）
        self.local_prefixes: list[Prefix] = []
        self.fib: dict[Prefix, FibEntry] = {}
        self._spf_scheduled = False
        self._holddowns: dict[Prefix, object] = {}  # pfx -> 定时器句柄
        self.spf_runs = 0
        self.frr_switches = 0

    # ---------- 引擎回调接口（由 engine 注入实现） ----------
    def _flood(self, lsp: LSP, except_neighbor: Optional[str] = None,
               is_replay: bool = False):
        self.engine.flood(self.name, lsp, except_neighbor, is_replay)

    def _schedule_spf(self):
        if self._spf_scheduled:
            return
        self._spf_scheduled = True
        self.engine.schedule(self.policy.spf_delay, self._spf_timer)

    def _spf_timer(self):
        self._spf_scheduled = False
        self.run_spf()

    # ---------- LSP 起源 ----------
    def _build_lsp(self) -> LSP:
        topo = self.engine.topo
        aggs: list[tuple[Prefix, str]] = []
        if topo.is_abr(self.name):
            for area, pfx in topo.aggregates.items():
                # 仅当本 ABR 在被覆盖区域仍有 up 邻接时才通告汇总
                if any(topo.nodes[nb].area == area
                       for nb, _ in self.local_links.items()):
                    aggs.append((pfx, area))
        return LSP(
            origin=self.name,
            seq=self.seq,
            links=tuple(sorted((nb, c) for nb, (c, _)
                               in self.local_links.items())),
            prefixes=tuple(self.local_prefixes),
            aggregates=tuple(aggs),
        )

    def originate(self, bump: bool = True):
        if bump:
            self.seq += 1
        lsp = self._build_lsp()
        self.lsdb.receive(lsp, strict=True)  # 自己的新报文必然接受
        self._flood(lsp)
        self.engine.note_fib_change(self.engine.now)

    # ---------- 事件入口 ----------
    def receive_lsp(self, lsp: LSP, sender: Optional[str] = None,
                    is_replay: bool = False):
        verdict = self.lsdb.receive(lsp, strict=self.strict_replay)
        if verdict == "accepted":
            # 水平分割：不从接收该 LSP 的邻居回泛洪。
            # replay 标记到此为止：起源节点旁路一次实例去重，扩散进网络后
            # 下游一律按普通 LSP 处理（受去重约束，不会沿环反复触发 SPF）。
            self._flood(lsp, except_neighbor=sender, is_replay=False)
            key = lsp.key()
            # 同一 LSP 实例首次接受才触发 SPF；经替代路径绕回的相同实例
            # （LSDB 判为 duplicate）不再重算，避免泛洪风暴。
            # 序号回绕重放（is_replay）是独立事件：即使该 (origin,seq)
            # 历史上见过，重新接受仍须触发一次 SPF 才能体现污染危害。
            if is_replay or key not in self._flooded:
                self._flooded.add(key)
                self._schedule_spf()
        # stale / duplicate：不泛洪、不重算（重放防护生效点）

    def neighbor_down(self, nb: str):
        if nb not in self.local_links:
            return
        del self.local_links[nb]
        # 1) 数据面快速重路由（先于 SPF）：受影响 FIB 项切换 LFA
        for pfx, entry in list(self.fib.items()):
            if entry.next_hop != nb:
                continue
            if entry.lfa_backup and entry.lfa_backup in self.local_links:
                entry.next_hop = entry.lfa_backup
                entry.via_lfa = True
                entry.last_updated = self.engine.now
                self.frr_switches += 1
            else:
                # 无备份：graceful 也无法保留——下一跳本身已不可达
                self._remove_entry(pfx)
        # 2) 撤销旧 LSP 并调度 SPF
        self.originate()
        self._schedule_spf()

    def neighbor_up(self, nb: str, cost: int, delay: float):
        self.local_links[nb] = (cost, delay)
        self.originate()
        self._schedule_spf()

    def withdraw_prefix(self, pfx: Prefix):
        if pfx not in self.local_prefixes:
            return
        self.local_prefixes.remove(pfx)
        self.engine.topo.mark_withdrawn(self.name, pfx)
        self.engine.withdraw_times[(self.name, str(pfx))] = self.engine.now
        self.originate()
        self._schedule_spf()

    def replay_full_table(self, lsps: list[LSP]):
        """重连后重放一份旧全量表（携带旧序列号）。

        这些报文来自本节点本地缓存，没有外部来源邻居，因此会向所有
        当前邻接泛洪——这正是重放能够扩散到全网的原因。
        标记 is_replay：序号回绕是独立事件，须旁路首次实例去重。
        """
        for lsp in lsps:
            self.receive_lsp(lsp, sender=None, is_replay=True)

    # ---------- 本地 SPF 计算 ----------
    def _graph(self):
        """从 LSDB 构造有向图（含代价），只采用双方互认的链路。

        节点失效/旧表残留可能使 LSDB 中存在单向声明，未被对端确认的
        链路不能用于 SPF（否则会算出指向失效节点的假路径/环路）。
        """
        g: dict[str, list[tuple[str, int]]] = {n: [] for n in self.lsdb.lsps}
        for origin, lsp in self.lsdb.lsps.items():
            g.setdefault(origin, [])
            for nb, cost in lsp.links:
                peer = self.lsdb.lsps.get(nb)
                if peer is None:
                    continue
                if not any(x == origin for x, _ in peer.links):
                    continue  # 对端未回认：单向残留，剔除
                g[origin].append((nb, cost))
        return g

    @staticmethod
    def dijkstra(graph, src: str) -> dict[str, int]:
        dist = {src: 0}
        pq = [(0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1 << 30):
                continue
            for v, c in graph.get(u, ()):
                nd = d + c
                if nd < dist.get(v, 1 << 30):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    def run_spf(self):
        self.spf_runs += 1
        graph = self._graph()
        dist_self = self.dijkstra(graph, self.name)
        topo = self.engine.topo

        # 预计算每个邻居到各节点的距离（LFA 不等式需要）
        dist_from_nb: dict[str, dict[str, int]] = {}
        for nb in self.local_links:
            dist_from_nb[nb] = self.dijkstra(graph, nb)

        def lfa_for(target_node: str, primary_nh: str):
            """RFC5286 无环替代：dist(N, D) < dist(N, S) 且邻区已启用 LFA。"""
            if not topo.nodes[self.name].lfa_enabled:
                return None
            best = None
            for nb in self.local_links:
                if nb == primary_nh:
                    continue
                if not topo.nodes[nb].lfa_enabled:
                    continue  # 邻区未启用替代路径，不能作为备份
                d_nb_d = dist_from_nb[nb].get(target_node)
                d_nb_s = dist_from_nb[nb].get(self.name)
                if d_nb_d is None or d_nb_s is None:
                    continue
                if d_nb_d < d_nb_s:
                    metric = dist_self.get(nb, 1 << 30) + d_nb_d
                    if best is None or metric < best[0]:
                        best = (metric, nb)
            return best[1] if best else None

        def first_hop(target: str):
            """沿最短路径树取首跳：找满足 dist(S,N)+dist(N,D)==dist(S,D)
            的直连邻居 N。目标即本节点时返回 (None, 0)。
            等价路径按节点名字典序打破平局，保证与 ground truth 一致。"""
            if target == self.name:
                return None, 0
            best_d = dist_self.get(target)
            if best_d is None:
                return None, None
            candidates = [
                nb for nb in self.local_links
                if dist_self[nb]
                + dist_from_nb[nb].get(target, 1 << 30) == best_d
            ]
            nh = min(candidates) if candidates else None
            return nh, best_d

        routes: list[_Route] = []

        # 1) 本地直连前缀
        for pfx in self.local_prefixes:
            routes.append(_Route(pfx, None, 0, None, False))

        # 2) 远端具体前缀：路由到起源节点
        for origin, lsp in self.lsdb.lsps.items():
            if origin == self.name:
                continue
            nh, d = first_hop(origin)
            if d is None:
                continue
            for pfx in lsp.prefixes:
                backup = lfa_for(origin, nh)
                routes.append(_Route(pfx, nh, d, backup, False))

        # 3) 聚合前缀：路由到最近的合格 ABR；ABR 自身计算 Null0/区内成员
        for origin, lsp in self.lsdb.lsps.items():
            node = topo.nodes.get(origin)
            if node is None or not topo.is_abr(origin):
                continue
            for agg_pfx, area in lsp.aggregates:
                if origin == self.name:
                    # ABR 自身的汇总：Null0 为底座，防止在区内成员之间
                    # 与默认/汇总指向形成转发环路（真实 OSPF/IS-IS 语义）。
                    # 存活的成员前缀由更具体的 /24 表项负责迭代（LPM 优先）；
                    # 当所有更具体成员都撤销后，命中汇总的流量在此 Null0。
                    routes.append(_Route(agg_pfx, DISCARD, 0, None, True))
                else:
                    nh, d = first_hop(origin)
                    if d is None:
                        continue
                    routes.append(_Route(
                        agg_pfx, nh, d, lfa_for(origin, nh), True))

        self._install_routes(routes)

    # ---------- RIB -> FIB（策略差异集中在这里） ----------
    def _install_routes(self, routes: list[_Route]):
        now = self.engine.now
        new_map: dict[Prefix, _Route] = {}
        for r in routes:
            # 同前缀可能多来源：优先具体（非聚合），再比距离
            old = new_map.get(r.prefix)
            if old is None or (old.aggregate and not r.aggregate) or (
                old.aggregate == r.aggregate and r.distance < old.distance
            ):
                new_map[r.prefix] = r

        new_fib: dict[Prefix, FibEntry] = {}
        for pfx, r in new_map.items():
            if r.next_hop is not None and r.next_hop != DISCARD \
                    and r.next_hop not in self.local_links:
                continue  # 下一跳已不可达，不能安装
            prev = self.fib.get(pfx)
            new_fib[pfx] = FibEntry(
                prefix=pfx,
                next_hop=r.next_hop,
                distance=r.distance,
                via_lfa=False,
                lfa_backup=r.lfa_backup if r.lfa_backup in self.local_links
                else None,
                stale=False,
                aggregate=r.aggregate,
                installed_at=prev.installed_at if prev else now,
                last_updated=now,
            )

        if not self.policy.graceful:
            self.fib = new_fib
            self._holddowns.clear()
            self.engine.note_fib_change(now)
            return

        # graceful：保留下一跳仍可达、但新 RIB 中已消失的旧表项
        for pfx, old in self.fib.items():
            if pfx in new_fib:
                continue
            nh = old.next_hop
            if nh is not None and nh != DISCARD and nh not in self.local_links:
                continue  # 下一跳直断：无法保留，立即清除
            old.stale = True
            old.via_lfa = False
            old.last_updated = now
            new_fib[pfx] = old
            if pfx not in self._holddowns:
                self._holddowns[pfx] = self.engine.schedule(
                    self.policy.holddown,
                    lambda p=pfx: self._holddown_expire(p))
        # 重新学到的表项取消 hold-down
        for pfx in list(self._holddowns):
            if pfx in new_fib and not new_fib[pfx].stale:
                self.engine.cancel(self._holddowns.pop(pfx))
        self.fib = new_fib
        self.engine.note_fib_change(now)

    def _holddown_expire(self, pfx: Prefix):
        self._holddowns.pop(pfx, None)
        entry = self.fib.get(pfx)
        if entry and entry.stale:
            self._remove_entry(pfx)

    def _remove_entry(self, pfx: Prefix):
        if pfx in self.fib:
            del self.fib[pfx]
            self.engine.note_fib_change(self.engine.now)

    # ---------- 数据面查表 ----------
    def fib_lookup(self, addr: int) -> Optional[FibEntry]:
        pfx = lpm(self.fib.keys(), addr)
        return self.fib[pfx] if pfx else None
