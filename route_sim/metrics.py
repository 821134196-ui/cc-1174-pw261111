"""度量：独立 ground truth、收敛判定、异常统计与报告。"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

from .engine import Engine
from .prefix import Prefix
from .router import DISCARD


# ---------- 独立 ground truth：直接基于物理拓扑重算 ----------
def _historical_view(engine: Engine, t: float | None):
    """按时间线还原 t 时刻的链路 up/down 集合、失效节点集合、已撤销前缀。

    t=None 时使用当前实时状态（单元测试用）。
    """
    topo = engine.topo
    if t is None:
        down_links = {frozenset((lk.a, lk.b))
                      for lk in topo.links if not lk.up}
        dead = set(engine.dead_nodes)
        withdrawn = {ap.prefix for ap in topo.attached if ap.withdrawn}
        return down_links, dead, withdrawn

    down_links: set[frozenset] = set()
    for ts, key, up in engine.link_timeline:
        if ts > t:
            break
        if up:
            down_links.discard(key)
        else:
            down_links.add(key)
    dead: set[str] = set()
    for ts, node, alive in engine.node_timeline:
        if ts > t:
            break
        if alive:
            dead.discard(node)
        else:
            dead.add(node)
    withdrawn = {
        ap.prefix for ap in topo.attached
        if ap.withdrawn and engine.withdraw_times.get(
            (ap.node, str(ap.prefix)), 1 << 30) <= t
    }
    return down_links, dead, withdrawn


def _physical_graph(topo, down_links=None, dead=None):
    g: dict[str, list[tuple[str, int]]] = {n: [] for n in topo.nodes}
    down_links = down_links or set()
    dead = dead or set()
    for lk in topo.links:
        key = frozenset((lk.a, lk.b))
        if key in down_links or lk.a in dead or lk.b in dead:
            continue
        g[lk.a].append((lk.b, lk.cost))
        g[lk.b].append((lk.a, lk.cost))
    return g


def _dijkstra(g, src):
    dist = {src: 0}
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1 << 30):
            continue
        for v, c in g.get(u, ()):
            nd = d + c
            if nd < dist.get(v, 1 << 30):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def ground_truth_fib(topo, engine: Engine | None = None,
                     t: float | None = None):
    """返回每个节点应有的 FIB：prefix -> 下一跳（None=本地, DISCARD=空接口）。

    提供 engine 与 t 时，按历史时间线还原当时的物理拓扑，保证离线
    收敛分析对照的是“该时刻真实可达性”，而非仿真结束时的最终拓扑。
    """
    if engine is not None:
        down_links, dead, withdrawn_set = _historical_view(engine, t)
    else:
        down_links = {frozenset((lk.a, lk.b))
                      for lk in topo.links if not lk.up}
        dead, withdrawn_set = set(), {
            ap.prefix for ap in topo.attached if ap.withdrawn}
    g = _physical_graph(topo, down_links, dead)
    dist = {n: _dijkstra(g, n) for n in topo.nodes}

    def first_hop(node, target):
        if target == node:
            return None
        d = dist[node].get(target)
        if d is None:
            return "__unreachable__"
        # 与路由器一致：等价路径按节点名字典序打破平局
        candidates = [
            nb for nb, _c in g[node]
            if dist[node][nb] + dist[nb].get(target, 1 << 30) == d
        ]
        return min(candidates) if candidates else "__unreachable__"

    live_nodes = [n for n in topo.nodes if n not in dead]
    gt: dict[str, dict[Prefix, str | None]] = {n: {} for n in live_nodes}
    # 具体前缀（历史时刻已撤销的不计入 ground truth）
    origin_of: dict[Prefix, str] = {}
    for ap in topo.attached:
        if ap.prefix not in withdrawn_set and ap.node not in dead:
            origin_of[ap.prefix] = ap.node
    for pfx, origin in origin_of.items():
        for n in live_nodes:
            if origin == n:
                gt[n][pfx] = None
            else:
                hop = first_hop(n, origin)
                if hop != "__unreachable__":
                    gt[n][pfx] = hop
    # 聚合前缀：ABR 资格按历史链路状态判断
    for area, agg in topo.aggregates.items():
        eligible_abr = []
        for a in live_nodes:
            if not topo.is_abr(a):
                continue
            has_area_link = any(
                frozenset((lk.a, lk.b)) not in down_links
                and lk.a not in dead and lk.b not in dead
                and topo.nodes[lk.b if lk.a == a else lk.a].area == area
                for lk in topo.links if lk.a == a or lk.b == a)
            if has_area_link:
                eligible_abr.append(a)
        for n in live_nodes:
            if topo.is_abr(n) and n in eligible_abr:
                # ABR 的汇总底座恒为 Null0：存活成员由更具体前缀迭代
                gt[n][agg] = DISCARD
            else:
                reachable = [a for a in eligible_abr if a in dist[n]]
                if reachable:
                    abr = min(reachable, key=lambda a: dist[n][a])
                    gt[n][agg] = first_hop(n, abr)
    return gt


def fib_mismatches_at(engine: Engine, t: float):
    """基于 FIB 快照离线重建 t 时刻的全网 FIB，再与该时刻 ground truth 对照。

    不回拨 engine.now、不触碰事件队列——纯函数式离线分析。
    每个节点取时间 <= t 的最后一次快照；历史时刻失效的节点不参与对照。
    """
    _down, dead, _wd = _historical_view(engine, t)
    gt = ground_truth_fib(engine.topo, engine, t)
    latest: dict[str, dict] = {}
    for snap in engine.snapshots:
        if snap.t <= t:
            latest[snap.node] = snap.fib
    problems = []
    for n in engine.routers:
        if n in dead:
            continue  # 失效节点在该时刻不承担转发，不纳入收敛对照
        want = gt[n]
        have_snap = latest.get(n, {})
        have = {p: row[0] for p, row in have_snap.items() if not row[2]}
        for p, nh in want.items():
            if p not in have:
                problems.append((n, str(p), "缺失路由", nh))
            elif have[p] != nh:
                problems.append((n, str(p),
                                 f"下一跳错误 {have[p]}!={nh}", nh))
        for p, row in have_snap.items():
            nh, _dist, stale, _lfa, _agg = row
            if stale:
                problems.append((n, str(p), "stale 临时保留项未老化", nh))
            elif p not in want:
                problems.append((n, str(p), "多余路由", nh))
    return problems


def fib_mismatches(engine: Engine):
    """仿真结束时刻的实时对照（用于单元测试断言）。"""
    gt = ground_truth_fib(engine.topo, engine, None)
    problems = []
    for n, r in engine.routers.items():
        if n in engine.dead_nodes:
            continue
        want = gt[n]
        have = {p: e.next_hop for p, e in r.fib.items() if not e.stale}
        for p, nh in want.items():
            if p not in have:
                problems.append((n, str(p), "缺失路由", nh))
            elif have[p] != nh:
                problems.append((n, str(p),
                                 f"下一跳错误 {have[p]}!={nh}", nh))
        for p, e in r.fib.items():
            if e.stale:
                problems.append((n, str(p), "stale 临时保留项未老化",
                                 e.next_hop))
            elif p not in want:
                problems.append((n, str(p), "多余路由", e.next_hop))
    return problems


def all_converged(engine: Engine) -> bool:
    return not fib_mismatches(engine)


# ---------- 逐事件收敛时延 ----------
@dataclass
class ConvergenceRecord:
    event_t: float
    kind: str
    detail: str
    converged_t: float | None
    latency: float | None
    remaining_mismatches: int


def convergence_records(engine: Engine, checkpoints: list[float]):
    """在事件时间点之间，基于快照寻找全网 FIB 首次等于 GT 的时刻。

    同时刻发生的多个事件（如 node_recover 与其触发的 replay）合并为一个
    分析窗口，避免产生零宽度窗口导致的假“未收敛”。
    """
    records = []
    raw_events = [(t, k, d) for (t, k, d) in engine.event_log
                  if k in ("link_down", "link_up", "node_fail",
                           "node_recover", "withdraw", "replay")]
    # 合并同刻事件：保留首个事件的类型，detail 拼接
    events: list[tuple[float, str, str]] = []
    for t, k, d in raw_events:
        if events and events[-1][0] == t:
            pt, pk, pd = events[-1]
            events[-1] = (pt, pk, f"{pd} + {d}")
        else:
            events.append((t, k, d))
    boundaries = [t for t, _, _ in events] + [1 << 30]
    cps = sorted(set(checkpoints) | {t for t, _, _ in events})
    for i, (t, kind, detail) in enumerate(events):
        next_ev = boundaries[i + 1]
        found = None
        mm = 0          # 窗口内观测到的最大不符数（收敛过程的扰动规模）
        for cp in cps:
            # 严格晚于事件时刻：事件当刻的快照可能是变更前状态，
            # 不能据此判定“零耗时收敛”
            if cp <= t or cp >= next_ev:
                continue
            probs = fib_mismatches_at(engine, cp)
            mm = max(mm, len(probs))
            if not probs:
                found = cp
                break
        # 找到收敛点后，最终残留必为 0；未收敛则报告窗口内最大不符数
        final_mm = 0 if found is not None else mm
        records.append(ConvergenceRecord(
            event_t=t, kind=kind, detail=detail,
            converged_t=found,
            latency=(found - t) if found is not None else None,
            remaining_mismatches=final_mm))
    return records


# ---------- 报文统计 ----------
def summarize_traces(traces):
    flows: dict[str, dict] = {}
    for tr in traces:
        s = flows.setdefault(tr.flow_id, {
            "total": 0, "delivered": 0, "blackhole": 0, "loop": 0,
            "dead": 0, "ttl_exceeded": 0,
            "first_anomaly": None, "last_anomaly": None,
            "stale_hops": 0, "lfa_hops": 0, "agg_hops": 0,
            "matched_levels": set(), "reasons": [], "path_set": set(),
        })
        s["total"] += 1
        s[tr.outcome] = s.get(tr.outcome, 0) + 1
        for h in tr.hops:
            if h.stale:
                s["stale_hops"] += 1
            if h.via_lfa:
                s["lfa_hops"] += 1
            if h.aggregate:
                s["agg_hops"] += 1
            s["matched_levels"].add(h.matched)
            s["path_set"].add(h.node)
        if tr.anomaly:
            if s["first_anomaly"] is None:
                s["first_anomaly"] = tr.t
            s["last_anomaly"] = tr.t
            if tr.reason not in s["reasons"]:
                s["reasons"].append(tr.reason)
    return flows


def replay_stats(engine: Engine):
    out = {}
    for n, r in engine.routers.items():
        out[n] = {
            "rejected_stale": r.lsdb.rejected_stale,
            "duplicates": r.lsdb.duplicates,
            "spf_runs": r.spf_runs,
            "frr_switches": r.frr_switches,
        }
    return out


def replay_pollution(engine: Engine, target: str, valid_seq: int,
                     after: float | None = None):
    """重放污染审计（离线）：在 target 重连重放之后的窗口内，
    统计持有 target“陈旧序号” LSDB 条目的最大节点数。

    基于 LSDB 序列号而非 FIB——序号回绕污染可能尚未改变转发路径，
    但已经破坏控制面状态一致性，这是数据面指标看不到的危害。
    after: 只统计该时刻之后（重连时刻），排除失效前的历史旧序号。
    返回 (峰值污染节点数, 峰值时刻, 峰值时各节点持有的 target 序号)。
    """
    node_view: dict[tuple[float, str], int] = {}
    for t, node, seqs in engine.lsdb_seq_log:
        # 严格晚于重连时刻：重连当刻的快照是重放处理前的旧状态，
        # 纳入会把“尚未收到重放”误判为“被重放污染”
        if after is not None and t <= after:
            continue
        if target in seqs:
            node_view[(t, node)] = seqs[target]
    times = sorted({t for (t, _n) in node_view})
    peak_n, peak_t, peak_view = 0, None, {}
    for t in times:
        view = {n: s for (tt, n), s in node_view.items() if tt == t}
        polluted = [n for n, s in view.items()
                    if s is not None and s < valid_seq and n != target]
        if len(polluted) > peak_n:
            peak_n, peak_t, peak_view = len(polluted), t, view
    return peak_n, peak_t, peak_view
