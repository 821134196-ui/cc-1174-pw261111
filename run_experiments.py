"""实验运行器：策略矩阵对比、收敛时延、逐跳报文审计、CSV/文本报告。

用法：
    python3 run_experiments.py                # 全量实验，输出到 results/
    python3 run_experiments.py --quick        # 减少重复，快速冒烟
"""
from __future__ import annotations

import argparse
import csv
import os

from route_sim import metrics
from route_sim.scenarios import run_scenario
from route_sim.forwarding import Trace

SCENARIOS = [
    ("S1_withdraw", "前缀撤销：更具体 /24 撤销，汇总 /16 接管判定"),
    ("S2_nexthop_fail", "下一跳失效：LFA 立即接管 vs 等待 SPF"),
    ("S3_interleave", "交错事件：撤销与下一跳失效先后发生"),
    ("S4_replay", "重连重放：节点失效后重放旧全量表"),
]
POLICIES = ["eager", "graceful"]


def anomaly_window(traces: list[Trace], flow_id: str):
    """返回该流的 (首个异常时刻, 末个异常时刻, 异常报文数)。"""
    ts = [tr.t for tr in traces
          if tr.flow_id == flow_id and tr.anomaly]
    if not ts:
        return None, None, 0
    return min(ts), max(ts), len(ts)


def peak_control_plane_disruption(engine, checkpoints):
    """整个实验过程中，全网 FIB 与同时刻 ground truth 的最大不符数。

    独立于数据面探针粒度：即使污染/收敛窗口短到没有探针落入，
    控制面的瞬时扰动也会被这个基于事件快照的指标捕获。
    只统计首个实验事件之后（排除 bootstrap 前空 FIB 的启动噪声）。
    """
    exp_events = [t for (t, k, _d) in engine.event_log
                  if k in ("link_down", "link_up", "node_fail",
                           "node_recover", "withdraw", "replay")]
    t0 = min(exp_events) if exp_events else 0.0
    peak = 0
    peak_t = None
    cps = sorted(set(checkpoints) | {snap.t for snap in engine.snapshots})
    for cp in cps:
        if cp < t0:
            continue
        n = len(metrics.fib_mismatches_at(engine, cp))
        if n > peak:
            peak, peak_t = n, cp
    return peak, peak_t


def run_matrix(quick: bool = False):
    # (场景, 策略, 额外标签, 额外参数)
    matrix = []
    for kind, _ in SCENARIOS:
        for pol in POLICIES:
            matrix.append((kind, pol, pol, {}))
    # S2 增加 LFA 全关闭对照（两种策略各一次）
    for pol in POLICIES:
        matrix.append(("S2_nexthop_fail", pol, f"{pol}+LFA-off",
                       {"lfa_disabled": True}))
    # S4 增加朴素重放（strict=False）对照
    matrix.append(("S4_replay", "eager", "eager+naive-replay",
                   {"strict_replay": False}))
    if quick:
        matrix = matrix[:4]

    results = []
    for kind, pol, label, extra in matrix:
        res = run_scenario(kind, policy_name=pol, **extra)
        results.append((label, res))
    return results


def write_reports(results, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    conv_rows = []
    flow_rows = []
    replay_rows = []
    peak_rows = []
    replay_pollution_rows = []
    text = []

    for label, res in results:
        eng, fp = res.engine, res.fp
        text.append("=" * 78)
        text.append(f"场景 {res.name} | 策略 {label}")
        text.append("=" * 78)

        # ---- 收敛时延（逐事件） ----
        recs = metrics.convergence_records(eng, res.checkpoints)
        text.append("\n[控制面/转发面收敛] 按事件：")
        for rc in recs:
            lat = "未在窗口内收敛" if rc.latency is None else f"{rc.latency:.1f}"
            text.append(f"  t={rc.event_t:7.1f} {rc.kind:13s} {rc.detail[:34]:34s}"
                        f" 收敛耗时={lat:>10s} 残留不符={rc.remaining_mismatches}")
            conv_rows.append([res.name, label, rc.event_t, rc.kind,
                              rc.detail, rc.converged_t, rc.latency,
                              rc.remaining_mismatches])

        # ---- 控制面最大瞬时扰动（不依赖探针粒度） ----
        peak, peak_t = peak_control_plane_disruption(eng, res.checkpoints)
        text.append(
            f"\n[控制面扰动] 全网 FIB 与同时刻 ground truth 最大不符数="
            f"{peak}（出现于 t={peak_t}）")
        peak_rows.append([res.name, label, peak, peak_t])

        # ---- 逐流报文统计 ----
        summary = metrics.summarize_traces(fp.traces)
        text.append("\n[数据面逐跳审计] 按流：")
        for fid, s in summary.items():
            first, last, n_anom = anomaly_window(fp.traces, fid)
            win = ("-" if first is None else
                   f"{first:.1f}~{last:.1f} (宽 {last - first:.1f})")
            text.append(
                f"  {fid:16s} 报文={s['total']:3d} 送达={s['delivered']:3d} "
                f"黑洞={s['blackhole']:3d} 环路={s['loop']:2d} "
                f"失效节点={s['dead']:2d} 异常窗口 t={win}")
            text.append(
                f"      LFA 跳数={s['lfa_hops']:3d}  stale 跳数={s['stale_hops']:3d}"
                f"  聚合命中跳数={s['agg_hops']:3d}")
            if s["reasons"]:
                for rsn in s["reasons"]:
                    text.append(f"      异常原因: {rsn}")
            flow_rows.append([
                res.name, label, fid, s["total"], s["delivered"],
                s["blackhole"], s["loop"], s["dead"], s["ttl_exceeded"],
                first, last, n_anom, s["lfa_hops"], s["stale_hops"],
                s["agg_hops"], " | ".join(s["reasons"]),
            ])

        # ---- 重放污染审计（仅重放场景；基于 LSDB 序号时间线） ----
        if res.name == "S4_replay":
            holder = res.replay_holder
            rec_t = next(t for (t, k, _d) in eng.event_log
                         if k == "node_recover")
            # 合法基准 = 重连前全网最后持有的该节点序号（而非仿真结束值）
            pre = [seqs[holder] for (t, n, seqs) in eng.lsdb_seq_log
                   if t <= rec_t and n != holder and holder in seqs]
            valid_seq = max(pre) if pre else 0
            peak_n, peak_t2, view = metrics.replay_pollution(
                eng, holder, valid_seq, after=rec_t)
            mode = "朴素接受" if "naive" in label else "严格拒绝"
            text.append(
                f"\n[重放污染|{mode}] 窗口内持有陈旧序号的节点峰值="
                f"{peak_n}（t={peak_t2}，合法序号应>={valid_seq}）")
            text.append(f"      峰值时各节点持有 {res.replay_holder} 序号: "
                        + ", ".join(f"{n}={s}" for n, s in
                                    sorted(view.items())))
            replay_pollution_rows.append(
                [res.name, label, mode, peak_n, peak_t2, valid_seq,
                 ";".join(f"{n}:{s}" for n, s in sorted(view.items()))])

        # ---- 重放/SPF/FRR 统计 ----
        rs = metrics.replay_stats(eng)
        text.append("\n[节点行为] 拒绝旧LSP / 重复 / SPF次数 / FRR切换：")
        for n, st in rs.items():
            if (st["rejected_stale"] or st["duplicates"]
                    or st["frr_switches"] or st["spf_runs"]):
                text.append(
                    f"  {n:3s} 拒绝旧表={st['rejected_stale']:3d}"
                    f" 重复={st['duplicates']:3d} SPF={st['spf_runs']:3d}"
                    f" FRR={st['frr_switches']:3d}")
                replay_rows.append([res.name, label, n,
                                    st["rejected_stale"], st["duplicates"],
                                    st["spf_runs"], st["frr_switches"]])
        text.append("")

    # 逐跳异常报文样例（每个场景取前若干条，展示完整路径）
    text.append("=" * 78)
    text.append("异常报文逐跳路径样例（每个场景/流最多 2 条）")
    text.append("=" * 78)
    seen: dict[tuple, int] = {}
    for label, res in results:
        for tr in res.fp.traces:
            if not tr.anomaly:
                continue
            key = (res.name, tr.flow_id, tr.outcome)
            if seen.get(key, 0) >= 2:
                continue
            seen[key] = seen.get(key, 0) + 1
            path = " -> ".join(
                f"{h.node}[{h.matched}{'/LFA' if h.via_lfa else ''}"
                f"{'/stale' if h.stale else ''}{'/AGG' if h.aggregate else ''}]"
                for h in tr.hops) or "(无跳)"
            text.append(f"{res.name}|{label} t={tr.t:6.1f} {tr.flow_id} "
                        f"=> {tr.outcome}: {path}")
            text.append(f"    原因: {tr.reason}")

    with open(os.path.join(outdir, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(text))

    def dump(name, header, rows):
        with open(os.path.join(outdir, name), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    dump("convergence.csv",
         ["scenario", "policy", "event_t", "event_kind", "detail",
          "converged_t", "latency", "remaining_mismatches"], conv_rows)
    dump("flows.csv",
         ["scenario", "policy", "flow", "total", "delivered", "blackhole",
          "loop", "dead", "ttl_exceeded", "first_anomaly", "last_anomaly",
          "anomaly_count", "lfa_hops", "stale_hops", "agg_hops", "reasons"],
         flow_rows)
    dump("node_behavior.csv",
         ["scenario", "policy", "node", "rejected_stale", "duplicates",
          "spf_runs", "frr_switches"], replay_rows)
    dump("control_plane_peak.csv",
         ["scenario", "policy", "peak_mismatches", "peak_time"], peak_rows)
    dump("replay_pollution.csv",
         ["scenario", "policy", "mode", "polluted_node_peak", "peak_time",
          "valid_seq", "held_sequences"], replay_pollution_rows)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    results = run_matrix(quick=args.quick)
    text = write_reports(results, args.out)
    print("\n".join(text))
    print(f"\n报告已写入 {args.out}/ (report.txt, convergence.csv, "
          f"flows.csv, node_behavior.csv, control_plane_peak.csv)")


if __name__ == "__main__":
    main()
