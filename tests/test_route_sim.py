"""核心正确性单元测试：python -m pytest tests/ -v（标准库 unittest 也可）。"""
import unittest

from route_sim.prefix import Prefix, parse_prefix, lpm
from route_sim.topology import Topology
from route_sim.router import Policy, DISCARD
from route_sim.engine import Engine
from route_sim.forwarding import ForwardingPlane
from route_sim import metrics
from route_sim.scenarios import run_scenario


class TestPrefix(unittest.TestCase):
    def test_parse_and_contains(self):
        p = parse_prefix("10.1.0.0/16")
        self.assertEqual(str(p), "10.1.0.0/16")
        self.assertTrue(p.contains(0x0A010203))
        self.assertFalse(p.contains(0x0A020203))

    def test_lpm_prefers_specific(self):
        specific = parse_prefix("10.1.1.0/24")
        aggregate = parse_prefix("10.1.0.0/16")
        default = Prefix(0, 0)
        hit = lpm([aggregate, default, specific], 0x0A010105)
        self.assertIs(hit, specific)
        hit2 = lpm([aggregate, default], 0x0A01FE02)
        self.assertEqual(hit2, aggregate)
        hit3 = lpm([default], 0x08080808)
        self.assertIs(hit3, default)


class _Base(unittest.TestCase):
    def boot(self, policy="eager", strict=True, lfa_disabled=False):
        from route_sim.scenarios import build_topology
        topo = build_topology()
        if lfa_disabled:
            for n in topo.nodes.values():
                n.lfa_enabled = False
        eng = Engine(topo, Policy(name=policy, holddown=120),
                     strict_replay=strict)
        eng.bootstrap()
        return eng, ForwardingPlane(eng)


class TestSteadyState(_Base):
    def test_ground_truth_matches_fib(self):
        eng, _ = self.boot()
        self.assertEqual(metrics.fib_mismatches(eng), [])

    def test_routes_and_lpm(self):
        eng, fp = self.boot()
        c3 = eng.routers["C3"]
        # C3 -> 10.1.1.0/24 的首跳应是 C1（代价 20+15 < 20+15，按节点序取 C1）
        entry = c3.fib_lookup(0x0A010101)
        self.assertIsNotNone(entry)
        self.assertIn(entry.next_hop, ("C1", "C2"))
        self.assertFalse(entry.aggregate)
        # 聚合存在且下一跳为 C1 或 C2（最近 ABR）
        agg = [e for e in c3.fib.values() if e.aggregate]
        self.assertEqual(len(agg), 1)
        self.assertIn(agg[0].next_hop, ("C1", "C2"))

    def test_lfa_calculation(self):
        eng, _ = self.boot()
        c3 = eng.routers["C3"]
        entry = c3.fib_lookup(0x0A010101)
        # C3 主下一跳 C1（到 R1=35）；LFA 备份 C2 满足 45 < 70 的无环不等式
        self.assertEqual(entry.next_hop, "C1")
        self.assertEqual(entry.lfa_backup, "C2")

    def test_full_delivery_steady_state(self):
        eng, fp = self.boot()
        for fid, src, dst in (("a", "C3", 0x0A010101),
                              ("b", "C3", 0x0A010202),
                              ("c", "C3", 0x0A010303)):
            tr = fp.send(fid, src, dst)
            self.assertEqual(tr.outcome, "delivered", tr.reason)


class TestLFAInequality(unittest.TestCase):
    """手工验证 RFC5286 不等式 dist(N,D) < dist(N,S)。"""

    def test_c3_lfa_math(self):
        from route_sim.scenarios import build_topology
        topo = build_topology()
        eng = Engine(topo, Policy())
        eng.bootstrap()
        g = {n: [] for n in topo.nodes}
        for lk in topo.links:
            g[lk.a].append((lk.b, lk.cost))
            g[lk.b].append((lk.a, lk.cost))
        d_from_c2 = eng.routers["C3"].dijkstra(g, "C2")
        # N=C2 到目的 R1 的距离(45) < N 到源 C3 的距离(70)
        self.assertLess(d_from_c2["R1"], d_from_c2["C3"])


class TestWithdraw(_Base):
    def test_specific_withdraw_blackholes_after_convergence(self):
        eng, fp = self.boot()
        r1 = eng.routers["R1"]
        pfx = next(p for p in r1.local_prefixes
                   if str(p) == "10.1.1.0/24")
        r1.withdraw_prefix(pfx)
        eng.run_until(eng.now + 200)
        # 全网收敛后该目的不可达；在 ABR 处命中聚合 Null0
        tr = fp.send("x", "C3", 0x0A010101)
        self.assertEqual(tr.outcome, "blackhole")
        self.assertTrue(
            any(h.aggregate for h in tr.hops),
            "撤销后流量应沿汇总路由走到 ABR 再 Null0，逐跳证据："
            + str([(h.node, h.matched) for h in tr.hops]))
        self.assertEqual(metrics.fib_mismatches(eng), [])

    def test_aggregate_takes_over_for_surviving_member(self):
        # 同汇总区内仍有存活成员 -> 汇总必须可达而非 Null0
        eng, fp = self.boot()
        tr = fp.send("y", "C3", 0x0A010303)  # 10.1.3.3 由 R2 承载
        self.assertEqual(tr.outcome, "delivered")


class TestPolicies(_Base):
    def test_eager_removes_dead_route_immediately(self):
        eng, _ = self.boot("eager")
        eng.link_down("C1", "R1")
        eng.run_until(eng.now + 4)   # 检测已触发、SPF 尚未完成
        # C1 指向 R1 的表项要么切 LFA，要么已被清除，绝不保留死下一跳
        for e in eng.routers["C1"].fib.values():
            self.assertNotEqual(e.next_hop, "R1")

    def test_graceful_keeps_reachable_stale_route(self):
        eng, _ = self.boot("graceful")
        r1 = eng.routers["R1"]
        pfx = next(p for p in r1.local_prefixes
                   if str(p) == "10.1.1.0/24")
        r1.withdraw_prefix(pfx)
        eng.run_until(eng.now + 30)  # 未到 hold-down（120）
        stale = [e for e in eng.routers["C3"].fib.values() if e.stale]
        self.assertTrue(stale, "graceful 应在 hold-down 内保留临时路径")
        eng.run_until(eng.now + 200)
        stale = [e for e in eng.routers["C3"].fib.values() if e.stale]
        self.assertEqual(stale, [], "hold-down 到期必须老化删除")
        self.assertEqual(metrics.fib_mismatches(eng), [])

    def test_graceful_cannot_keep_dead_next_hop(self):
        eng, fp = self.boot("graceful")
        eng.link_down("C1", "R1")
        eng.run_until(eng.now + 4)
        for e in eng.routers["C1"].fib.values():
            self.assertNotEqual(e.next_hop, "R1")


class TestLFA(_Base):
    def test_frr_hits_lfa_without_waiting_spf(self):
        eng, fp = self.boot("eager")
        eng.link_down("C1", "R1")
        eng.run_until(eng.now + 3.5)  # 刚过检测(3.0)，未到 SPF(+5)
        # C3 去往 10.1.1.1 的报文仍应送达（经 LFA 路径 C2 绕行）
        tr = fp.send("pre-spf", "C3", 0x0A010101)
        self.assertEqual(tr.outcome, "delivered", tr.reason)
        self.assertTrue(any(h.via_lfa for h in tr.hops))

    def test_no_lfa_means_blackhole_until_spf(self):
        eng, fp = self.boot("eager", lfa_disabled=True)
        eng.link_down("C1", "R1")
        eng.run_until(eng.now + 3.5)
        tr = fp.send("pre-spf", "C3", 0x0A010101)
        self.assertEqual(tr.outcome, "blackhole")

    def test_disabled_neighbor_not_eligible(self):
        # 仅把 C2 的 LFA 关掉：C3 不再有合格邻区备份
        eng, _ = self.boot("eager")
        eng.topo.nodes["C2"].lfa_enabled = False
        eng.routers["C3"].run_spf()
        entry = eng.routers["C3"].fib_lookup(0x0A010101)
        self.assertIsNone(entry.lfa_backup)


class TestReplay(_Base):
    def _fail_and_replay(self, strict: bool):
        eng, _ = self.boot("eager", strict=strict)
        # 先制造一次 LSP 刷新，使网络中 C2 的当前序号推进到 2
        eng.routers["C2"].originate()
        eng.run_until(eng.now + 50)
        cur_seq = eng.routers["C2"].seq
        self.assertEqual(cur_seq, 2)
        # 旧全量表：C2 自身条目回绕到 seq=1（设备重启后的陈旧缓存）
        old = eng.capture_lsdb_snapshot("C2", rollback_seq=1)
        eng.node_fail("C2")
        eng.run_until(eng.now + 200)
        eng.node_recover("C2", replay=old, reoriginate_delay=60)
        eng.run_until(eng.now + 20)  # 旧表已泛洪、新 LSP 尚未发出
        return eng, cur_seq

    def test_strict_node_rejects_stale_replay(self):
        eng, cur_seq = self._fail_and_replay(strict=True)
        # strict：窗口内所有节点拒绝旧序号，当前表不被污染
        for n, r in eng.routers.items():
            held = r.lsdb.lsps.get("C2")
            if held is not None:
                self.assertGreaterEqual(held.seq, cur_seq,
                                        f"{n} 被旧表污染")
        total_rejected = sum(r.lsdb.rejected_stale
                             for r in eng.routers.values())
        self.assertGreater(total_rejected, 0)
        # 新 LSP 到达后全网收敛
        eng.run_until(eng.now + 200)
        self.assertEqual(metrics.fib_mismatches(eng), [])

    def test_naive_node_accepts_stale_replay(self):
        eng, cur_seq = self._fail_and_replay(strict=False)
        total_rejects = sum(r.lsdb.rejected_stale
                            for r in eng.routers.values())
        self.assertEqual(total_rejects, 0)
        polluted = any(
            r.lsdb.lsps.get("C2") is not None
            and r.lsdb.lsps["C2"].seq < cur_seq
            for n, r in eng.routers.items() if n != "C2")
        self.assertTrue(polluted, "朴素节点应在窗口内被旧全量表污染")
        # 新 LSP 最终到达后自愈
        eng.run_until(eng.now + 200)
        self.assertEqual(metrics.fib_mismatches(eng), [])

    def test_replay_pollution_audit_distinguishes_modes(self):
        # strict：污染峰值为 0；naive：多个邻居被降级到陈旧序号
        eng_s = self.boot("eager", strict=True)[0]
        eng_s.routers["C2"].originate()
        eng_s.run_until(eng_s.now + 50)
        old_s = eng_s.capture_lsdb_snapshot("C2", rollback_seq=1)
        eng_s.node_fail("C2")
        eng_s.run_until(eng_s.now + 200)
        eng_s.node_recover("C2", replay=old_s, reoriginate_delay=60)
        rec_t = eng_s.now
        eng_s.run_until(eng_s.now + 8)
        peak_s, _, view_s = metrics.replay_pollution(
            eng_s, "C2", 2, after=rec_t)
        self.assertEqual(peak_s, 0, view_s)

        eng_n = self.boot("eager", strict=False)[0]
        eng_n.routers["C2"].originate()
        eng_n.run_until(eng_n.now + 50)
        old_n = eng_n.capture_lsdb_snapshot("C2", rollback_seq=1)
        eng_n.node_fail("C2")
        eng_n.run_until(eng_n.now + 200)
        eng_n.node_recover("C2", replay=old_n, reoriginate_delay=60)
        rec_t2 = eng_n.now
        eng_n.run_until(eng_n.now + 8)
        peak_n, _, view_n = metrics.replay_pollution(
            eng_n, "C2", 2, after=rec_t2)
        self.assertGreater(peak_n, 0, view_n)


class TestLoopFreedom(unittest.TestCase):
    def test_no_forwarding_loop_in_all_scenarios(self):
        for kind in ("S1_withdraw", "S2_nexthop_fail",
                     "S3_interleave", "S4_replay"):
            res = run_scenario(kind, "graceful")
            for tr in res.fp.traces:
                self.assertNotEqual(tr.outcome, "loop",
                                    f"{kind} 出现环路: {tr.reason}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
