"""链路状态报文 LSP：携带序列号、邻接、附着前缀与聚合前缀。"""
from __future__ import annotations

from dataclasses import dataclass, field

from .prefix import Prefix


@dataclass(frozen=True)
class LSP:
    """一个起源节点在某一时刻的链路状态通告。

    seq 单调递增，接收端据此拒绝旧实例（重放防护的核心）。
    links:     (邻居节点, 链路代价)
    prefixes:  本节点直连（附着）的具体前缀
    aggregates:(聚合前缀, 覆盖区域) —— 仅 ABR 在仍有该区域邻接时生成
    """

    origin: str
    seq: int
    links: tuple[tuple[str, int], ...] = ()
    prefixes: tuple[Prefix, ...] = ()
    aggregates: tuple[tuple[Prefix, str], ...] = ()

    def key(self) -> tuple[str, int]:
        return (self.origin, self.seq)


@dataclass
class LSDB:
    """单个路由器维护的链路状态库：按起源保存最新 LSP。"""

    lsps: dict[str, LSP] = field(default_factory=dict)
    # 统计：被序列号检查拒绝的旧报文（含重复）
    rejected_stale: int = 0
    duplicates: int = 0

    def receive(self, lsp: LSP, strict: bool) -> str:
        """写入 LSP，返回 'accepted' | 'stale' | 'duplicate'。

        strict=True：只接受更高序列号（标准链路状态行为）。
        strict=False：朴素实现，低序列号也会覆盖（用于重放危害对照）。
        """
        cur = self.lsps.get(lsp.origin)
        if cur is None:
            self.lsps[lsp.origin] = lsp
            return "accepted"
        if lsp.seq == cur.seq:
            self.duplicates += 1
            return "duplicate"
        if lsp.seq < cur.seq:
            if strict:
                self.rejected_stale += 1
                return "stale"
            # 朴素节点：旧报文覆盖新报文（危险行为）
            self.lsps[lsp.origin] = lsp
            return "accepted"
        self.lsps[lsp.origin] = lsp
        return "accepted"
