"""本地路由计算与转发查表仿真器。

模块划分：
- prefix:     IPv4 前缀与最长前缀匹配 (LPM)
- lsp:        链路状态报文 (LSP) 与单调序列号
- topology:   节点/区域/链路/前缀附着关系
- router:     路由器：LSDB、Dijkstra SPF、LFA、RIB/FIB、两种收敛策略
- engine:     离散事件引擎（虚拟时间、链路时延、故障检测、泛洪）
- forwarding: 逐跳转发与报文审计
- scenarios:  实验场景（前缀撤销、下一跳失效、交错、重连重放旧表）
- metrics:    收敛度量、ground truth 对照、报告生成
"""

__all__ = [
    "prefix",
    "lsp",
    "topology",
    "router",
    "engine",
    "forwarding",
    "scenarios",
    "metrics",
]
