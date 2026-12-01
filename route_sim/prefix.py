"""IPv4 前缀与最长前缀匹配（LPM）。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prefix:
    """一个 IPv4 前缀，network 已按 length 截断。"""

    network: int
    length: int

    def contains(self, addr: int) -> bool:
        if self.length == 0:
            return True
        shift = 32 - self.length
        return (self.network >> shift) == (addr >> shift)

    def __str__(self) -> str:
        n = self.network
        return (
            f"{(n >> 24) & 255}.{(n >> 16) & 255}."
            f"{(n >> 8) & 255}.{n & 255}/{self.length}"
        )


def parse_prefix(text: str) -> Prefix:
    ip, length = text.strip().split("/")
    length = int(length)
    a, b, c, d = (int(x) for x in ip.split("."))
    raw = (a << 24) | (b << 16) | (c << 8) | d
    if length == 0:
        return Prefix(0, 0)
    mask = (0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF
    return Prefix(raw & mask, length)


def lpm(entries, addr: int):
    """对可迭代的 Prefix 做最长前缀匹配，返回最优 Prefix 或 None。"""
    best = None
    for pfx in entries:
        if pfx.contains(addr) and (best is None or pfx.length > best.length):
            best = pfx
    return best
