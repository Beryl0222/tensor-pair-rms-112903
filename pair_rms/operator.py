"""复 RMS 归一化算子：CPU 推理与训练共用。

前向（推理）：
    有效对参加组尺度 → 归一化 → 按槽复增益偏置 → 定点编码 →
    合格判定（合格对数 / 解码模 / 复模误差）→ 整组预算分配。
训练（校准）：
    上游伴随按编码前的内部值定义，按标定槽合并各组贡献；
    领取资格看实际发出档位的解码误差与调用方声明的完整范围。

数值约定：
    * 分母用缩放后的平方平均再与 sqrt(epsilon) 取 hypot，
      1e100 与 1e-95 同组时既不溢出也不丢失归一值。
    * 缺一部的对没有归一值，不进分母，也不产生伴随。
    * 定点码为有符号整数，最近偶数舍入并饱和，乘尺度解码。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .bundle import (Bundle, ConsumerSpec, Format, GroupSpec, RequestSpec,
                     parse_bundle)


# ---------------------------------------------------------------------------
# 结果结构
# ---------------------------------------------------------------------------

@dataclass
class TierResult:
    """一个组在某档位下的编码结果。"""

    name: str
    cells: int                       # 该档占用的码空间单元
    error: float                     # 解码与内部值的最大绝对复模误差
    max_decoded_norm: float          # 解码后复数的最大模
    qualified: bool
    reasons: tuple[str, ...]         # 不合格原因（合格时为空）
    codes: dict[str, tuple[int, int]]   # 通道 -> (实部码, 虚部码)，按组通道顺序
    decoded: dict[str, complex]      # 通道 -> 重建值


@dataclass
class GroupResult:
    """一个 (像素行, 组) 实体的前向结果。"""

    pixel: int
    group: str
    valid_pairs: int                 # 合格对数（两部皆有效的复通道数）
    publishable: bool                # 合格对数是否达到 min_pairs
    denominator: float | None        # 组尺度（无合格对时为 None）
    normalized: dict[str, complex]   # 有效对的归一值
    internal: dict[str, complex]     # 编码前的内部值（归一值复乘加标定）
    tiers: dict[str, TierResult]     # 各合格档位的编码结果（不可发布时为空）
    selected: str | None             # 预算分配后实际发出的档


@dataclass
class FrameResult:
    """一次请求（一帧）的推理结果。"""

    request: str
    groups: dict[tuple[int, str], GroupResult]   # (像素行, 组名) -> 结果
    emitted_cells: int               # 本次发出的全部像素组占用单元
    priority_sum: float              # 发出组的 priority 之和
    workspace_cells: int             # 算子活动工作区（值单元 + 索引单元）

    def codewords(self) -> dict[tuple[int, str], tuple[str, list[tuple[str, int, int]]]]:
        """整组可消费的码字：{(像素行, 组): (档名, [(通道, 实码, 虚码), ...])}。"""
        out: dict[tuple[int, str], tuple[str, list[tuple[str, int, int]]]] = {}
        for key, gres in self.groups.items():
            if gres.selected is None:
                continue
            tier = gres.tiers[gres.selected]
            stream = [(ch, c[0], c[1]) for ch, c in tier.codes.items()]
            out[key] = (gres.selected, stream)
        return out

    def reconstructed(self) -> dict[tuple[int, str], dict[str, complex]]:
        """本轮发出的重建（解码）值：{(像素行, 组): {通道: 复数值}}。"""
        out: dict[tuple[int, str], dict[str, complex]] = {}
        for key, gres in self.groups.items():
            if gres.selected is None:
                continue
            out[key] = dict(gres.tiers[gres.selected].decoded)
        return out


@dataclass
class PixelClaim:
    pixel: int
    tier: str | None
    error: float | None
    claimed: bool
    reason: str


@dataclass
class Claim:
    """训练调用方对某个组的领取资格（跨像素汇总）。"""

    group: str
    claimed: bool
    reason: str
    pixels: list[PixelClaim]


@dataclass
class SlotGrad:
    """一个标定槽的合并梯度（定义在编码前的内部值上）。"""

    gain: complex = 0j
    shift: complex = 0j


@dataclass
class TrainReport:
    """一次 (请求, 训练调用方) 的训练审计。"""

    request: str
    consumer: str
    cal: str
    claims: dict[str, Claim]                       # 完整范围内各组的领取资格
    complete: bool                                 # 完整范围是否全部领到
    missing: list[str]                             # 缺的是哪一项贡献
    gradients: dict[str, SlotGrad]                 # 标定槽 -> 合并梯度
    normalized_adjoints: dict[tuple[int, str], dict[str, complex]]  # dL/dz
    input_adjoints: dict[tuple[int, str], dict[str, complex]]       # dL/dx


# ---------------------------------------------------------------------------
# 算子
# ---------------------------------------------------------------------------

class ComplexRmsNorm:
    """复 RMS 归一化算子。构造后可通过 set_* 更换有效位、布局或标定再重跑。"""

    def __init__(self, bundle: Bundle | dict):
        self.bundle = parse_bundle(bundle) if isinstance(bundle, dict) else bundle

    # -- 输入更换（更换有效位、布局或标定后，重跑即得新一轮码字和重建值） ----

    def set_valid(self, capture_id: str, valid: list[list[int]]) -> None:
        self.bundle.captures[capture_id]["valid"] = valid

    def set_additional_valid(self, valid: list[list[int]]) -> None:
        self.bundle.additional_valid = valid

    def set_bindings(self, capture_id: str, bindings: dict[str, list[int]]) -> None:
        self.bundle.captures[capture_id]["bindings"] = bindings

    def set_calibration(self, version: str, cal: dict) -> None:
        self.bundle.calibration[version] = cal

    # -- 工作区 --------------------------------------------------------------

    def workspace_cells(self) -> int:
        """活动工作区（值单元 + 索引单元），按最大组通道数计，逐像素流式复用。"""
        cmax = max((len(g.channels) for g in self.bundle.groups), default=0)
        value_cells = 8 * cmax + 4   # 归一值/内部值/上游/解码缓冲各 2C，加分母等标量
        index_cells = 4 * cmax + 4   # 码字、有效通道索引、槽索引、行号
        return value_cells + index_cells

    # -- 前向 ----------------------------------------------------------------

    def run_request(self, request: str | RequestSpec) -> FrameResult:
        """对一次请求做整帧推理：逐像素逐组前向，再做整组预算分配。"""
        req = self.bundle.request(request) if isinstance(request, str) else request
        capture = self.bundle.captures[req.capture]
        groups: dict[tuple[int, str], GroupResult] = {}
        for pixel in range(len(capture["data"])):
            for spec in self.bundle.groups:
                groups[(pixel, spec.id)] = self._group_forward(req, pixel, spec)
        selection, priority_sum, emitted = self._allocate(groups)
        for key, tier_name in selection.items():
            groups[key].selected = tier_name
        return FrameResult(request=req.id, groups=groups, emitted_cells=emitted,
                           priority_sum=priority_sum,
                           workspace_cells=self.workspace_cells())

    def run_all(self) -> dict[str, FrameResult]:
        return {req.id: self.run_request(req) for req in self.bundle.requests}

    def _valid_row(self, req: RequestSpec, pixel: int) -> list[int]:
        if req.extra_valid:
            return self.bundle.additional_valid[pixel]
        return self.bundle.captures[req.capture]["valid"][pixel]

    def _pairs(self, req: RequestSpec, pixel: int) -> dict[str, tuple[complex, bool]]:
        """按 bindings 把物理排列解释成复数对，并标记两部是否皆有效。"""
        capture = self.bundle.captures[req.capture]
        data = capture["data"][pixel]
        valid = self._valid_row(req, pixel)
        pairs: dict[str, tuple[complex, bool]] = {}
        for ch in self.bundle.channels:
            ire, iim = capture["bindings"][ch]
            both = bool(valid[ire]) and bool(valid[iim])
            pairs[ch] = (complex(data[ire], data[iim]), both)
        return pairs

    def _denominator(self, mags: list[float]) -> float:
        """有效对平方模的算术平均加 epsilon 后开方；缩放计算避免溢出。"""
        if not mags:
            return math.sqrt(self.bundle.epsilon)
        m = max(mags)
        if m == 0.0:
            return math.sqrt(self.bundle.epsilon)
        mean_scaled = sum((v / m) ** 2 for v in mags) / len(mags)
        rms = m * math.sqrt(mean_scaled)
        return float(np.hypot(rms, math.sqrt(self.bundle.epsilon)))

    def _group_forward(self, req: RequestSpec, pixel: int,
                       spec: GroupSpec) -> GroupResult:
        pairs = self._pairs(req, pixel)
        cal = self.bundle.calibration[req.cal]
        valid_chs = [ch for ch in spec.channels if pairs[ch][1]]
        n = len(valid_chs)
        publishable = n >= spec.min_pairs
        normalized: dict[str, complex] = {}
        internal: dict[str, complex] = {}
        denominator: float | None = None
        if n > 0:
            denominator = self._denominator(
                [abs(pairs[ch][0]) for ch in valid_chs])
            normalized = {ch: pairs[ch][0] / denominator for ch in valid_chs}
            for ch, slot in zip(spec.channels, spec.slots):
                z = normalized.get(ch)
                if z is None:
                    continue  # 缺一部的对没有归一值
                g = cal["gain"][slot]
                s = cal["shift"][slot]
                internal[ch] = z * complex(g[0], g[1]) + complex(s[0], s[1])
        tiers: dict[str, TierResult] = {}
        if publishable:
            for fmt in self.bundle.formats:
                tiers[fmt.name] = self._encode_tier(fmt, spec, internal)
        return GroupResult(pixel=pixel, group=spec.id, valid_pairs=n,
                           publishable=publishable, denominator=denominator,
                           normalized=normalized, internal=internal,
                           tiers=tiers, selected=None)

    def _encode_tier(self, fmt: Format, spec: GroupSpec,
                     internal: dict[str, complex]) -> TierResult:
        codes: dict[str, tuple[int, int]] = {}
        decoded: dict[str, complex] = {}
        error = 0.0
        max_norm = 0.0
        for ch, y in internal.items():
            re_code = _quantize(y.real, fmt)
            im_code = _quantize(y.imag, fmt)
            codes[ch] = (re_code, im_code)
            dec = complex(re_code * fmt.scale, im_code * fmt.scale)
            decoded[ch] = dec
            error = max(error, abs(dec - y))
            max_norm = max(max_norm, abs(dec))
        reasons = []
        if error > fmt.tolerance:
            reasons.append(
                f"解码复模误差 {error:.6g} 超过档容差 {fmt.tolerance:.6g}")
        if max_norm > spec.max_norm:
            reasons.append(
                f"解码模 {max_norm:.6g} 超过 max_norm {spec.max_norm:.6g}")
        return TierResult(name=fmt.name,
                          cells=len(internal) * 2 * fmt.cells_per_code,
                          error=error, max_decoded_norm=max_norm,
                          qualified=not reasons, reasons=tuple(reasons),
                          codes=codes, decoded=decoded)

    # -- 整组预算分配 ---------------------------------------------------------

    def _allocate(self, groups: dict[tuple[int, str], GroupResult]
                  ) -> tuple[dict[tuple[int, str], str], float, int]:
        """全帧所有组共享 cell_cap 的整组分配。

        先最大化发出组 priority 之和，同分时最小化占用单元，
        再按组名及档名 UTF-8 字节序决胜（像素行号参与同名组比较）。
        只做联合优化，不做"先独立选档再截断"。
        """
        cap = self.bundle.cell_cap
        keys = list(groups.keys())
        # 状态：(priority 和, 占用单元) -> (排序后的条目键, 选择)
        states: dict[tuple[float, int], tuple[tuple, tuple]] = {(0.0, 0): ((), ())}
        for idx, key in enumerate(keys):
            pixel, gid = key
            gres = groups[key]
            base = (gid.encode("utf-8"), pixel)
            priority = self.bundle.priority.get(gid, 0.0)
            options = [(t.name, t.cells) for t in gres.tiers.values() if t.qualified]
            nxt = dict(states)  # 该实体不发出
            for (pri, cells), (items, choices) in states.items():
                for tier_name, cost in options:
                    ncells = cells + cost
                    if ncells > cap:
                        continue
                    npri = pri + priority
                    nitems = tuple(sorted(items + (base + (tier_name.encode("utf-8"),),)))
                    nchoices = choices + ((idx, tier_name),)
                    cur = nxt.get((npri, ncells))
                    if cur is None or nitems < cur[0]:
                        nxt[(npri, ncells)] = (nitems, nchoices)
            states = _prune(nxt)
        (best_pri, best_cells), (_items, choices) = min(
            states.items(), key=lambda kv: (-kv[0][0], kv[0][1], kv[1][0]))
        selection = {keys[idx]: tier for idx, tier in choices}
        return selection, best_pri, best_cells

    # -- 训练 -----------------------------------------------------------------

    def train(self, request: str, consumer: str) -> TrainReport:
        """训练审计：按实际发出的档位误差与调用方完整范围决定领取资格。"""
        req = self.bundle.request(request)
        con = self.bundle.consumer(consumer)
        frame = self.run_request(req)
        claims: dict[str, Claim] = {}
        gradients: dict[str, SlotGrad] = {}
        norm_adj: dict[tuple[int, str], dict[str, complex]] = {}
        input_adj: dict[tuple[int, str], dict[str, complex]] = {}
        missing: list[str] = []
        for gid in con.complete:
            entities = sorted(k for k in frame.groups if k[1] == gid)
            claim = self._claim_group(con, frame, gid, entities)
            claims[gid] = claim
            if not claim.claimed:
                missing.append(gid)
                continue
            for key in entities:
                gres = frame.groups[key]
                slot_grads, dz, dx = self._group_backward(req, gres)
                for slot, (gr, gi, sr, si) in slot_grads.items():
                    acc = gradients.setdefault(slot, SlotGrad())
                    acc.gain += complex(gr, gi)
                    acc.shift += complex(sr, si)
                norm_adj[key] = dz
                input_adj[key] = dx
        return TrainReport(request=req.id, consumer=con.id, cal=req.cal,
                           claims=claims, complete=not missing, missing=missing,
                           gradients=gradients, normalized_adjoints=norm_adj,
                           input_adjoints=input_adj)

    def _claim_group(self, con: ConsumerSpec, frame: FrameResult, gid: str,
                     entities: list[tuple[int, str]]) -> Claim:
        spec = next((g for g in self.bundle.groups if g.id == gid), None)
        if spec is None or not entities:
            return Claim(group=gid, claimed=False,
                         reason=f"组 {gid} 不在本帧像素组内", pixels=[])
        pixels: list[PixelClaim] = []
        for key in entities:
            pixel, _ = key
            gres = frame.groups[key]
            if not gres.publishable:
                pixels.append(PixelClaim(
                    pixel=pixel, tier=None, error=None, claimed=False,
                    reason=f"合格对 {gres.valid_pairs} 不足 min_pairs {spec.min_pairs}"))
                continue
            if gres.selected is None:
                pixels.append(PixelClaim(
                    pixel=pixel, tier=None, error=None, claimed=False,
                    reason="组未在共享码空间预算内发出"))
                continue
            tier = gres.tiers[gres.selected]
            if tier.error > con.train_tolerance:
                pixels.append(PixelClaim(
                    pixel=pixel, tier=gres.selected, error=tier.error, claimed=False,
                    reason=f"实发档位 {gres.selected} 误差 {tier.error:.6g} "
                           f"超过门槛 {con.train_tolerance:.6g}"))
                continue
            pixels.append(PixelClaim(pixel=pixel, tier=gres.selected,
                                     error=tier.error, claimed=True, reason=""))
        claimed = bool(pixels) and all(p.claimed for p in pixels)
        reason = "" if claimed else "；".join(
            f"像素 {p.pixel}: {p.reason}" for p in pixels if not p.claimed)
        return Claim(group=gid, claimed=claimed, reason=reason, pixels=pixels)

    def _group_backward(self, req: RequestSpec, gres: GroupResult):
        """单组伴随：返回 (各槽参数梯度, dL/dz, dL/dx)，全部用编码前的值。"""
        spec = next(g for g in self.bundle.groups if g.id == gres.group)
        cal = self.bundle.calibration[req.cal]
        upstream = self.bundle.upstream[spec.id]
        slot_grads: dict[str, list[float]] = {}
        dz: dict[str, complex] = {}
        w_of: dict[str, complex] = {}
        for ch, slot, up in zip(spec.channels, spec.slots, upstream):
            z = gres.normalized.get(ch)
            if z is None:
                continue  # 缺一部的对没有归一值，不产生伴随
            w = complex(up[0], up[1])  # 实部、虚部各自的上游权重
            gain = complex(cal["gain"][slot][0], cal["gain"][slot][1])
            dz[ch] = complex(w.real * gain.real + w.imag * gain.imag,
                             -w.real * gain.imag + w.imag * gain.real)
            w_of[ch] = w
            acc = slot_grads.setdefault(slot, [0.0, 0.0, 0.0, 0.0])
            acc[0] += w.real * z.real + w.imag * z.imag   # dL/d gain_re
            acc[1] += w.imag * z.real - w.real * z.imag   # dL/d gain_im
            acc[2] += w.real                              # dL/d shift_re
            acc[3] += w.imag                              # dL/d shift_im
        # 输入伴随：dL/dx_k = (w_k - z_k * dot/n) / r，只用归一值表示，数值稳健
        dx: dict[str, complex] = {}
        n = gres.valid_pairs
        if n > 0 and gres.denominator:
            dot = sum(w_of[ch].real * z.real + w_of[ch].imag * z.imag
                      for ch, z in gres.normalized.items())
            for ch, z in gres.normalized.items():
                w = w_of[ch]
                dx[ch] = complex(w.real - z.real * dot / n,
                                 w.imag - z.imag * dot / n) / gres.denominator
        return slot_grads, dz, dx

    # -- 审计 -----------------------------------------------------------------

    def audit(self) -> dict[str, dict[str, TrainReport]]:
        """核对各训练请求缺的是哪一项贡献：{请求: {调用方: TrainReport}}。"""
        return {req.id: {con.id: self.train(req.id, con.id)
                         for con in self.bundle.consumers}
                for req in self.bundle.requests}

    def audit_summary(self) -> str:
        """人类可读的审计摘要。"""
        lines = []
        for req_id, per_consumer in self.audit().items():
            for con_id, rep in per_consumer.items():
                status = "完整" if rep.complete else f"缺 {','.join(rep.missing)}"
                lines.append(f"请求 {req_id} / {con_id}: {status}")
                for gid, claim in rep.claims.items():
                    if not claim.claimed:
                        lines.append(f"  组 {gid}: {claim.reason}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _quantize(value: float, fmt: Format) -> int:
    """有符号定点码：最近偶数舍入并饱和。"""
    code = np.rint(value / fmt.scale)
    return int(np.clip(code, fmt.qmin, fmt.qmax))


def _prune(states: dict[tuple[float, int], tuple]) -> dict[tuple[float, int], tuple]:
    """帕累托裁剪：priority 不更低且占用不更高的状态支配其余状态。"""
    keep: dict[tuple[float, int], tuple] = {}
    max_pri = -math.inf
    for key in sorted(states, key=lambda k: (k[1], -k[0])):
        if key[0] > max_pri:
            keep[key] = states[key]
            max_pri = key[0]
    return keep
