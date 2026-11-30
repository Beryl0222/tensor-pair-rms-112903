"""复 RMS 归一化算子测试：前向、预算分配、训练伴随与重跑。"""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import numpy as np

from pair_rms import ComplexRmsNorm, Format, RequestSpec, load_bundle
from pair_rms.operator import _quantize

EXCHANGE = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


def raw_bundle() -> dict:
    return json.loads(EXCHANGE.read_text(encoding="utf-8"))


def make_op(**patch) -> ComplexRmsNorm:
    """按补丁字典生成算子；patch 的键替换交换包顶层字段。"""
    raw = raw_bundle()
    raw.update(patch)
    return ComplexRmsNorm(raw)


def tiny_bundle(*, channels, data, bindings, valid, groups, upstream=None,
                formats=None, tolerance=None, cell_cap=10, priority=None,
                cal=None, consumers=None, additional_valid=None,
                requests=None, epsilon=1e-104, work_cells=96,
                TrainTolerance=0.003) -> dict:
    """构造最小合成包，用于单点行为测试。"""
    slots = sorted({s for g in groups for s in g["slots"]})
    if cal is None:
        cal = {"v1": {"gain": {s: [1, 0] for s in slots},
                      "shift": {s: [0, 0] for s in slots}}}
    if upstream is None:
        upstream = {g["id"]: [[0, 0] for _ in g["channels"]] for g in groups}
    if formats is None:
        formats = [["q8", 8, 0.025], ["q12", 12, 0.001]]
    if tolerance is None:
        tolerance = [0.02, 0.001]
    if priority is None:
        priority = {g["id"]: 1 for g in groups}
    if requests is None:
        requests = [{"id": "r", "capture": "cap", "cal": "v1",
                     "extra_valid": False}]
    if additional_valid is None:
        additional_valid = [[1] * len(data[0]) for _ in data]
    return {
        "channels": channels,
        "captures": [{"id": "cap", "data": data, "bindings": bindings,
                      "valid": valid}],
        "additional_valid": additional_valid,
        "calibration": cal,
        "groups": groups,
        "consumer": {"epsilon": epsilon, "formats": formats,
                     "cell_cap": cell_cap, "tolerance": tolerance,
                     "train_tolerance": TrainTolerance,
                     "priority": priority, "work_cells": work_cells},
        "requests": requests,
        "upstream": upstream,
        "consumers": consumers or [],
    }


def patched_consumer(**kw) -> dict:
    """设备配置补丁：默认收紧 q8 档容差并放宽预算，使 q12 得以发出。"""
    consumer = raw_bundle()["consumer"]
    consumer.update(kw)
    return consumer


class ForwardTests(unittest.TestCase):
    """前向：复数对解释、有效对分母、大动态范围、定点编码。"""

    def test_layouts_give_same_logical_pairs(self):
        """两种物理布局经 bindings 解释后得到相同的复数对。"""
        raw = raw_bundle()
        raw["requests"].append({"id": "a2", "capture": "raw-interleaved",
                                "cal": "v1", "extra_valid": True})
        op = ComplexRmsNorm(raw)
        interleaved = op.run_request("a2")
        planar = op.run_request("b")
        for key in interleaved.groups:
            self.assertEqual(interleaved.groups[key].normalized,
                             planar.groups[key].normalized)
            self.assertEqual(interleaved.groups[key].internal,
                             planar.groups[key].internal)

    def test_only_valid_pairs_enter_denominator(self):
        """缺一部的对不进分母、没有归一值、不占码字。"""
        op = make_op()
        g0 = op.run_request("a").groups[(0, "g0")]
        # b 缺虚部：分母只含 a、c 两对，0.25 不得混入
        self.assertEqual(g0.valid_pairs, 2)
        np.testing.assert_allclose(g0.denominator, 1e100, rtol=1e-12)
        self.assertNotIn("b", g0.normalized)
        self.assertNotIn("b", g0.internal)
        np.testing.assert_allclose(g0.normalized["a"], 1 - 1j, rtol=1e-12)
        np.testing.assert_allclose(g0.normalized["c"], 2e-195 + 1e-195j,
                                   rtol=1e-9)
        codes = g0.tiers["q8"].codes
        self.assertEqual(list(codes), ["a", "c"])  # 码字流里没有 b

    def test_large_dynamic_range_stays_reliable(self):
        """1e150 与 1e-150 同组：归一值不溢出也不丢失。"""
        op = ComplexRmsNorm(tiny_bundle(
            channels=["p", "q"], data=[[1e150, 0.0, 1e-150, 0.0]],
            bindings={"p": [0, 1], "q": [2, 3]}, valid=[[1, 1, 1, 1]],
            groups=[{"id": "g", "channels": ["p", "q"], "min_pairs": 1,
                     "max_norm": 10.0, "slots": ["s", "s"]}]))
        g = op.run_request("r").groups[(0, "g")]
        self.assertTrue(np.isfinite(g.denominator))
        np.testing.assert_allclose(g.normalized["p"], np.sqrt(2), rtol=1e-12)
        np.testing.assert_allclose(g.normalized["q"], np.sqrt(2) * 1e-300,
                                   rtol=1e-9)
        # 归一值保留下来，即使码字只能记到 0
        self.assertEqual(g.tiers["q8"].codes["q"], (0, 0))

    def test_epsilon_floor_when_all_zero(self):
        """有效对全为零时分母退化为 sqrt(epsilon)。"""
        op = ComplexRmsNorm(tiny_bundle(
            channels=["z"], data=[[0.0, 0.0]], bindings={"z": [0, 1]},
            valid=[[1, 1]],
            groups=[{"id": "g", "channels": ["z"], "min_pairs": 1,
                     "max_norm": 10.0, "slots": ["s"]}],
            cal={"v1": {"gain": {"s": [1, 0]}, "shift": {"s": [0.5, 0.25]}}}))
        g = op.run_request("r").groups[(0, "g")]
        self.assertEqual(g.denominator, 1e-52)
        self.assertEqual(g.normalized["z"], 0j)
        self.assertEqual(g.internal["z"], 0.5 + 0.25j)
        self.assertEqual(g.tiers["q8"].codes["z"], (20, 10))

    def test_fixed_point_rounding_and_saturation(self):
        """最近偶数舍入、有符号饱和。"""
        q = Format("q", 8, 0.25, 0.02)  # 二进制尺度，商精确
        self.assertEqual(_quantize(0.625, q), 2)      # 2.5 -> 2（偶）
        self.assertEqual(_quantize(0.875, q), 4)      # 3.5 -> 4（偶）
        self.assertEqual(_quantize(1.125, q), 4)      # 4.5 -> 4（偶）
        self.assertEqual(_quantize(-0.625, q), -2)
        self.assertEqual(_quantize(100.0, q), 127)    # 饱和
        self.assertEqual(_quantize(-100.0, q), -128)
        q12 = Format("q12", 12, 0.25, 0.001)
        self.assertEqual(_quantize(1000.0, q12), 2047)
        self.assertEqual(_quantize(-1000.0, q12), -2048)

    def test_tier_rejected_by_decode_error(self):
        """饱和造成的解码复模误差超档容差 -> 该档不合格。"""
        op = ComplexRmsNorm(tiny_bundle(
            channels=["x"], data=[[4.0, 0.0]], bindings={"x": [0, 1]},
            valid=[[1, 1]],
            groups=[{"id": "g", "channels": ["x"], "min_pairs": 1,
                     "max_norm": 100.0, "slots": ["s"]}],
            cal={"v1": {"gain": {"s": [5, 0]}, "shift": {"s": [0, 0]}}}))
        g = op.run_request("r").groups[(0, "g")]
        self.assertEqual(g.internal["x"], 5.0 + 0j)
        for name in ("q8", "q12"):
            tier = g.tiers[name]
            self.assertFalse(tier.qualified)
            self.assertTrue(any("误差" in r for r in tier.reasons))
        self.assertIsNone(g.selected)

    def test_tier_rejected_by_max_norm(self):
        """解码后复数模超过 max_norm -> 该档不合格。"""
        op = ComplexRmsNorm(tiny_bundle(
            channels=["x"], data=[[4.0, 0.0]], bindings={"x": [0, 1]},
            valid=[[1, 1]],
            groups=[{"id": "g", "channels": ["x"], "min_pairs": 1,
                     "max_norm": 2.0, "slots": ["s"]}],
            cal={"v1": {"gain": {"s": [2.5, 0]}, "shift": {"s": [0, 0]}}}))
        g = op.run_request("r").groups[(0, "g")]
        tier = g.tiers["q8"]
        self.assertEqual(tier.decoded["x"], 2.5 + 0j)
        self.assertFalse(tier.qualified)
        self.assertTrue(any("max_norm" in r for r in tier.reasons))

    def test_min_pairs_blocks_group(self):
        """合格对数不足 min_pairs：无可发结果。"""
        op = make_op()
        g1 = op.run_request("a").groups[(0, "g1")]
        self.assertEqual(g1.valid_pairs, 2)
        self.assertFalse(g1.publishable)
        self.assertEqual(g1.tiers, {})
        self.assertIsNone(g1.selected)


class AllocationTests(unittest.TestCase):
    """整组预算分配：联合优化，不接受先选档再截断。"""

    def test_joint_allocation_beats_greedy_truncate(self):
        """低优先小组组合优于高优先大组：必须联合选，不得截断。"""
        groups = [
            {"id": "gA", "channels": ["x0", "x1", "x2"], "min_pairs": 1,
             "max_norm": 10.0, "slots": ["s", "s", "s"]},
            {"id": "gB", "channels": ["y0", "y1"], "min_pairs": 1,
             "max_norm": 10.0, "slots": ["s", "s"]},
            {"id": "gC", "channels": ["z0", "z1"], "min_pairs": 1,
             "max_norm": 10.0, "slots": ["s", "s"]},
        ]
        channels = ["x0", "x1", "x2", "y0", "y1", "z0", "z1"]
        data = [[v for i in range(7) for v in (1.0, 0.0)]]
        bindings = {c: [2 * i, 2 * i + 1] for i, c in enumerate(channels)}
        op = ComplexRmsNorm(tiny_bundle(
            channels=channels, data=data, bindings=bindings,
            valid=[[1] * 14], groups=groups, cell_cap=8,
            priority={"gA": 6, "gB": 5, "gC": 5}))
        frame = op.run_request("r")
        # 贪心按优先级先选 gA（6 单元）后其余都放不下，只得 6 分；
        # 联合最优是 gB + gC（8 单元，10 分）
        self.assertIsNone(frame.groups[(0, "gA")].selected)
        self.assertEqual(frame.groups[(0, "gB")].selected, "q8")
        self.assertEqual(frame.groups[(0, "gC")].selected, "q8")
        self.assertEqual(frame.priority_sum, 10)
        self.assertEqual(frame.emitted_cells, 8)

    def test_tie_prefers_fewer_cells(self):
        """同 priority 时选占用单元更少的档。"""
        op = make_op()
        g0 = op.run_request("a").groups[(0, "g0")]
        self.assertEqual(g0.selected, "q8")  # q8 4 单元 < q12 8 单元

    def test_tie_break_by_group_name_bytes(self):
        """同分同单元时按组名 UTF-8 字节序决胜。"""
        groups = [
            {"id": "b", "channels": ["y"], "min_pairs": 1,
             "max_norm": 10.0, "slots": ["s"]},
            {"id": "a", "channels": ["x"], "min_pairs": 1,
             "max_norm": 10.0, "slots": ["s"]},
        ]
        op = ComplexRmsNorm(tiny_bundle(
            channels=["x", "y"], data=[[1.0, 0.0, 1.0, 0.0]],
            bindings={"x": [0, 1], "y": [2, 3]}, valid=[[1, 1, 1, 1]],
            groups=groups, cell_cap=2, priority={"a": 5, "b": 5}))
        frame = op.run_request("r")
        self.assertEqual(frame.groups[(0, "a")].selected, "q8")
        self.assertIsNone(frame.groups[(0, "b")].selected)

    def test_tie_break_by_tier_name_bytes(self):
        """同分同单元时按档名 UTF-8 字节序决胜。"""
        op = ComplexRmsNorm(tiny_bundle(
            channels=["x"], data=[[1.0, 0.0]], bindings={"x": [0, 1]},
            valid=[[1, 1]],
            groups=[{"id": "g", "channels": ["x"], "min_pairs": 1,
                     "max_norm": 10.0, "slots": ["s"]}],
            formats=[["f2", 8, 0.025], ["f1", 8, 0.025]],
            tolerance=[1.0, 1.0], cell_cap=10))
        g = op.run_request("r").groups[(0, "g")]
        self.assertEqual(g.selected, "f1")

    def test_multi_pixel_budget_and_row_order(self):
        """多像素共享预算；同名组按像素行号决胜。"""
        op = ComplexRmsNorm(tiny_bundle(
            channels=["x"], data=[[1.0, 0.0], [2.0, 0.0]],
            bindings={"x": [0, 1]}, valid=[[1, 1], [1, 1]],
            groups=[{"id": "g", "channels": ["x"], "min_pairs": 1,
                     "max_norm": 10.0, "slots": ["s"]}],
            cell_cap=2, priority={"g": 5}))
        frame = op.run_request("r")
        self.assertEqual(frame.groups[(0, "g")].selected, "q8")
        self.assertIsNone(frame.groups[(1, "g")].selected)
        self.assertEqual(frame.emitted_cells, 2)

    def test_emitted_cells_never_exceed_cap(self):
        op = make_op()
        for frame in op.run_all().values():
            self.assertLessEqual(frame.emitted_cells, 10)

    def test_extra_valid_changes_errors_and_candidates(self):
        """补齐通道：旧组量化误差改变，原不合格组加入同一块码空间竞争。"""
        op = make_op()
        a = op.run_request("a")  # 不补齐
        b = op.run_request("b")  # extra_valid 补齐
        # 旧组 g0 的分母和实发误差都变了
        self.assertNotEqual(a.groups[(0, "g0")].denominator,
                            b.groups[(0, "g0")].denominator)
        self.assertNotEqual(a.groups[(0, "g0")].tiers["q8"].error,
                            b.groups[(0, "g0")].tiers["q8"].error)
        # 原不合格组 g1 补齐后成为候选，但仍受共享预算约束
        self.assertFalse(a.groups[(0, "g1")].publishable)
        self.assertTrue(b.groups[(0, "g1")].publishable)
        self.assertIsNone(b.groups[(0, "g1")].selected)  # 预算被 g0 占去


class TrainingTests(unittest.TestCase):
    """训练：领取资格看实发档位误差，梯度定义在编码前的值上。"""

    def test_eligibility_uses_emitted_tier_error(self):
        op = make_op()
        online = op.train("b", "online")
        self.assertFalse(online.complete)
        self.assertEqual(online.missing, ["g0", "g1"])
        self.assertIn("实发档位 q8", online.claims["g0"].reason)
        self.assertIn("未在共享码空间", online.claims["g1"].reason)
        cal = op.train("b", "camera-cal")
        self.assertTrue(cal.complete)
        claim = cal.claims["g0"]
        self.assertTrue(claim.claimed)
        self.assertEqual(claim.pixels[0].tier, "q8")
        np.testing.assert_allclose(claim.pixels[0].error, 0.00875607,
                                   rtol=1e-6)

    def test_gradients_use_pre_encoding_values(self):
        """槽梯度按编码前的归一值计算，与发出哪一档无关。"""
        op = make_op()
        cal = op.train("a", "camera-cal")
        blue = cal.gradients["blue"]
        np.testing.assert_allclose(blue.gain, 1.25 + 0.75j, rtol=1e-12)
        np.testing.assert_allclose(blue.shift, 4 - 0.25j, rtol=1e-12)
        # 换预算与档容差让 g0 改发 q12，梯度（定义在编码前）不变
        op24 = make_op(consumer=patched_consumer(cell_cap=24,
                                                 tolerance=[0.0001, 0.001]))
        g0_q8 = op.train("b", "camera-cal").gradients
        g0_q12 = op24.train("b", "camera-cal").gradients
        self.assertEqual(op24.run_request("b").groups[(0, "g0")].selected,
                         "q12")
        for slot in g0_q8:
            self.assertEqual(g0_q8[slot].gain, g0_q12[slot].gain)
            self.assertEqual(g0_q8[slot].shift, g0_q12[slot].shift)

    def test_merge_contributions_per_slot(self):
        """完整范围内的组合格后，按标定槽合并各组贡献。"""
        op = make_op(consumer=patched_consumer(cell_cap=24,
                                               tolerance=[0.0001, 0.001]))
        frame = op.run_request("b")
        self.assertEqual(frame.groups[(0, "g0")].selected, "q12")
        self.assertEqual(frame.groups[(0, "g1")].selected, "q12")
        rep = op.train("b", "online")
        self.assertTrue(rep.complete)
        np.testing.assert_allclose(rep.gradients["blue"].gain,
                                   1.6404756007405195 + 1.466281211048858j,
                                   rtol=1e-9)
        np.testing.assert_allclose(rep.gradients["blue"].shift, 3 + 0.35j,
                                   rtol=1e-12)
        np.testing.assert_allclose(rep.gradients["green"].gain,
                                   3.2863353450309967 - 1.3145341380123987j,
                                   rtol=1e-9)
        np.testing.assert_allclose(rep.gradients["green"].shift, 2 + 1.2j,
                                   rtol=1e-12)

    def test_part_specific_adjoints(self):
        """实部、虚部各自的伴随：归一值伴随与输入伴随。"""
        op = make_op()
        rep = op.train("a", "camera-cal")
        dz = rep.normalized_adjoints[(0, "g0")]
        np.testing.assert_allclose(dz["a"], 0.9375 - 0.5j, rtol=1e-12)
        np.testing.assert_allclose(dz["c"], 3 - 0.75j, rtol=1e-12)
        dx = rep.input_adjoints[(0, "g0")]
        np.testing.assert_allclose(dx["a"], 3.75e-101 + 3.75e-101j, rtol=1e-9)
        np.testing.assert_allclose(dx["c"], 3e-100, rtol=1e-9)
        self.assertNotIn("b", dz)  # 残缺对不产生伴随
        self.assertNotIn("b", dx)

    def test_audit_reports_missing_contributions(self):
        """核对各训练请求缺的是哪一项贡献。"""
        op = make_op()
        audit = op.audit()
        self.assertEqual(audit["a"]["online"].missing, ["g1"])
        self.assertEqual(audit["b"]["online"].missing, ["g0", "g1"])
        self.assertEqual(audit["c"]["online"].missing, ["g0", "g1"])
        for req in ("a", "b", "c"):
            self.assertTrue(audit[req]["camera-cal"].complete)
        summary = op.audit_summary()
        self.assertIn("请求 a / online: 缺 g1", summary)


class RerunTests(unittest.TestCase):
    """更换有效位、布局或标定后，重跑取得新一轮码字和重建值。"""

    def test_change_valid_bits(self):
        op = make_op()
        before = op.run_request("a")
        self.assertEqual(before.groups[(0, "g0")].valid_pairs, 2)
        op.set_valid("raw-interleaved", [[1, 1, 1, 1, 1, 1, 1, 1]])
        after = op.run_request("a")
        self.assertEqual(after.groups[(0, "g0")].valid_pairs, 3)
        self.assertTrue(after.groups[(0, "g1")].publishable)
        # 与同样补齐的 planar 请求发出相同码字
        self.assertEqual(after.codewords(), op.run_request("b").codewords())

    def test_change_calibration(self):
        op = make_op()
        raw = raw_bundle()
        new_cal = copy.deepcopy(raw["calibration"]["v1"])
        new_cal["gain"]["blue"] = [0.5, 0]
        new_cal["shift"]["blue"] = [0.1, 0.2]
        op.set_calibration("v1", new_cal)
        frame = op.run_request("a")
        rec = frame.reconstructed()[(0, "g0")]
        np.testing.assert_allclose(rec["a"], 0.6 - 0.3j, rtol=1e-12)
        np.testing.assert_allclose(rec["c"], 0.1 + 0.2j, rtol=1e-12)

    def test_change_layout(self):
        op = make_op()
        op.set_bindings("raw-interleaved",
                        {"a": [0, 4], "b": [1, 5], "c": [2, 6], "d": [3, 7]})
        g0 = op.run_request("a").groups[(0, "g0")]
        # 新布局下 b 落回有效位内，g0 变成 3 个合格对
        self.assertEqual(g0.valid_pairs, 3)
        np.testing.assert_allclose(g0.normalized["a"].real,
                                   1.224744871391589, rtol=1e-9)

    def test_audit_tracks_rerun(self):
        """更换后审计随之更新：能核对出各训练请求缺哪项贡献。"""
        op = make_op()
        op.set_valid("raw-interleaved", [[1, 1, 1, 1, 1, 1, 1, 1]])
        audit = op.audit()
        # 补齐后请求 a 的 g1 进入候选但预算不足，online 仍缺两项
        self.assertEqual(audit["a"]["online"].missing, ["g0", "g1"])
        self.assertTrue(audit["a"]["camera-cal"].complete)


class WorkspaceTests(unittest.TestCase):
    """活动工作区按值单元与索引单元计，不超设备预算。"""

    def test_workspace_within_budget(self):
        op = make_op()
        self.assertEqual(op.workspace_cells(), 12 * 3 + 8)  # 最大组 3 通道
        for frame in op.run_all().values():
            self.assertLessEqual(
                frame.workspace_cells + frame.emitted_cells,
                op.bundle.work_cells)


if __name__ == "__main__":
    unittest.main()
