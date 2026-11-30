"""复 RMS 归一化算子：CPU 推理与训练共用。

公共入口：

    from pair_rms import load_bundle, ComplexRmsNorm

    op = ComplexRmsNorm(load_bundle("inputs/exchange.json"))
    frames = op.run_all()          # 推理：整组码字与重建值
    report = op.train("b", "camera-cal")  # 训练：按槽合并梯度与领取资格
"""
from .bundle import (Bundle, ConsumerSpec, Format, GroupSpec, RequestSpec,
                     load_bundle, parse_bundle)
from .operator import (Claim, ComplexRmsNorm, FrameResult, GroupResult,
                       PixelClaim, SlotGrad, TierResult, TrainReport)

__all__ = [
    "Bundle", "ConsumerSpec", "Format", "GroupSpec", "RequestSpec",
    "load_bundle", "parse_bundle",
    "Claim", "ComplexRmsNorm", "FrameResult", "GroupResult",
    "PixelClaim", "SlotGrad", "TierResult", "TrainReport",
]
