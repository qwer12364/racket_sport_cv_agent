"""
羽毛球单打得失分推断模块（基于四模态 CV 输出的后处理推理 + BWF 发球规则校验）。

核心思路：
1. 落点初判：
   - 末拍后找到最后一个有效球落点 L(x, y)（归一化坐标系：x∈[0,1], y∈[0,1], y=0.5 为球网）：
     - 若 L 落在末拍击球方 P 自己半场（未过网） -> P 失分，类型 net_error（下网）
     - 若 L 落在对方半场且在单打界内（0 <= x <= 1 且对方半场 y 在 [0,1] 内） -> P 得分，类型 winner（致胜球）
     - 若 L 落在对方半场但越出单打边线/底线 -> P 失分，类型 out_of_bounds（出界）
     - 若轨迹丢失或非常接近边界线（< LINE_MARGIN） -> 标记 uncertain，降低置信度
2. BWF 羽毛球单打规则校验（核心面试亮点）：
   - 校验 1（发球权一致性）：下一回合的发球方必须等于本回合得分方！若落点初判为 uncertain 或与下一回合发球方冲突，优先以发球权校验修正胜者并记录 rule_validation。
   - 校验 2（单打发球区奇偶校验）：发球方得分为偶数时在右发球区发球（near: x>=0.5, far: x<=0.5），得分为奇数时在左发球区发球（near: x<0.5, far: x>0.5），辅助验证累计比分是否一致。
3. 支持前端人工比分校正，并在校正后自动重算比分走势、得分方式分布、失误类型与球种贡献。
"""

from bisect import bisect_right
from collections import Counter
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from review.analytics_engine import _prepare_ball, _prepare_poses, split_stroke_rallies
from shared.cv_contract.schemas import CVFourModalPayload

Side = Literal["near", "far"]
OutcomeReason = Literal["winner", "net_error", "out_of_bounds", "uncertain"]

_LINE_MARGIN = 0.035  # 距单打边线/底线 3.5% 以内视为压线边缘（低置信度）
_RALLY_GAP_SECONDS = 5.0


class RallyOutcomeItem(BaseModel):
    rally_index: int
    start_sec: float
    end_sec: float
    shot_count: int
    server: Side
    server_box: Literal["right", "left", "unknown"] = "unknown"
    last_hitter: Side
    last_stroke_type: str
    landing_xy_norm: list[float] | None = None
    winner: Side | None = None
    reason: OutcomeReason = "uncertain"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    validation_notes: list[str] = Field(default_factory=list)
    manually_corrected: bool = False
    score_after: dict[Side, int] = Field(default_factory=lambda: {"near": 0, "far": 0})


class RallyOutcomeSummary(BaseModel):
    is_estimated: bool = True
    total_rallies: int = 0
    final_score: dict[Side, int] = Field(default_factory=lambda: {"near": 0, "far": 0})
    uncertain_count: int = 0
    avg_confidence: float = 0.0
    score_progression: list[dict[str, Any]] = Field(default_factory=list)
    winner_stroke_breakdown: dict[Side, dict[str, int]] = Field(
        default_factory=lambda: {"near": {}, "far": {}}
    )
    error_breakdown: dict[Side, dict[str, int]] = Field(
        default_factory=lambda: {"near": {"net_error": 0, "out_of_bounds": 0}, "far": {"net_error": 0, "out_of_bounds": 0}}
    )
    stroke_net_contribution: dict[Side, dict[str, dict[str, int]]] = Field(
        default_factory=lambda: {"near": {}, "far": {}}
    )
    rallies: list[RallyOutcomeItem] = Field(default_factory=list)


def _other(side: Side) -> Side:
    return "far" if side == "near" else "near"


def _detect_serve_box(side: Side, x_norm: float | None) -> Literal["right", "left", "unknown"]:
    if x_norm is None:
        return "unknown"
    if side == "near":
        return "right" if x_norm >= 0.5 else "left"
    # 远端球员面向近端，其右手侧对应画面左侧 (x <= 0.5)
    return "right" if x_norm <= 0.5 else "left"


def _classify_landing(
    last_hitter: Side, landing: list[float] | None
) -> tuple[Side | None, OutcomeReason, float, str]:
    if landing is None:
        return None, "uncertain", 0.35, "末拍后羽毛球轨迹丢失，无法直接判落点"

    x, y = landing
    # 检查是否落在自己半场（下网/未过网）
    in_own_half = (y < 0.5) if last_hitter == "near" else (y > 0.5)
    if in_own_half:
        near_net = abs(y - 0.5) < 0.02
        conf = 0.65 if near_net else 0.85
        return _other(last_hitter), "net_error", conf, "球未过网，落回本方半场判定为下网失误"

    # 球已过网，判断是否在对方单打界内：x∈[0,1], 对方半场 y∈(0.5,1] 或 [0,0.5)
    in_x = 0.0 <= x <= 1.0
    in_y = (0.5 <= y <= 1.0) if last_hitter == "near" else (0.0 <= y <= 0.5)
    dist_to_x_line = min(abs(x - 0.0), abs(x - 1.0))
    dist_to_baseline = abs(y - 1.0) if last_hitter == "near" else abs(y - 0.0)
    near_line = min(dist_to_x_line, dist_to_baseline) < _LINE_MARGIN

    if in_x and in_y:
        conf = 0.58 if near_line else 0.84
        note = "球落对方界内但接近边线/底线（压线风险）" if near_line else "球落对方单打界内，判定为致胜得分"
        return last_hitter, "winner", conf, note

    conf = 0.56 if near_line else 0.86
    note = "球略微越界（接近边线/底线）" if near_line else "球落对方单打边线或底线外，判定为出界失误"
    return _other(last_hitter), "out_of_bounds", conf, note


def _recompute_aggregates(rallies: list[RallyOutcomeItem]) -> RallyOutcomeSummary:
    scores: dict[Side, int] = {"near": 0, "far": 0}
    progression: list[dict[str, Any]] = []
    winner_strokes: dict[Side, Counter[str]] = {"near": Counter(), "far": Counter()}
    errors: dict[Side, Counter[str]] = {
        "near": Counter({"net_error": 0, "out_of_bounds": 0}),
        "far": Counter({"net_error": 0, "out_of_bounds": 0}),
    }
    stroke_contrib: dict[Side, dict[str, dict[str, int]]] = {"near": {}, "far": {}}

    for item in rallies:
        if item.winner in ("near", "far"):
            scores[item.winner] += 1
            hitter = item.last_hitter
            stype = item.last_stroke_type
            stroke_contrib[hitter].setdefault(stype, {"won": 0, "lost": 0})
            if item.winner == hitter:
                winner_strokes[hitter][stype] += 1
                stroke_contrib[hitter][stype]["won"] += 1
            else:
                stroke_contrib[hitter][stype]["lost"] += 1
                if item.reason in ("net_error", "out_of_bounds"):
                    errors[hitter][item.reason] += 1
        item.score_after = {"near": scores["near"], "far": scores["far"]}
        progression.append(
            {
                "rally_index": item.rally_index,
                "near": scores["near"],
                "far": scores["far"],
                "winner": item.winner,
                "reason": item.reason,
                "last_stroke_type": item.last_stroke_type,
                "confidence": round(item.confidence, 2),
            }
        )

    uncertain = sum(1 for r in rallies if r.winner is None or r.reason == "uncertain")
    avg_conf = round(sum(r.confidence for r in rallies) / len(rallies), 3) if rallies else 0.0

    return RallyOutcomeSummary(
        is_estimated=True,
        total_rallies=len(rallies),
        final_score={"near": scores["near"], "far": scores["far"]},
        uncertain_count=uncertain,
        avg_confidence=avg_conf,
        score_progression=progression,
        winner_stroke_breakdown={
            "near": dict(winner_strokes["near"]),
            "far": dict(winner_strokes["far"]),
        },
        error_breakdown={
            "near": {"net_error": errors["near"]["net_error"], "out_of_bounds": errors["near"]["out_of_bounds"]},
            "far": {"net_error": errors["far"]["net_error"], "out_of_bounds": errors["far"]["out_of_bounds"]},
        },
        stroke_net_contribution=stroke_contrib,
        rallies=rallies,
    )


def infer_rally_outcomes(payload: CVFourModalPayload) -> RallyOutcomeSummary:
    """从四模态 CV 数据推断每回合得失分并执行 BWF 发球规则校验。"""
    matrix = payload.court.homography_matrix
    homography = np.asarray(matrix, dtype=float) if matrix is not None else None
    players = _prepare_poses(payload, homography)
    ball, _ = _prepare_ball(payload, homography)
    strokes = sorted(
        (
            s
            for s in payload.stroke_events
            if s.player_id in ("near", "far") and s.frame_idx < payload.video_meta.total_frames
        ),
        key=lambda s: (s.frame_idx, s.timestamp_sec, s.event_id),
    )
    rallies = split_stroke_rallies(strokes)
    if not rallies:
        return RallyOutcomeSummary()

    ball_indices = sorted(idx for idx, frame in ball.items() if frame.court_xy_norm is not None)
    fps = payload.video_meta.fps
    items: list[RallyOutcomeItem] = []

    for idx, rally in enumerate(rallies):
        first = rally[0]
        last = rally[-1]
        server: Side = first.player_id  # type: ignore[assignment]
        last_hitter: Side = last.player_id  # type: ignore[assignment]

        # 获取发球瞬间球员 x 坐标判断左右发球区
        serve_pose = players[server].get(first.frame_idx)
        serve_x = serve_pose.court_xy_norm[0] if (serve_pose and serve_pose.court_xy_norm) else None
        serve_box = _detect_serve_box(server, serve_x)

        # 查找末拍之后的最后一个有效球落点
        end_frame = last.frame_idx + int(fps * _RALLY_GAP_SECONDS)
        if idx + 1 < len(rallies):
            end_frame = min(end_frame, rallies[idx + 1][0].frame_idx - 1)
        landing_pos = bisect_right(ball_indices, end_frame) - 1
        landing_xy: list[float] | None = None
        if landing_pos >= 0 and ball_indices[landing_pos] > last.frame_idx:
            landing_xy = ball[ball_indices[landing_pos]].court_xy_norm

        winner, reason, conf, note = _classify_landing(last_hitter, landing_xy)
        items.append(
            RallyOutcomeItem(
                rally_index=idx + 1,
                start_sec=round(first.timestamp_sec, 2),
                end_sec=round(last.timestamp_sec, 2),
                shot_count=len(rally),
                server=server,
                server_box=serve_box,
                last_hitter=last_hitter,
                last_stroke_type=last.stroke_type,
                landing_xy_norm=[round(v, 3) for v in landing_xy] if landing_xy else None,
                winner=winner,
                reason=reason,
                confidence=conf,
                validation_notes=[note],
            )
        )

    # ---------- BWF 规则校验 1：下一回合发球方 == 本回合得分方 ----------
    for i in range(len(items) - 1):
        curr = items[i]
        nxt = items[i + 1]
        next_server = nxt.server
        if curr.winner is None:
            curr.winner = next_server
            curr.reason = "winner" if next_server == curr.last_hitter else "out_of_bounds"
            curr.confidence = 0.78
            curr.validation_notes.append(f"规则校验1补全：第{nxt.rally_index}回合由{next_server}发球，反推本分归属{next_server}")
        elif curr.winner == next_server:
            curr.confidence = min(0.98, round(curr.confidence + 0.12, 2))
            curr.validation_notes.append(f"规则校验1通过：与第{nxt.rally_index}回合发球方({next_server})一致")
        else:
            # 落点初判与发球权冲突：若落点置信度不高，则以发球权为准修正
            if curr.confidence < 0.85:
                curr.winner = next_server
                curr.reason = "winner" if next_server == curr.last_hitter else "out_of_bounds"
                curr.confidence = 0.72
                curr.validation_notes.append(
                    f"规则校验1纠偏：落点初判与第{nxt.rally_index}回合发球方({next_server})冲突，已按发球权修正"
                )
            else:
                curr.confidence = max(0.45, round(curr.confidence - 0.25, 2))
                curr.validation_notes.append(
                    f"规则校验1告警：落点判定与第{nxt.rally_index}回合发球方({next_server})不一致，建议人工核对"
                )

    # ---------- BWF 规则校验 2：发球站位左右 == 发球方当前比分奇偶 ----------
    running: dict[Side, int] = {"near": 0, "far": 0}
    for item in items:
        if item.server_box != "unknown":
            expected_box = "right" if running[item.server] % 2 == 0 else "left"
            if item.server_box == expected_box:
                item.confidence = min(0.99, round(item.confidence + 0.04, 2))
                item.validation_notes.append(
                    f"规则校验2通过：发球方({item.server})比分{running[item.server]}为{'偶' if running[item.server] % 2 == 0 else '奇'}数，站位({item.server_box})相符"
                )
            else:
                item.validation_notes.append(
                    f"规则校验2提示：发球方({item.server})推定比分{running[item.server]}应站{expected_box}区，实际检测到{item.server_box}区"
                )
        if item.winner in ("near", "far"):
            running[item.winner] += 1

    return _recompute_aggregates(items)


def apply_manual_corrections(
    summary_data: dict[str, Any],
    corrections: list[dict[str, Any]],
) -> RallyOutcomeSummary:
    """前端人工校正任意回合的得分方或原因后，重新计算整场比分序列与衍生统计。"""
    summary = RallyOutcomeSummary.model_validate(summary_data)
    by_index = {r.rally_index: r for r in summary.rallies}
    for corr in corrections:
        r_idx = int(corr["rally_index"])
        item = by_index.get(r_idx)
        if item is None:
            continue
        if "winner" in corr and corr["winner"] in ("near", "far", None):
            item.winner = corr["winner"]
        if "reason" in corr and corr["reason"] in ("winner", "net_error", "out_of_bounds", "uncertain"):
            item.reason = corr["reason"]
        item.manually_corrected = True
        item.confidence = 1.0
        item.validation_notes.append("已由用户手动校正")
    return _recompute_aggregates(summary.rallies)
