"""Pydantic 请求/响应模式，字段说明同时渲染到 /docs。"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator


# ---------- 请求 ----------

class LineIn(BaseModel):
    line_no: int = Field(..., ge=1, description="台本编号，从 1 开始，同一台本内唯一")
    role: str = Field(..., min_length=1, description="角色名")
    text: str = Field(..., min_length=1, description="台词原文，听记须与之完全一致")


class ScriptCreate(BaseModel):
    id: str = Field(..., min_length=1, description="台本 ID，如 demo")
    title: str = Field(..., min_length=1, description="剧名/台本名")
    max_gap: int = Field(
        2, ge=0,
        description="两次听记之间最多允许漏掉几句（0 表示必须句句相连）",
    )
    lines: list[LineIn] = Field(..., min_length=1, description="有序台本台词")


class MaxGapPatch(BaseModel):
    max_gap: int = Field(..., ge=0, description="新的最大漏句数")


class HeardCreate(BaseModel):
    role: str = Field(..., min_length=1, description="听记角色")
    text: str = Field(..., min_length=1, description="听记原文（须与台本某句完全一致）")


class HeardUpdate(BaseModel):
    role: Optional[str] = Field(None, min_length=1, description="改正后的角色；留空不改")
    text: Optional[str] = Field(None, min_length=1, description="改正后的原文；留空不改")


class PinRequest(BaseModel):
    line_no: int = Field(..., ge=1, description="回听确认该听记对应的台本编号")


class QueryRequest(BaseModel):
    """查询时继续试记台词：extra 只参与本次计算，不会写入 SQLite。"""

    extra: list[HeardCreate] = Field(
        default_factory=list,
        description="本次查询临时追加的听记，按顺序接在已提交听记之后；不落库",
    )


# ---------- 响应 ----------

class LineOut(BaseModel):
    line_no: int
    role: str
    text: str


class HeardOut(BaseModel):
    seq: int
    role: str
    text: str
    pinned_line_no: Optional[int] = None


class CandidateOut(BaseModel):
    line_no: int = Field(..., description="整串听记可能停在的台本编号")
    role: str
    text: str
    is_last_line: bool = Field(..., description="该编号是否已是末句")
    next_line_no: Optional[int] = Field(None, description="紧接的一句编号；末句为 null")
    next_role: Optional[str] = None
    next_text: Optional[str] = None
    prompt: str = Field(..., description="提词内容；末句返回“已到末句”")


class QueryResultOut(BaseModel):
    script_id: str
    max_gap: int
    heard_count: int
    solvable: bool = Field(..., description="整串听记是否仍有合法落点")
    reason: Optional[str] = Field(None, description="无解时的原因说明")
    reachable_line_nos: dict[str, list[int]] = Field(
        default_factory=dict,
        description="每条听记序号（字符串键）当前可能对应的台本编号列表",
    )
    candidates: list[CandidateOut] = Field(
        default_factory=list,
        description="所有可能落点及其紧接提词；无听记或无解时为空",
    )
    heard: list[HeardOut] = Field(default_factory=list, description="当前已提交听记")
    transient_extra_count: int = Field(
        0, description="本次查询临时追加、未入库的听记条数"
    )


class ScriptOut(BaseModel):
    id: str
    title: str
    max_gap: int
    line_count: int
    heard_count: int


# ---------- 排麦（无线腰包交接） ----------

class PackIn(BaseModel):
    pack_id: str = Field(
        ..., min_length=1, max_length=64,
        description="腰包编号，如 P1；至多 4 个且不可重复",
    )
    holder: Optional[str] = Field(
        None, max_length=128,
        description="当前持包角色；留空表示该包空闲、尚无人拿（也可填空闲角色名）",
    )


class MicSlotIn(BaseModel):
    role: str = Field(..., min_length=1, max_length=128, description="用麦角色")
    start: int = Field(
        ..., ge=1, le=40,
        description="起始格（15 秒一格，1..40），首尾都算在内",
    )
    end: int = Field(
        ..., ge=1, le=40,
        description="结束格（含），须不早于起始格",
    )

    @model_validator(mode="after")
    def _check_range(self) -> "MicSlotIn":
        if self.end < self.start:
            raise ValueError("end 不得早于 start（起止格首尾都算在内）")
        return self


class MicScheduleRequest(BaseModel):
    """排麦请求：可直接给 packs/slots，也可用 scenario 跑内置演示。"""

    scenario: Optional[str] = Field(
        None,
        description="内置演示用例（default / collision / collision_fixed）；"
                    "给出时忽略 packs 与 slots",
    )
    packs: Optional[list[PackIn]] = Field(
        None, max_length=4,
        description="至多 4 个腰包；空闲包也可以填进来供调度",
    )
    slots: Optional[list[MicSlotIn]] = Field(
        None, max_length=10,
        description="接下来至多 10 段台本角色用麦时间；同一角色的时段不得重叠",
    )

    @model_validator(mode="after")
    def _check(self) -> "MicScheduleRequest":
        if self.scenario is not None:
            if self.packs is not None or self.slots is not None:
                raise ValueError("使用 scenario 时不要再传 packs / slots")
            return self
        if not self.packs:
            raise ValueError("至少需要录入 1 个腰包")
        if self.slots is None:
            raise ValueError("slots 必填（可为空数组表示暂无用麦安排）")
        ids = [p.pack_id for p in self.packs]
        if len(set(ids)) != len(ids):
            raise ValueError("腰包编号必须唯一")
        return self


class HandoffOut(BaseModel):
    pack_id: str = Field(..., description="交接的腰包编号")
    at: int = Field(..., description="交接所在格（1..40）")
    from_role: Optional[str] = Field(
        None, description="交出方角色；null 表示该包原为空闲、由音响助理直接发给对方"
    )
    to_role: str = Field(..., description="接收方角色")


class SlotAssignmentOut(BaseModel):
    slot_index: int = Field(..., description="对应请求 slots 中的下标（从 0 开始）")
    role: str
    start: int
    end: int
    pack_id: str = Field(..., description="本段全程使用的腰包")
    handoff_at: Optional[int] = Field(
        None, description="本段开始前的交接格；null 表示原持有人接着用、免交接"
    )
    from_role: Optional[str] = Field(
        None, description="交接交出方；null 表示为空闲包领用或免交接"
    )


class MicScheduleOut(BaseModel):
    solvable: bool = Field(..., description="是否排得开")
    reason: Optional[str] = Field(None, description="无解时的原因")
    grid_seconds: int = Field(15, description="每格秒数")
    grid_count: int = Field(40, description="总格数")
    handoff_count: Optional[int] = Field(
        None, description="本方案交接次数（含空闲包领用）；无解时为 null"
    )
    assignments: list[SlotAssignmentOut] = Field(
        default_factory=list, description="各段用哪个包（按请求顺序）"
    )
    handoffs: list[HandoffOut] = Field(
        default_factory=list, description="每格由谁把哪个包交给谁（按格排序）"
    )
    warnings: list[str] = Field(
        default_factory=list, description="给音响助理的注意事项（如空闲包领用）"
    )
    explored_states: int = Field(
        0, description="求解器探索的状态数，便于排障（不影响结果）"
    )


class MicDemoSlotOut(BaseModel):
    role: str
    start: int
    end: int
    note: str = Field("", description="该段在演示里的说明")


class MicDemoOut(BaseModel):
    title: str
    grid_seconds: int
    packs: list[PackIn]
    slots: list[MicDemoSlotOut]
