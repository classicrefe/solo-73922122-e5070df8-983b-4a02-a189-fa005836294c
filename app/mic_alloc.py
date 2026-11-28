"""联排排麦核心求解器（纯函数，不依赖数据库/框架，便于单元测试）。

业务模型
========
时间以 15 秒为一格，共 40 格（第 1..40 格）。一段“用麦时间”（slot）由起始格
``start`` 与结束格 ``end`` 给出，**首尾都算在内**（闭区间）。

腰包（pack）
------------
至多 4 个腰包，每个有编号与“当前持包角色” ``holder``；``holder is None``
表示这个包当前空闲、没人拿。一个腰包同一时刻只能给一个人用。包与人是多对一
关系：同一个人可以暂时拿着多个包，但每个包同一时刻只属于一个人。

用麦时段（slot）
----------------
每个时段属于一个角色，角色在该时段全程使用**同一个**腰包。同一角色的时段
互不重叠。角色在不同时段可以继续用同一个包（免交接），也可以换包（换包时
按交接规则处理）。

交接（handoff）
---------------
- 包换人时留**一格**把包直接交给下一位；交接格 ``at`` 既不能在交出方、也不能
  在接收方的任何用麦时段内（“双方当格都不能在用麦”）。
- 交接须在该包**上次用完之后、下次开口之前**：若该包上一段用到 ``b``、下一段
  从 ``c`` 开口，则交接格 ``h`` 满足 ``b < h < c``。
- 空闲包第一次被领用也要占一格交接；但若领用者正是该包当前持有人（原持有人
  接着用），则免交接。
- 音响助理**每一格最多办一次交接**：所有交接的 ``at`` 互不相同。

目标
----
在全部约束下使**交接次数最少**（空闲包领用也计一次交接）。返回每个时段用
哪个包、每次交接在第几格由谁交给谁；排不开返回 ``solvable=False`` 及原因。

算法
----
1. 按开始格升序逐段决定用哪个包（深度优先 + 分支定界）。
2. 每产生一次“包换人”，就得到一个**候选交接格集合**：
   落在 ``(上次用完格, 本次开口格)`` 内，且避开交出方、接收方所有用麦格。
   集合为空则该分支直接剪掉。
3. “每格只能办一次交接”是一个**互异代表元**问题：每个交接事件从自己的候选格
   集合里选一格，且所有事件选的格互不相同。用匈牙利算法（Kuhn）精确判定；
   搜索中途若已排的交接就分不开格，立即剪掉该分支。
4. 用“忽略格子冲突时剩余最少交接数”的 DP 作可采纳下界剪枝，保证最优性。
5. 同一时刻状态（最近用完格、当前持有人）相同的包彼此等价，搜索时去重。

规模上界为“至多 10 段、至多 4 包”，配合上述剪枝，典型输入在毫秒级返回，
随机极端用例实测也在 0.5 秒以内。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

GRID_COUNT = 40
GRID_SECONDS = 15
MAX_PACKS = 4
MAX_SLOTS = 10

_IDLE = -1       # 空闲包，没人拿
_EXTERNAL = -2   # 持包人不是本场任何时段的角色（例如音响助理）


class MicInputError(ValueError):
    """排麦输入非法（包号重复、时段越界/重叠、数量超限等）。"""


@dataclass(frozen=True)
class Pack:
    """一个腰包：编号 + 当前持包角色（None 表示空闲、没人拿）。"""

    pack_id: str
    holder: Optional[str] = None


@dataclass(frozen=True)
class Slot:
    """一段用麦时间：角色 + 闭区间起止格。"""

    role: str
    start: int
    end: int


@dataclass(frozen=True)
class Handoff:
    """一次交接：在第 at 格，把包 pack_id 从 from_role 交给 to_role。

    ``from_role is None`` 表示从空闲包池领用（不是从某个人手里接）。
    """

    pack_id: str
    at: int
    from_role: Optional[str]
    to_role: str


@dataclass
class SlotAssignment:
    slot_index: int                  # 在调用方输入列表中的下标（从 0 开始）
    role: str
    start: int
    end: int
    pack_id: str
    handoff_at: Optional[int] = None  # None 表示免交接（原持有人接着用）
    from_role: Optional[str] = None   # handoff_at 非空时有效；None 表示从空闲包领用


@dataclass
class MicPlan:
    solvable: bool
    reason: Optional[str]
    handoff_count: Optional[int] = None
    assignments: list[SlotAssignment] = field(default_factory=list)
    handoffs: list[Handoff] = field(default_factory=list)
    explored_states: int = 0


# ---------- 校验 ----------

def _mask(start: int, end: int) -> int:
    return ((1 << (end - start + 1)) - 1) << (start - 1)


def _validate(packs: list[Pack], slots: list[Slot]) -> None:
    if not packs:
        raise MicInputError("至少需要录入 1 个腰包")
    if len(packs) > MAX_PACKS:
        raise MicInputError(f"腰包至多 {MAX_PACKS} 个")
    ids = [p.pack_id for p in packs]
    if len(set(ids)) != len(ids):
        raise MicInputError("腰包编号必须唯一")

    if len(slots) > MAX_SLOTS:
        raise MicInputError(f"用麦时段至多 {MAX_SLOTS} 段")

    by_role: dict[str, list[Slot]] = {}
    for s in slots:
        if not 1 <= s.start <= GRID_COUNT or not 1 <= s.end <= GRID_COUNT:
            raise MicInputError(
                f"角色 {s.role} 的时段须落在第 1..{GRID_COUNT} 格内，"
                f"收到 [{s.start},{s.end}]"
            )
        if s.start > s.end:
            raise MicInputError(
                f"角色 {s.role} 的时段起始格 {s.start} 晚于结束格 {s.end}"
            )
        by_role.setdefault(s.role, []).append(s)

    for role, rs in by_role.items():
        rs = sorted(rs, key=lambda x: (x.start, x.end))
        for prev, cur in zip(rs, rs[1:]):
            if cur.start <= prev.end:
                raise MicInputError(
                    f"角色 {role} 的时段 [{prev.start},{prev.end}] 与 "
                    f"[{cur.start},{cur.end}] 重叠"
                )


# ---------- 互异代表元：给每个交接事件分配一个互不相同的格 ----------

def _assign_distinct_cells(options: list[tuple[int, ...]]) -> Optional[list[int]]:
    """options[e] 是事件 e 可用的格子元组；返回每个事件的格，或 None。

    经典二分图匹配（Kuhn）。事件数 <= 10、格子数 <= 40，规模极小。
    """
    match_cell: dict[int, int] = {}  # 格 -> 事件

    def augment(e: int, seen: set[int]) -> bool:
        for c in options[e]:
            if c in seen:
                continue
            seen.add(c)
            other = match_cell.get(c)
            if other is None or augment(other, seen):
                match_cell[c] = e
                return True
        return False

    # 选择少的先匹配，减少回溯
    order = sorted(range(len(options)), key=lambda e: len(options[e]))
    for e in order:
        if not augment(e, set()):
            return None
    result = [0] * len(options)
    for c, e in match_cell.items():
        result[e] = c
    return result


# ---------- 求解 ----------

def _preference(cur: int, r: int, pack_idx: int) -> tuple[int, int]:
    """同分方案的取舍：少扰动现有持包人，优先空闲包。

    交接次数相同的前提下，优先原持有人接着用；其次领空闲包；再其次从
    不在本场时段的持包人（如音响助理）手里接；最后才从本场其他角色手里
    拿包——这样不会白白把别人正拿着的包转走。
    """
    if cur == r:
        return (0, pack_idx)
    if cur == _IDLE:
        return (1, pack_idx)
    if cur == _EXTERNAL:
        return (2, pack_idx)
    return (3, pack_idx)


def allocate(packs: list[Pack], slots: list[Slot]) -> MicPlan:
    """求交接次数最少的排麦方案。

    输入非法（数量超限、包号重复、时段越界/重叠）抛 :class:`MicInputError`；
    输入合法但排不开时返回 ``MicPlan(solvable=False)``。
    """
    _validate(packs, slots)

    if not slots:
        return MicPlan(solvable=True, reason=None, handoff_count=0)

    n_packs = len(packs)
    role_names = sorted({s.role for s in slots})
    role_id = {r: i for i, r in enumerate(role_names)}

    # 每个角色所有用麦格子的并集；用于判断交接格上双方是否在用麦
    role_mask: list[int] = [0] * len(role_names)
    for s in slots:
        role_mask[role_id[s.role]] |= _mask(s.start, s.end)

    # 按开始格排序；同开始格按结束格、角色名、原下标，保证确定性
    ordered = sorted(
        ((i, s) for i, s in enumerate(slots)),
        key=lambda t: (t[1].start, t[1].end, t[1].role, t[0]),
    )
    n = len(ordered)

    init_last = (0,) * n_packs
    init_holder = tuple(
        _IDLE if p.holder is None else role_id.get(p.holder, _EXTERNAL)
        for p in packs
    )

    # ---- 可采纳下界：忽略“格冲突/格是否够用”，只数最少换人次数 ----
    @lru_cache(maxsize=None)
    def lower_bound(i: int, last_end: tuple[int, ...],
                    holder: tuple[int, ...]) -> int:
        if i == n:
            return 0
        slot = ordered[i][1]
        r = role_id[slot.role]
        best = math.inf
        for p in range(n_packs):
            if last_end[p] >= slot.start:
                continue
            cost = 0 if holder[p] == r else 1
            nh = holder[:p] + (r,) + holder[p + 1:]
            nle = last_end[:p] + (slot.end,) + last_end[p + 1:]
            best = min(best, cost + lower_bound(i + 1, nle, nh))
        return int(best) if best != math.inf else math.inf  # type: ignore[return-value]

    explored = 0
    best_count = math.inf
    best_choice: Optional[list[tuple[int, Optional[tuple[int, ...]]]]] = None
    best_events: Optional[list[tuple[int, ...]]] = None

    cur_choice: list[tuple[int, Optional[tuple[int, ...]]]] = [None] * n  # type: ignore[list-item]
    cur_events: list[tuple[int, ...]] = []

    def dfs(i: int, last_end: tuple[int, ...], holder: tuple[int, ...],
            count: int) -> None:
        nonlocal explored, best_count, best_choice, best_events
        explored += 1
        if count >= best_count:
            return
        if count + lower_bound(i, last_end, holder) >= best_count:
            return
        if i == n:
            cells = _assign_distinct_cells(cur_events)
            if cells is None:
                return
            best_count = count
            best_choice = list(cur_choice)
            best_events = list(cur_events)
            return

        slot = ordered[i][1]
        r = role_id[slot.role]
        # 对称去重：当前持有人与最近用完格都相同的包彼此等价，只试一个
        seen_signature: set[tuple[int, int]] = set()

        # 先试“接着用当前包”的选项，尽早拿到低交接数，强化剪枝
        candidates = sorted(range(n_packs),
                            key=lambda p: _preference(holder[p], r, p))
        for p in candidates:
            le = last_end[p]
            if le >= slot.start:
                continue
            cur = holder[p]
            sig = (le, cur)
            if sig in seen_signature:
                continue
            seen_signature.add(sig)

            nle = last_end[:p] + (slot.end,) + last_end[p + 1:]
            if cur == r:
                # 原持有人接着用：免交接
                cur_choice[i] = (p, None)
                dfs(i + 1, nle, holder, count)
                cur_choice[i] = None  # type: ignore[assignment]
                continue

            # 需要交接：候选格在 (le, start) 内，且双方都不能在该格用麦。
            # 由晚到早排列，好让交接尽量贴近本次开口、给前面留出空档。
            block = role_mask[r]
            if cur >= 0:
                block |= role_mask[cur]
            options = tuple(
                c for c in range(slot.start - 1, le, -1)
                if not (block >> (c - 1)) & 1
            )
            if not options:
                continue  # 交接格集合为空，本分支必死

            cur_events.append(options)
            # 已排的交接若连“每格一次”都分不开，后续只增不减，直接剪掉
            if _assign_distinct_cells(cur_events) is None:
                cur_events.pop()
                continue

            nh = holder[:p] + (r,) + holder[p + 1:]
            cur_choice[i] = (p, options)
            dfs(i + 1, nle, nh, count + 1)
            cur_events.pop()
            cur_choice[i] = None  # type: ignore[assignment]

    dfs(0, init_last, init_holder, 0)

    if best_choice is None or best_events is None:
        # 复盘一次，给出尽量具体的无解原因
        reason = _explain_failure(packs, ordered, role_id, role_mask,
                                  n_packs)
        return MicPlan(
            solvable=False,
            reason=reason,
            handoff_count=None,
            explored_states=explored,
        )

    # 给最优方案的交接事件分配具体格子
    cells = _assign_distinct_cells(best_events)
    assert cells is not None  # 该方案在叶子处已验证可行

    assignments: list[SlotAssignment] = []
    handoffs: list[Handoff] = []
    event_i = 0
    for i, (orig_i, slot) in enumerate(ordered):
        p, options = best_choice[i]
        if options is None:
            handoff_at = None
            from_role = None
        else:
            handoff_at = cells[event_i]
            event_i += 1
            # 交出方 = 该包在本段之前一任主人（从初始状态沿回溯推导）
            from_role = _handoff_from_role(packs, ordered, best_choice, i, p)

        assignments.append(SlotAssignment(
            slot_index=orig_i,
            role=slot.role,
            start=slot.start,
            end=slot.end,
            pack_id=packs[p].pack_id,
            handoff_at=handoff_at,
            from_role=from_role,
        ))
        if handoff_at is not None:
            handoffs.append(Handoff(
                pack_id=packs[p].pack_id,
                at=handoff_at,
                from_role=from_role,
                to_role=slot.role,
            ))

    assignments.sort(key=lambda a: a.slot_index)
    handoffs.sort(key=lambda x: (x.at, x.pack_id))

    return MicPlan(
        solvable=True,
        reason=None,
        handoff_count=len(handoffs),
        assignments=assignments,
        handoffs=handoffs,
        explored_states=explored,
    )


def _handoff_from_role(packs: list[Pack], ordered, best_choice, i: int,
                       p: int) -> Optional[str]:
    """回溯第 i 段之前，包 p 上一任主人是谁（None 表示空闲包领用）。"""
    # 从初始持包人出发，向前推进到第 i 段之前
    holder_of_p = packs[p].holder
    for j in range(i):
        pj, _optj = best_choice[j]
        if pj == p:
            holder_of_p = ordered[j][1].role
    return holder_of_p


def _relaxed_solvable(packs, ordered, role_id, role_mask, n_packs) -> bool:
    """忽略“每格只能办一次交接”，判断是否至少能排出包与人。

    若这个宽松问题有解、而完整问题无解，说明卡在交接格冲突上。
    """
    @lru_cache(maxsize=None)
    def go(i: int, last_end: tuple[int, ...],
           holder: tuple[int, ...]) -> bool:
        if i == len(ordered):
            return True
        slot = ordered[i][1]
        r = role_id[slot.role]
        for p in range(n_packs):
            if last_end[p] >= slot.start:
                continue
            cur = holder[p]
            nle = last_end[:p] + (slot.end,) + last_end[p + 1:]
            if cur == r:
                if go(i + 1, nle, holder):
                    return True
                continue
            block = role_mask[r]
            if cur >= 0:
                block |= role_mask[cur]
            if not any(not (block >> (c - 1)) & 1
                       for c in range(1, slot.start)):
                continue
            nh = holder[:p] + (r,) + holder[p + 1:]
            if go(i + 1, nle, nh):
                return True
        return False

    return go(0, (0,) * n_packs,
              tuple(_IDLE if p.holder is None
                    else role_id.get(p.holder, _EXTERNAL) for p in packs))


def _explain_failure(packs, ordered, role_id, role_mask, n_packs) -> str:
    """对无解情况给出较具体的原因。"""
    # 1) 某一段自身就找不到可用包或交接格 -> 指出这一段
    for orig_i, slot in ordered:
        r = role_id[slot.role]
        any_pack_available = False
        for p in range(n_packs):
            if packs[p].holder == slot.role:
                any_pack_available = True
                break
            block = role_mask[r]
            if packs[p].holder is not None and packs[p].holder in role_id:
                block |= role_mask[role_id[packs[p].holder]]
            if any(not (block >> (c - 1)) & 1 for c in range(1, slot.start)):
                any_pack_available = True
                break
        if not any_pack_available:
            return (
                f"排不开：第 {orig_i + 1} 段（{slot.role} "
                f"[{slot.start},{slot.end}]）开始前找不到任何可用腰包或交接格"
            )

    # 2) 放宽“每格一次交接”后有解 -> 说明是交接撞格
    if _relaxed_solvable(packs, ordered, role_id, role_mask, n_packs):
        return (
            "排不开：交接会撞在同一格。音响助理每格只能办一次交接，"
            "而多处换人都只能落在同一格；请错开开口格、增加空闲腰包，"
            "或先把这些包发到演员手上再开场"
        )
    return (
        "排不开：腰包与交接格无法同时满足（交接须在上次用完之后、"
        "下次开口之前，且双方当格都不能在用麦）"
    )


# ---------- 方案自检（供测试/接口复核用） ----------

def check_plan(packs: list[Pack], slots: list[Slot],
               plan: MicPlan) -> list[str]:
    """独立复核一套排麦方案，返回违反的规则列表（空列表表示全部合规）。

    与 :func:`allocate` 走不同代码路径，用于测试与现场排障。
    """
    errors: list[str] = []
    if not plan.solvable:
        return errors
    if len(plan.assignments) != len(slots):
        errors.append("安排条数与用麦时段数不一致")
        return errors

    pack_by_id = {p.pack_id: p for p in packs}
    role_mask: dict[str, int] = {}
    for s in slots:
        role_mask[s.role] = role_mask.get(s.role, 0) | _mask(s.start, s.end)

    # 每个包的连续占用（按开始格排序）
    uses: dict[str, list[SlotAssignment]] = {p.pack_id: [] for p in packs}
    seen_slots: set[int] = set()
    for a in plan.assignments:
        if a.pack_id not in pack_by_id:
            errors.append(f"时段 {a.slot_index} 使用了不存在的腰包 {a.pack_id}")
            continue
        if a.slot_index in seen_slots:
            errors.append(f"时段下标 {a.slot_index} 重复出现")
        seen_slots.add(a.slot_index)
        if not 1 <= a.start <= a.end <= GRID_COUNT:
            errors.append(f"时段 {a.slot_index} 越界")
        uses[a.pack_id].append(a)

    if len(seen_slots) != len(slots):
        errors.append("并非所有时段都被安排")

    handoff_cells: list[int] = []
    for pack in packs:
        seq = sorted(uses.get(pack.pack_id, []), key=lambda a: a.start)
        prev_holder = pack.holder
        prev_end = 0
        for a in seq:
            if a.start <= prev_end:
                errors.append(
                    f"腰包 {pack.pack_id} 在 [{prev_end}] 后仍被占用，"
                    f"却又排给了 [{a.start},{a.end}]"
                )
            needs_handoff = prev_holder != a.role
            if needs_handoff:
                if a.handoff_at is None:
                    errors.append(
                        f"腰包 {pack.pack_id} 从 {prev_holder} 换给 "
                        f"{a.role} 却未安排交接"
                    )
                else:
                    h = a.handoff_at
                    handoff_cells.append(h)
                    if not prev_end < h < a.start:
                        errors.append(
                            f"腰包 {pack.pack_id} 的交接格 {h} 不在 "
                            f"({prev_end},{a.start}) 内"
                        )
                    for party in (prev_holder, a.role):
                        if party and party in role_mask and (
                                role_mask[party] >> (h - 1)) & 1:
                            errors.append(
                                f"腰包 {pack.pack_id} 在第 {h} 格交接，"
                                f"但 {party} 当时在用麦"
                            )
                    if a.from_role != prev_holder:
                        errors.append(
                            f"腰包 {pack.pack_id} 的交接交出方应为 "
                            f"{prev_holder}，实为 {a.from_role}"
                        )
            elif a.handoff_at is not None:
                errors.append(
                    f"腰包 {pack.pack_id} 由 {a.role} 接着用，不应再交接"
                )
            prev_holder = a.role
            prev_end = max(prev_end, a.end)

    if len(handoff_cells) != len(set(handoff_cells)):
        errors.append("有多个交接排在同一格（音响助理每格只能办一次）")
    if plan.handoff_count != len(plan.handoffs):
        errors.append("交接次数与交接记录条数不一致")
    if sorted(h.at for h in plan.handoffs) != sorted(handoff_cells):
        errors.append("handoffs 列表与各段 handoff_at 不一致")

    return errors
