"""排麦求解器单元测试：交接规则、撞格、最优性与输入校验。"""

import itertools
import random

import pytest

from app.mic_alloc import (
    MicInputError,
    Pack,
    Slot,
    _assign_distinct_cells,
    _mask,
    allocate,
    check_plan,
)


def _plan(packs, slots):
    return allocate(packs, slots)


# ---------- 基本规则 ----------

def test_original_holder_keeps_pack_without_handoff():
    r = _plan([Pack("P1", "A")], [Slot("A", 1, 4), Slot("A", 7, 9)])
    assert r.solvable and r.handoff_count == 0
    assert all(a.handoff_at is None for a in r.assignments)


def test_idle_pack_pickup_costs_one_handoff():
    r = _plan([Pack("P1", None)], [Slot("A", 5, 6)])
    assert r.solvable and r.handoff_count == 1
    assert r.handoffs[0].at == 4          # 紧贴开口前一格
    assert r.handoffs[0].from_role is None  # 从空闲包池领用
    assert r.handoffs[0].to_role == "A"


def test_pickup_at_first_grid_is_impossible():
    # 第 1 格开口前没有格子可以办交接
    r = _plan([Pack("P1", None)], [Slot("A", 1, 3)])
    assert not r.solvable
    assert "排不开" in r.reason


def test_handoff_must_be_strictly_between_uses():
    # A 用到第 5 格，B 从第 6 格开口：中间没有整格可交接
    r = _plan([Pack("P1", "A")], [Slot("A", 1, 5), Slot("B", 6, 8)])
    assert not r.solvable


def test_handoff_happens_in_gap_between_uses():
    r = _plan([Pack("P1", "A")],
              [Slot("A", 1, 4), Slot("B", 7, 8)])
    assert r.solvable and r.handoff_count == 1
    assert r.handoffs[0].at == 6
    assert r.handoffs[0].from_role == "A"


def test_handoff_cell_must_be_idle_for_both_parties():
    # A 先用 P1 [1,4]，第 6..9 格又说一段（用另一只手上的 P2）；B 从第 10 格开口。
    # P1 交出去时，第 6..9 格 A 都在用麦，最晚只能在第 5 格交接。
    packs = [Pack("P1", "A"), Pack("P2", "A")]
    slots = [Slot("A", 1, 4), Slot("A", 6, 9), Slot("B", 10, 12)]
    r = _plan(packs, slots)
    assert r.solvable and r.handoff_count == 1
    assert r.handoffs[0].at == 5
    assert check_plan(packs, slots, r) == []


def test_check_plan_rejects_handoff_while_receiver_is_talking():
    # 人工构造一套“接收方当格正在用麦”的方案，独立复核必须报错。
    packs = [Pack("P1", "甲"), Pack("P3", "乙")]
    slots = [Slot("甲", 1, 4), Slot("乙", 5, 5), Slot("乙", 7, 8)]
    from app.mic_alloc import Handoff, MicPlan, SlotAssignment
    bad = MicPlan(
        solvable=True, reason=None, handoff_count=1,
        assignments=[
            SlotAssignment(0, "甲", 1, 4, "P1"),
            SlotAssignment(1, "乙", 5, 5, "P3"),
            SlotAssignment(2, "乙", 7, 8, "P1", handoff_at=5,
                           from_role="甲"),
        ],
        handoffs=[Handoff("P1", 5, "甲", "乙")],
    )
    errors = check_plan(packs, slots, bad)
    assert any("乙 当时在用麦" in e for e in errors)


def test_one_handoff_per_grid_cell():
    # 两个包都在第 3 格用完，两个接收方都从第 5 格开口：
    # (3,5) 里只有第 4 格，两个交接抢同一格 -> 无解
    packs = [Pack("P1", "A"), Pack("P2", "B")]
    slots = [Slot("A", 1, 3), Slot("B", 1, 3),
             Slot("C", 5, 6), Slot("D", 5, 6)]
    r = _plan(packs, slots)
    assert not r.solvable


def test_collision_resolved_by_extra_idle_pack():
    packs = [Pack("P1", "A"), Pack("P2", "B"), Pack("P3", None)]
    slots = [Slot("A", 1, 3), Slot("B", 1, 3),
             Slot("C", 5, 6), Slot("D", 5, 6)]
    r = _plan(packs, slots)
    assert r.solvable and r.handoff_count == 2
    cells = [h.at for h in r.handoffs]
    assert len(cells) == len(set(cells))
    # P1/P2 都在第 3 格用完，唯一交接窗口是第 4 格；空闲包 P3 须在别的格领用
    assert 4 in cells
    assert check_plan(packs, slots, r) == []


def test_pickup_collision_at_same_cell_is_unsolvable():
    # 三个角色都在第 2 格开口，三个包都空闲：每个领用都只能占第 1 格
    r = _plan(
        [Pack("P1", None), Pack("P2", None), Pack("P3", None),
         Pack("P4", None)],
        [Slot("A", 2, 3), Slot("B", 2, 3), Slot("C", 2, 3)],
    )
    assert not r.solvable


def test_preheld_packs_avoid_collision():
    r = _plan(
        [Pack("P1", "A"), Pack("P2", "B"), Pack("P3", "C")],
        [Slot("A", 2, 3), Slot("B", 2, 3), Slot("C", 2, 3)],
    )
    assert r.solvable and r.handoff_count == 0


# ---------- 最优性 ----------

def test_prefers_free_pickup_over_swapping_pack():
    # P1 在 A 手上；B 插一段。若把 P1 给 B，A 之后得再领 P2，共 2 次交接；
    # 直接给 B 领空闲的 P2 只有 1 次交接。
    r = _plan([Pack("P1", "A"), Pack("P2", None)],
              [Slot("A", 1, 4), Slot("B", 5, 6), Slot("A", 7, 8)])
    assert r.handoff_count == 1
    assert [a.pack_id for a in r.assignments] == ["P1", "P2", "P1"]


def test_continues_role_as_long_as_possible():
    # A 多段用麦且一直持有 P1，不应产生交接；B 用 P2 也免交接
    r = _plan(
        [Pack("P1", "A"), Pack("P2", "B")],
        [Slot("A", 1, 2), Slot("A", 5, 6), Slot("A", 9, 10),
         Slot("B", 3, 4), Slot("B", 7, 8)],
    )
    assert r.solvable and r.handoff_count == 0


def test_every_plan_passes_independent_check():
    """随机用例下，求解器给出的每套可行方案都通过独立复核。"""
    rng = random.Random(424242)
    roles = ["甲", "乙", "丙", "丁"]
    checked = 0
    for _ in range(300):
        packs = [Pack(f"P{k}", rng.choice([None, "甲", "乙", "丙", "丁", "X"]))
                 for k in range(rng.randint(1, 4))]
        slots = []
        for _ in range(rng.randint(0, 8)):
            role = rng.choice(roles)
            start = rng.randint(1, 30)
            end = rng.randint(start, min(40, start + 6))
            if any(s.role == role and not (end < s.start or start > s.end)
                   for s in slots):
                continue
            slots.append(Slot(role, start, end))
        r = _plan(packs, slots)
        if r.solvable:
            checked += 1
            assert check_plan(packs, slots, r) == [], (packs, slots, r)
    assert checked > 50  # 确保确实覆盖到大量可行方案


def test_branch_and_bound_matches_brute_force():
    """随机小规模对拍：结果交接数必须与穷举一致。"""

    def brute(packs, slots):
        n = len(slots)
        order = sorted(range(n), key=lambda i: (slots[i].start,
                                                slots[i].end, slots[i].role, i))
        role_mask = {}
        for s in slots:
            role_mask[s.role] = role_mask.get(s.role, 0) | _mask(s.start, s.end)
        best = None
        for combo in itertools.product(range(len(packs)), repeat=n):
            last = [0] * len(packs)
            holder = [p.holder for p in packs]
            events = []
            ok = True
            for j, i in enumerate(order):
                s = slots[i]
                p = combo[j]
                if last[p] >= s.start:
                    ok = False
                    break
                if holder[p] != s.role:
                    block = role_mask.get(s.role, 0)
                    if holder[p] in role_mask:
                        block |= role_mask[holder[p]]
                    opts = tuple(c for c in range(s.start - 1, last[p], -1)
                                 if not (block >> (c - 1)) & 1)
                    if not opts:
                        ok = False
                        break
                    events.append(opts)
                last[p] = s.end
                holder[p] = s.role
            if not ok:
                continue
            if _assign_distinct_cells(events) is None:
                continue
            best = len(events) if best is None else min(best, len(events))
        return best

    rng = random.Random(20261128)
    roles = ["甲", "乙", "丙", "丁"]
    for _ in range(150):
        packs = [Pack(f"P{k}", rng.choice([None, "甲", "乙", "丙", "丁", "X"]))
                 for k in range(rng.randint(1, 3))]
        slots = []
        for _ in range(rng.randint(0, 5)):
            role = rng.choice(roles)
            start = rng.randint(1, 10)
            end = rng.randint(start, min(12, start + 4))
            if any(s.role == role and not (end < s.start or start > s.end)
                   for s in slots):
                continue
            slots.append(Slot(role, start, end))
        got = _plan(packs, slots)
        expect = brute(packs, slots)
        assert (got.handoff_count if got.solvable else None) == expect, (
            packs, slots, got, expect)


# ---------- 输入校验 ----------

@pytest.mark.parametrize("packs,slots", [
    ([], [Slot("A", 1, 2)]),
    ([Pack("P%d" % i) for i in range(5)], [Slot("A", 1, 2)]),
    ([Pack("P1"), Pack("P1")], [Slot("A", 1, 2)]),
    ([Pack("P1")], [Slot("A", 0, 2)]),
    ([Pack("P1")], [Slot("A", 39, 41)]),
    ([Pack("P1")], [Slot("A", 5, 4)]),
    ([Pack("P1")], [Slot("A", 1, 4), Slot("A", 3, 6)]),
    ([Pack("P1")], [Slot(f"R{i}", 1, 40) for i in range(11)]),
])
def test_invalid_inputs(packs, slots):
    with pytest.raises(MicInputError):
        allocate(packs, slots)


def test_max_limits_are_inclusive():
    # 4 个包、10 段（不同角色、彼此错开）应当可以正常排
    packs = [Pack(f"P{i}", None) for i in range(4)]
    slots = [Slot(f"R{i}", 2 + i * 3, 3 + i * 3) for i in range(10)]
    r = allocate(packs, slots)
    assert r.solvable
    assert len(r.assignments) == 10
    assert check_plan(packs, slots, r) == []
    # 第 11 段超限
    with pytest.raises(MicInputError, match="至多 10 段"):
        allocate(packs, slots + [Slot("R10", 32, 33)])
    # 第 5 个包超限
    with pytest.raises(MicInputError, match="至多 4 个"):
        allocate(packs + [Pack("P5")], slots[:1])


def test_empty_slots_is_trivially_solvable():
    r = _plan([Pack("P1", "A")], [])
    assert r.solvable and r.handoff_count == 0
