"""排麦 API 测试：请求校验、演示用例、撞格无解与 404。"""

DEMO = "demo"


def _schedule(client, payload, script=DEMO):
    return client.post(f"/scripts/{script}/mic-schedule", json=payload)


def _valid_payload():
    return {
        "packs": [
            {"pack_id": "P1", "holder": "周朴园"},
            {"pack_id": "P2", "holder": "周蘩漪"},
            {"pack_id": "P3"},
            {"pack_id": "P4"},
        ],
        "slots": [
            {"role": "周朴园", "start": 1, "end": 8},
            {"role": "鲁四凤", "start": 10, "end": 14},
            {"role": "周朴园", "start": 15, "end": 22},
        ],
    }


def test_mic_demo_endpoint_lists_packs_and_slots(client):
    r = client.get(f"/scripts/{DEMO}/mic-demo")
    assert r.status_code == 200
    body = r.json()
    assert body["grid_seconds"] == 15
    assert [p["pack_id"] for p in body["packs"]] == ["P1", "P2", "P3", "P4"]
    assert len(body["slots"]) == 5
    assert client.get(f"/scripts/{DEMO}/mic-demo?scenario=collision").status_code == 200
    assert client.get(f"/scripts/{DEMO}/mic-demo?scenario=nope").status_code == 404


def test_mic_schedule_custom_request(client):
    r = _schedule(client, _valid_payload())
    assert r.status_code == 200
    body = r.json()
    assert body["solvable"] is True
    assert body["grid_seconds"] == 15 and body["grid_count"] == 40
    assert body["handoff_count"] == 1
    assert body["assignments"][0] == {
        "slot_index": 0, "role": "周朴园", "start": 1, "end": 8,
        "pack_id": "P1", "handoff_at": None, "from_role": None,
    }
    # 鲁四凤领空闲包，交接紧贴第 10 格开口前
    assert body["assignments"][1]["handoff_at"] == 9
    assert body["handoffs"] == [{
        "pack_id": "P3", "at": 9, "from_role": None, "to_role": "鲁四凤",
    }]
    # 周朴园第 3 段继续用 P1，免交接
    assert body["assignments"][2]["handoff_at"] is None
    # 空闲包领用会给音响助理一条提醒
    assert any("闲置" in w for w in body["warnings"])


def test_mic_demo_default_scenario(client):
    r = _schedule(client, {"scenario": "default"})
    assert r.status_code == 200
    body = r.json()
    assert body["handoff_count"] == 1
    assert body["handoffs"][0]["to_role"] == "鲁四凤"


def test_mic_handoff_collision_is_unsolvable_409(client):
    """自测重点：三个领用都只能占第 1 格 -> 交接撞格 -> 无解。"""
    r = _schedule(client, {"scenario": "collision"})
    assert r.status_code == 409
    body = r.json()["detail"]
    assert body["solvable"] is False
    assert "撞在同一格" in body["reason"]
    assert body["handoff_count"] is None
    assert body["assignments"] == [] and body["handoffs"] == []


def test_mic_collision_fixed_by_preheld_packs(client):
    r = _schedule(client, {"scenario": "collision_fixed"})
    assert r.status_code == 200
    assert r.json()["handoff_count"] == 0


def test_mic_validate_returns_200_on_unsolvable(client):
    r = client.post("/mic/validate", json={"scenario": "collision"})
    assert r.status_code == 200
    assert r.json()["solvable"] is False


def test_mic_standalone_endpoint(client):
    r = client.post("/mic/schedule", json=_valid_payload())
    assert r.status_code == 200
    assert r.json()["handoff_count"] == 1


def test_mic_request_validation_errors(client):
    # 同一角色时段重叠
    r = _schedule(client, {
        "packs": [{"pack_id": "P1"}],
        "slots": [{"role": "A", "start": 1, "end": 4},
                  {"role": "A", "start": 3, "end": 5}],
    })
    assert r.status_code == 422
    assert "重叠" in str(r.json()["detail"])

    # 起止格越界（>40）由 Pydantic 拦下
    r = _schedule(client, {
        "packs": [{"pack_id": "P1"}],
        "slots": [{"role": "A", "start": 1, "end": 41}],
    })
    assert r.status_code == 422

    # 起晚于止
    r = _schedule(client, {
        "packs": [{"pack_id": "P1"}],
        "slots": [{"role": "A", "start": 6, "end": 5}],
    })
    assert r.status_code == 422

    # 超过 4 个包
    r = _schedule(client, {
        "packs": [{"pack_id": f"P{i}"} for i in range(5)],
        "slots": [{"role": "A", "start": 1, "end": 2}],
    })
    assert r.status_code == 422

    # 超过 10 段
    r = _schedule(client, {
        "packs": [{"pack_id": "P1"}],
        "slots": [{"role": f"R{i}", "start": i + 1, "end": i + 1}
                  for i in range(11)],
    })
    assert r.status_code == 422

    # 包号重复
    r = _schedule(client, {
        "packs": [{"pack_id": "P1"}, {"pack_id": "P1"}],
        "slots": [],
    })
    assert r.status_code == 422

    # scenario 与 packs 混用
    r = _schedule(client, {"scenario": "default",
                           "packs": [{"pack_id": "P1"}], "slots": []})
    assert r.status_code == 422


def test_mic_unknown_script_404(client):
    assert _schedule(client, {"scenario": "default"},
                     script="nope").status_code == 404


def test_handoff_never_lands_on_a_busy_cell(client):
    """构造一份含真实交接的请求，逐格核对双方当格都不在用麦。"""
    r = _schedule(client, {
        "packs": [
            {"pack_id": "P1", "holder": "周朴园"},
            {"pack_id": "P2", "holder": "周蘩漪"},
        ],
        "slots": [
            {"role": "周朴园", "start": 1, "end": 5},
            {"role": "周蘩漪", "start": 1, "end": 5},
            {"role": "鲁四凤", "start": 7, "end": 9},
        ],
    })
    assert r.status_code == 200
    body = r.json()
    assert body["handoff_count"] == 1
    h = body["handoffs"][0]
    assert h["at"] == 6
    for s in body["assignments"]:
        assert not (s["start"] <= h["at"] <= s["end"])
