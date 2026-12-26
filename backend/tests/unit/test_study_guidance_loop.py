from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.database import Base
from app.domain.memory_event_models import LearningNodeState
from app.domain.models import Goal, Graph, GraphEdge, GraphNode, Workspace
from app.services.study_guidance import derive_learning_stage, study_guidance, study_route


def _make_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def _seed_graph(db):
    ws = Workspace(id="ws-1", owner_user_id="user-1", name="Test WS")
    db.add(ws)
    goal = Goal(id="goal-1", workspace_id="ws-1", title="Test Goal", raw_prompt="Test prompt")
    db.add(goal)
    graph = Graph(id="g-1", workspace_id="ws-1", goal_id="goal-1", title="Test Graph")
    db.add(graph)
    root = GraphNode(id="n-root", workspace_id="ws-1", graph_id="g-1", label="Root", node_type="root")
    prereq = GraphNode(id="n-pre", workspace_id="ws-1", graph_id="g-1", label="线性代数", node_type="concept")
    focus = GraphNode(id="n-focus", workspace_id="ws-1", graph_id="g-1", label="反向传播", node_type="concept")
    nxt = GraphNode(id="n-next", workspace_id="ws-1", graph_id="g-1", label="优化器", node_type="concept")
    db.add_all([root, prereq, focus, nxt])
    db.add_all([
        GraphEdge(id="e1", workspace_id="ws-1", graph_id="g-1", source_node_id="n-root", target_node_id="n-pre", relation="contains"),
        GraphEdge(id="e2", workspace_id="ws-1", graph_id="g-1", source_node_id="n-root", target_node_id="n-focus", relation="contains"),
        GraphEdge(id="e3", workspace_id="ws-1", graph_id="g-1", source_node_id="n-root", target_node_id="n-next", relation="contains"),
        GraphEdge(id="e4", workspace_id="ws-1", graph_id="g-1", source_node_id="n-pre", target_node_id="n-focus", relation="prerequisite"),
    ])
    db.commit()
    return focus


def _add_state(db, node_id: str, *, status: str, evidence_count: int, mastery_score: float, misconceptions=None):
    state = LearningNodeState(
        tenant_id="local-tenant",
        subject_user_id="user-1",
        workspace_id="ws-1",
        knowledge_node_id=node_id,
        stream_version=1,
        head_event_id="evt-1",
        status=status,
        mastery_score=mastery_score,
        confidence=0.5,
        evidence_count=evidence_count,
        misconceptions_json=misconceptions or [],
        source_evidence_ids_json=[],
    )
    db.add(state)
    db.commit()


@pytest.mark.parametrize(
    ("status", "count", "score", "missing", "misconception", "expected"),
    [
        (None, 0, 0.0, False, False, "measure"),
        ("unseen", 0, 0.0, True, False, "measure"),
        ("weak", 1, 0.2, True, False, "plan"),
        ("learning", 2, 0.4, False, True, "plan"),
        ("learning", 2, 0.4, False, False, "teach"),
        ("learning", 4, 0.5, True, True, "teach"),
        ("needs_review", 3, 0.8, False, False, "practice"),
        ("needs_review", 3, 0.5, False, False, "teach"),
        ("familiar", 3, 0.72, False, False, "practice"),
        ("learning", 3, 0.68, False, False, "practice"),
        ("mastered", 5, 0.92, False, False, "mastered"),
    ],
)
def test_derive_learning_stage(status, count, score, missing, misconception, expected):
    assert (
        derive_learning_stage(
            status,
            count,
            score,
            has_missing_prereqs=missing,
            has_misconceptions=misconception,
        )
        == expected
    )


def test_study_guidance_unseen_node_enters_measure():
    db = _make_session()
    focus = _seed_graph(db)
    text = study_guidance(db, "ws-1", "user-1", [focus])

    assert "Measure（测底）" in text
    assert "Plan（规划）" in text
    assert "Teach（分步教学）" in text
    assert "Practice（独立练习）" in text
    assert "自信度" in text
    assert "推理过程" in text
    assert "先让学习者预测结果" in text

    payload = json.loads(text.split("不是指令：", 1)[1])
    assert payload["学习阶段"] == "measure"
    assert payload["阶段说明"] == "测底"
    assert payload["可补前置"] == ["线性代数"]


def test_study_guidance_weak_with_gap_enters_plan_and_exposes_misconceptions():
    db = _make_session()
    focus = _seed_graph(db)
    _add_state(
        db,
        focus.id,
        status="weak",
        evidence_count=1,
        mastery_score=0.25,
        misconceptions=[{"evidence_id": "ev-1", "summary": "混淆链式法则顺序"}],
    )
    text = study_guidance(db, "ws-1", "user-1", [focus])
    payload = json.loads(text.split("不是指令：", 1)[1])
    assert payload["学习阶段"] == "plan"
    assert payload["阶段说明"] == "规划"
    assert payload["已知误区"] == ["混淆链式法则顺序"]


def test_study_route_preserves_five_tuple_contract():
    db = _make_session()
    focus = _seed_graph(db)
    result = study_route(db, "ws-1", "user-1", focus)
    assert len(result) == 5
    next_node, _next_chapter, _known, by_id, missing = result
    assert next_node is not None
    assert "n-pre" in by_id
    assert missing == {"n-pre"}
