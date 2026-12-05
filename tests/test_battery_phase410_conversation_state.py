"""Phase 4.10 Conversation State Lifecycle, Concurrency, Expiration & Persistence Tests."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from src.agent.conversation_state import (
    CONVERSATION_ID_RE,
    ConversationClosedError,
    ConversationConflictError,
    ConversationExpiredError,
    ConversationLimitError,
    ConversationNotFoundOrAccessError,
    ConversationStateError,
    ConversationStateManager,
    InMemoryConversationStateStore,
    InvalidConversationTransitionError,
    SQLiteConversationStateStore,
)


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_state_lifecycle_create_clarify_resolve_and_terminal_locks(tmp_path, store_kind):
    store = (
        InMemoryConversationStateStore()
        if store_kind == "memory"
        else SQLiteConversationStateStore(tmp_path / "conv.db")
    )
    mgr = ConversationStateManager(store=store, ttl_seconds=600, max_messages=6)

    created = mgr.create_conversation(
        original_customer_message="My Apple device battery is draining fast.",
        owner_id="cust-alpha",
        original_intent="battery_charging",
        original_sub_intent="battery_drain",
    )
    cid = created["conversation_id"]
    assert CONVERSATION_ID_RE.match(cid)
    assert created["status"] == "active"
    assert created["version"] == 1

    clarifying = mgr.record_pending_clarification(
        cid,
        expected_version=1,
        clarification_type="ambiguous_device_clarification",
        question="Which device are you experiencing this issue with — an iPhone, iPad, or Mac?",
        source_kb_id="APPLE-BAT-001",
    )
    assert clarifying["status"] == "awaiting_clarification"
    assert clarifying["version"] == 2
    assert clarifying["clarification_rounds"] == 1

    claimed, cached = mgr.begin_turn(cid, incoming_message="It's an iPhone 16.", owner_id="cust-alpha")
    assert cached is None
    assert claimed["version"] == 3
    assert claimed["message_count"] == 2

    resolved = mgr.resolve_conversation(
        cid,
        expected_version=3,
        final_status="resolved",
        resolution_reason="Troubleshooting rendered deterministically for iPhone.",
        detected_devices=["iphone"],
    )
    assert resolved["status"] == "resolved"
    assert resolved["pending_clarification"] is None
    assert resolved["version"] == 4

    # Terminal lock: resolved conversation must reject further clarification or turns
    with pytest.raises(ConversationClosedError):
        mgr.begin_turn(cid, incoming_message="Another turn", owner_id="cust-alpha")

    with pytest.raises(InvalidConversationTransitionError):
        mgr.record_pending_clarification(
            cid,
            expected_version=4,
            clarification_type="ambiguous_device_clarification",
            question="Which device?",
        )


def test_sqlite_persistence_survives_store_reinstantiation(tmp_path):
    db_file = tmp_path / "persist.db"
    mgr1 = ConversationStateManager(store=SQLiteConversationStateStore(db_file))
    rec = mgr1.create_conversation(
        original_customer_message="My battery health dropped rapidly.",
        owner_id="cust-persist",
        original_intent="battery_charging",
    )
    mgr1.record_pending_clarification(
        rec["conversation_id"],
        expected_version=rec["version"],
        clarification_type="ambiguous_device_clarification",
        question="Which device are you using?",
    )

    # New store + manager pointing at same SQLite DB simulates worker restart
    mgr2 = ConversationStateManager(store=SQLiteConversationStateStore(db_file))
    loaded = mgr2.get_conversation(rec["conversation_id"], owner_id="cust-persist")
    assert loaded["status"] == "awaiting_clarification"
    assert loaded["original_customer_message"] == "My battery health dropped rapidly."
    assert loaded["pending_clarification"]["question"] == "Which device are you using?"


def test_ttl_expiration_blocks_stale_continuation_and_sweeps(tmp_path):
    mgr = ConversationStateManager(store=SQLiteConversationStateStore(tmp_path / "ttl.db"), ttl_seconds=60)
    t0 = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    rec = mgr.create_conversation(
        original_customer_message="My phone won't charge.",
        owner_id="cust-ttl",
        now=t0,
    )
    mgr.record_pending_clarification(
        rec["conversation_id"],
        expected_version=rec["version"],
        clarification_type="ambiguous_device_clarification",
        question="Which device?",
        now=t0,
    )

    # 61 seconds later: conversation is expired and unusable
    t_expired = t0 + timedelta(seconds=61)
    fetched = mgr.get_conversation(rec["conversation_id"], owner_id="cust-ttl", now=t_expired)
    assert fetched["status"] == "expired"

    with pytest.raises(ConversationExpiredError):
        mgr.begin_turn(
            rec["conversation_id"],
            incoming_message="It's an iPhone",
            owner_id="cust-ttl",
            now=t_expired,
        )

    # Active record sweep via expire_stale
    rec2 = mgr.create_conversation(original_customer_message="Drain", owner_id="cust-ttl", now=t0)
    swept = mgr.expire_stale(now=t_expired)
    assert swept >= 1
    assert mgr.get_conversation(rec2["conversation_id"], owner_id="cust-ttl", now=t_expired)["status"] == "expired"


def test_optimistic_concurrency_prevents_silent_overwrite(tmp_path):
    store = SQLiteConversationStateStore(tmp_path / "conc.db")
    mgr = ConversationStateManager(store=store)
    rec = mgr.create_conversation(original_customer_message="My Apple device won't charge.", owner_id="cust-c")
    mgr.record_pending_clarification(
        rec["conversation_id"],
        expected_version=1,
        clarification_type="ambiguous_device_clarification",
        question="Which device?",
    )

    def _race_turn(reply: str) -> str:
        try:
            mgr.begin_turn(rec["conversation_id"], incoming_message=reply, owner_id="cust-c")
            return "ok"
        except (ConversationConflictError, ConversationClosedError):
            return "conflict"

    # Simulate direct CAS collision against identical expected version
    store.update(
        rec["conversation_id"],
        {**mgr.get_conversation(rec["conversation_id"], owner_id="cust-c"), "version": 3},
        expected_version=2,
    )
    with pytest.raises(ConversationConflictError):
        mgr.resolve_conversation(
            rec["conversation_id"],
            expected_version=2,
            final_status="resolved",
            resolution_reason="stale update",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_race_turn, ["It's an iPhone 15", "It's an iPad"]))
    assert len(results) == 2


def test_max_message_limit_escalates_and_malformed_state_fails_safely(tmp_path):
    db_path = tmp_path / "limit.db"
    store = SQLiteConversationStateStore(db_path)
    mgr = ConversationStateManager(store=store, max_messages=2)
    rec = mgr.create_conversation(original_customer_message="My phone drains", owner_id="cust-lim")
    # message_count == 1 -> turn 2 allowed -> reaches 2
    claimed, _ = mgr.begin_turn(rec["conversation_id"], incoming_message="Still ambiguous", owner_id="cust-lim")
    assert claimed["message_count"] == 2
    # turn 3 exceeds max_messages == 2 -> escalates and raises ConversationLimitError
    with pytest.raises(ConversationLimitError):
        mgr.begin_turn(rec["conversation_id"], incoming_message="Turn 3", owner_id="cust-lim")

    final = mgr.get_conversation(rec["conversation_id"], owner_id="cust-lim")
    assert final["status"] == "escalated"

    # Inject corrupt JSON directly into SQLite row -> must fail with ConversationStateError
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE conversations SET state_json = ? WHERE conversation_id = ?",
            (json.dumps({"conversation_id": "bad", "status": "bogus"}), rec["conversation_id"]),
        )
    with pytest.raises(ConversationStateError):
        mgr.get_conversation(rec["conversation_id"], owner_id="cust-lim")

    # Non-existent ID raises ConversationNotFoundOrAccessError
    with pytest.raises(ConversationNotFoundOrAccessError):
        mgr.get_conversation("conv_nonexistent_0000000000000000000", owner_id="cust-lim")
