
import logging
import math
import re
import threading
from pathlib import Path

import joblib

from src.agent.action_planner import build_action_plan, resolve_device_context
from src.agent.battery_classifier import (
    classify_battery_sub_intent,
    load_battery_model,
)
from src.agent.conversation_state import (
    ConversationStateManager,
    SQLiteConversationStateStore,
    hash_idempotency_payload,
    sanitize_untrusted_text,
)
from src.agent.observability import METRICS, get_request_id
from src.agent.escalation import (
    COMPILED_RISK_PATTERNS,
    build_retrieval_info,
    decide_escalation,
    decide_pre_retrieval_escalation,
    evaluate_kb_match,
)
from src.agent.response_renderer import (
    LIQUID_SAFETY_ESCALATION_RESPONSE,
    render_clarification_response,
)
from src.agent.generate_response import generate_response
from src.agent.response_validator import validate_response
from src.retrieval.search import load_retrieval, search

from src.knowledge.knowledge_search import (
    load_knowledge,
    search_knowledge,
)
from src.agent.grounding_validator import validate_grounding

logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/apple_intent_classifier.joblib")

_LIQUID_ALERT_RE = re.compile(
    r"\b(?:liquid|wet|moisture|water)\b.*\b(?:port|connector|lightning|usb-?c|charg(?:e|ing)|alert|detected)\b"
    r"|\b(?:port|connector|lightning|usb-?c|charg(?:e|ing)|alert|detected)\b.*\b(?:liquid|wet|moisture|water)\b",
    re.IGNORECASE,
)
_NON_BATTERY_TOPIC_RE = re.compile(
    r"\b(?:wi-?fi|bluetooth|airdrop|icloud|apple\s+id|password|passcode|face\s*id|touch\s*id|"
    r"facetime|imessage|messages|mail|safari|photos?|camera|speaker|audio|microphone|hotspot|"
    r"cellular\s+data|vpn|app\s+store|itunes|billing|refund|subscription|payment|"
    r"cracked\s+screen|touchscreen|keyboard|trackpad)\b",
    re.IGNORECASE,
)
_BATTERY_TOPIC_RE = re.compile(
    r"\b(?:battery|batteries|charg(?:e|es|ed|ing)|power|drain(?:s|ed|ing)?|overheat(?:s|ed|ing)?|"
    r"shut\s*down|shutting\s+down|low\s+power|battery\s+health|recalibrat|swollen|swelling|smoke|sparks?)\b",
    re.IGNORECASE,
)
_TOPIC_SHIFT_MARKER_RE = re.compile(
    r"\b(?:actually|instead|forget\s+that|never\s*mind|nevermind|different\s+question|"
    r"another\s+issue|unrelated)\b",
    re.IGNORECASE,
)
_CLARIFICATION_SLOT_RE = re.compile(
    r"\b(?:my\s+apple\s+devices?|apple\s+devices?|this\s+devices?|my\s+(?:device|phone|tablet|laptop|computer|watch))\b",
    re.IGNORECASE,
)


def _merge_clarification_naturally(orig_msg: str, incoming_reply: str, detected_devices: list[str]) -> str:
    """Merge a clarified device into the original problem without synthetic boilerplate diluting TF-IDF."""
    clean_orig = re.sub(
        r"\b(?:iphone\s+or\s+ipad|ipad\s+or\s+iphone|mac\s+or\s+ipad|phone\s+or\s+tablet)\b",
        "device",
        orig_msg,
        flags=re.IGNORECASE,
    )
    clean_reply = re.sub(
        r"^(?:actually\s*,?\s*|it\s+is\s+(?:an?\s+)?|it['’]s\s+(?:an?\s+)?|i\s+have\s+(?:an?\s+)?|i\s+use\s+(?:an?\s+)?|mine\s+is\s+(?:an?\s+)?)",
        "",
        incoming_reply.strip(),
        flags=re.IGNORECASE,
    ).strip().rstrip(".")
    if not clean_reply:
        clean_reply = incoming_reply.strip()

    if _CLARIFICATION_SLOT_RE.search(clean_orig):
        replacement = clean_reply if clean_reply.lower().startswith("my ") else f"my {clean_reply}"
        return _CLARIFICATION_SLOT_RE.sub(replacement, clean_orig, count=1)
    return f"{clean_orig} ({clean_reply})"


class SupportAgentService:

    def __init__(self):
        self.vectorizer = None
        self.classifier = None
        self.battery_model = None
        self.retrieval = None
        self.knowledge = None
        self.conversation_manager = None
        self._load_lock = threading.RLock()
        self.metrics = METRICS
        self.loaded = False

    def get_observability_snapshot(self) -> dict:
        return self.metrics.snapshot()

    def get_conversation_manager(self) -> ConversationStateManager:
        with self._load_lock:
            if self.conversation_manager is None:
                self.conversation_manager = ConversationStateManager(
                    store=SQLiteConversationStateStore(),
                )
            return self.conversation_manager

    def load(self):
        if self.loaded:
            return

        with self._load_lock:
            if self.loaded:
                return

            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Classifier model not found: {MODEL_PATH}"
                )

            saved_model = joblib.load(MODEL_PATH)
            if (
                not isinstance(saved_model, dict)
                or "vectorizer" not in saved_model
                or "model" not in saved_model
            ):
                raise ValueError("Classifier artifact is invalid or corrupted.")

            self.vectorizer = saved_model["vectorizer"]
            self.classifier = saved_model["model"]

            # Stage 2 battery model loads once at startup; missing/corrupt files
            # degrade safely to None without crashing application startup.
            self.battery_model = load_battery_model()

            self.retrieval = load_retrieval()
            self.knowledge = load_knowledge()

            self.loaded = True

    def classify(self, message):
        self.load()

        if self.vectorizer is None or self.classifier is None:
            raise ValueError("Broad intent classifier is not loaded.")

        features = self.vectorizer.transform([message])

        intent = self.classifier.predict(features)[0]
        if not isinstance(intent, str) or not intent.strip():
            raise ValueError("Classifier returned invalid intent label.")

        probabilities = self.classifier.predict_proba(features)[0]

        confidence = float(probabilities.max())
        if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
            raise ValueError("Classifier returned invalid confidence score.")

        return intent, confidence

    def classify_with_details(self, message):
        self.load()

        intent, confidence = self.classify(message)

        battery_result = classify_battery_sub_intent(
            message=message,
            broad_intent=intent,
            battery_model=self.battery_model,
        )

        if intent == "battery_charging":
            self.metrics.record_shadow_evaluation(
                mode=battery_result["mode"],
                disagreement=bool(battery_result.get("disagreement")),
                safety_trigger=battery_result.get("safety_trigger"),
            )
            logger.info(
                "battery_stage2_eval request_id=%s mode=%s broad_intent=%s sub_intent=%s "
                "confidence=%s escalate=%s disagreement=%s safety_trigger=%s",
                get_request_id(),
                battery_result["mode"],
                battery_result["broad_intent"],
                battery_result["battery_sub_intent"],
                (
                    round(battery_result["battery_confidence"], 4)
                    if battery_result["battery_confidence"] is not None
                    else None
                ),
                battery_result["battery_escalate"],
                battery_result["disagreement"],
                battery_result["safety_trigger"],
            )

        return {
            "intent": intent,
            "confidence": confidence,
            "battery_classification": battery_result,
        }

    def retrieve(self, message):
        self.load()

        results = search(message, self.retrieval)

        cases = []

        for _, row in results.iterrows():
            cases.append({
                "customer_text": row["customer_text"],
                "support_text": row["support_text"],
                "similarity": float(row["similarity"]),
            })

        return cases

    
    def retrieve_knowledge(self, message, intent):
        self.load()

        results = search_knowledge(
            message,
            self.knowledge,
        )

        relevant_knowledge = [
            item
            for item in results
            if (
                item.get("intent") == intent
                and item.get("verification_status") == "verified"
            )
        ]

        return relevant_knowledge


    def _build_escalation_result(
        self,
        *,
        message: str,
        intent: str,
        confidence: float,
        reason: str,
        battery_info: dict,
        retrieval_info: dict,
        response: str | None = None,
        top_retrieval_similarity: float | None = None,
    ) -> dict:
        return {
            "customer_message": message,
            "intent": intent,
            "classifier_confidence": confidence,
            "top_retrieval_similarity": top_retrieval_similarity,
            "decision": "human_escalation",
            "decision_reason": reason,
            "response": response,
            "battery_classification": battery_info,
            "retrieval_info": retrieval_info,
        }

    def process(self, message):
        self.load()

        # 1-2. Broad intent classification + Stage 2 battery sub-intent classification.
        try:
            classification = self.classify_with_details(message)
        except Exception as exc:
            self.metrics.record_error("classification_error")
            logger.error(
                "classification_failed_in_process request_id=%s error_type=%s",
                get_request_id(),
                type(exc).__name__,
            )
            return self._build_escalation_result(
                message=message,
                intent="other_unclear",
                confidence=0.0,
                reason="Classifier output was unavailable or invalid; routed to human support.",
                battery_info=classify_battery_sub_intent(
                    message=message,
                    broad_intent="other_unclear",
                    battery_model=None,
                ),
                retrieval_info=build_retrieval_info(
                    None,
                    None,
                    retrieval_skipped=True,
                    escalated=True,
                ),
            )
        intent = classification["intent"]
        confidence = classification["confidence"]
        battery_info = classification["battery_classification"]
        active_mode = battery_info["mode"] == "active"

        # 3-4. Execute active-mode Stage 2 and deterministic/confidence pre-retrieval
        # escalation rules before touching retrieval or response generation.
        if (
            active_mode
            and intent == "battery_charging"
            and battery_info["battery_escalate"]
        ):
            safety_response = battery_info["safety_response"]
            if safety_response is not None:
                safety_check = validate_response(
                    response=safety_response,
                    customer_message=message,
                )
                if not safety_check["safe"]:
                    safety_response = None

            return self._build_escalation_result(
                message=message,
                intent=intent,
                confidence=confidence,
                reason=battery_info["battery_escalation_reason"],
                battery_info=battery_info,
                retrieval_info=build_retrieval_info(
                    None,
                    None,
                    retrieval_skipped=True,
                    escalated=True,
                ),
                response=safety_response,
            )

        pre_escalation = decide_pre_retrieval_escalation(
            intent=intent,
            classifier_confidence=confidence,
            customer_message=message,
        )
        if pre_escalation["escalate"]:
            return self._build_escalation_result(
                message=message,
                intent=intent,
                confidence=confidence,
                reason=pre_escalation["reason"],
                battery_info=battery_info,
                retrieval_info=build_retrieval_info(
                    None,
                    None,
                    retrieval_skipped=True,
                    escalated=True,
                ),
            )

        # 5-6. Retrieve and evaluate verified KB articles first.
        try:
            verified_knowledge = self.retrieve_knowledge(
                message,
                intent,
            )
            if not isinstance(verified_knowledge, list):
                verified_knowledge = []
        except Exception as exc:
            self.metrics.record_error("kb_retrieval_error")
            logger.warning(
                "kb_retrieval_failed request_id=%s error_type=%s",
                get_request_id(),
                type(exc).__name__,
            )
            verified_knowledge = []
        kb_match = evaluate_kb_match(verified_knowledge) if active_mode else {"matched": False}

        # 7. Retrieve historical support cases as supplementary context.
        try:
            cases = self.retrieve(message)
            if not isinstance(cases, list):
                cases = []
        except Exception as exc:
            self.metrics.record_error("case_retrieval_error")
            logger.warning(
                "case_retrieval_failed request_id=%s error_type=%s",
                get_request_id(),
                type(exc).__name__,
            )
            cases = []

        # 8. Decide escalation (KB-first only in active mode; shadow mode preserves
        # historical policy exactly) and generate grounded response when permitted.
        escalation = decide_escalation(
            intent=intent,
            classifier_confidence=confidence,
            retrieved_cases=cases,
            customer_message=message,
            verified_knowledge=verified_knowledge,
            allow_kb_first=active_mode,
        )

        response = None
        action_plan = None

        # Do not generate an answer without
        # relevant verified technical knowledge.
        if not verified_knowledge:
            escalation = {
                "escalate": True,
                "reason": (
                    "No relevant verified troubleshooting "
                    "knowledge is available for this issue."
                ),
            }

        clarification_used = False
        clarification_type = None
        if not escalation["escalate"] and active_mode:
            action_plan = build_action_plan(
                customer_message=message,
                intent=intent,
                sub_intent=battery_info.get("battery_sub_intent"),
                verified_knowledge=verified_knowledge,
                battery_info=battery_info,
            )
            plan_status = action_plan.get("plan_status")
            if plan_status == "liquid_safety_escalation":
                escalation = {
                    "escalate": True,
                    "reason": action_plan["reason"],
                }
                liquid_validation = validate_response(
                    response=LIQUID_SAFETY_ESCALATION_RESPONSE,
                    customer_message=message,
                )
                response = (
                    LIQUID_SAFETY_ESCALATION_RESPONSE
                    if liquid_validation["safe"]
                    else None
                )
            elif plan_status == "clarification_needed":
                try:
                    clarification = render_clarification_response(
                        action_plan,
                        customer_message=message,
                    )
                    candidate = clarification["rendered_text"]
                    validation = validate_response(
                        response=candidate,
                        customer_message=message,
                    )
                    if not validation["safe"]:
                        escalation = {
                            "escalate": True,
                            "reason": validation["reason"],
                        }
                        response = None
                    else:
                        grounding = validate_grounding(
                            response=candidate,
                            verified_knowledge=verified_knowledge,
                            customer_message=message,
                            action_plan=action_plan,
                        )
                        if not grounding["grounded"]:
                            escalation = {
                                "escalate": True,
                                "reason": grounding["reason"],
                            }
                            response = None
                        else:
                            response = candidate
                            clarification_used = True
                            clarification_type = clarification.get("clarification_type")
                except Exception:
                    escalation = {
                        "escalate": True,
                        "reason": (
                            "Clarification rendering failed and "
                            "requires human review."
                        ),
                    }
                    response = None
            elif not action_plan["can_execute_troubleshooting"]:
                escalation = {
                    "escalate": True,
                    "reason": action_plan["reason"],
                }
                response = None

        if not escalation["escalate"] and not clarification_used:
            try:
                response = generate_response(
                    customer_message=message,
                    intent=intent,
                    retrieved_cases=cases,
                    verified_knowledge=verified_knowledge,
                )

                validation = validate_response(
                    response=response,
                    customer_message=message,
                )

                if not validation["safe"]:
                    escalation = {
                        "escalate": True,
                        "reason": validation["reason"],
                    }

                    response = None
                else:
                    grounding = validate_grounding(
                        response=response,
                        verified_knowledge=verified_knowledge,
                        customer_message=message,
                        action_plan=action_plan,
                        require_complete_plan=bool(
                            action_plan and action_plan.get("plan_status") == "ready"
                        ),
                    )
                    if not grounding["grounded"]:
                        escalation = {
                            "escalate": True,
                            "reason": grounding["reason"],
                        }
                        response = None

            except Exception:
                escalation = {
                    "escalate": True,
                    "reason": (
                        "Response generation failed and "
                        "requires human review."
                    ),
                }

                response = None

        retrieval_info = build_retrieval_info(
            verified_knowledge,
            cases,
            retrieval_skipped=False,
            escalated=escalation["escalate"],
            kb_first_used=active_mode and kb_match["matched"],
        )
        if action_plan is not None:
            retrieval_info["action_plan_id"] = action_plan["plan_id"]
            retrieval_info["action_plan_status"] = action_plan["plan_status"]
            retrieval_info["selected_action_ids"] = [
                step["action_id"] for step in action_plan["selected_actions"]
            ]
            retrieval_info["clarification_used"] = clarification_used
            retrieval_info["clarification_type"] = clarification_type

        return {
            "customer_message": message,
            "intent": intent,
            "classifier_confidence": confidence,
            "top_retrieval_similarity": (
                cases[0]["similarity"] if cases else None
            ),
            "decision": (
                "human_escalation"
                if escalation["escalate"]
                else "auto_handle"
            ),
            "decision_reason": escalation["reason"],
            "response": response,
            "battery_classification": battery_info,
            "retrieval_info": retrieval_info,
        }

    def _is_pure_device_clarification_answer(self, message: str) -> bool:
        dev_ctx = resolve_device_context(message)
        has_device_signal = bool(dev_ctx["detected_devices"]) or dev_ctx["status"] in {"ambiguous", "unsupported_non_apple"}
        if not has_device_signal:
            return False
        return len(message.split()) <= 12 and not _NON_BATTERY_TOPIC_RE.search(message)

    def _detect_topic_change(self, incoming_message: str, standalone_cls: dict, state: dict) -> bool:
        """Detect when a follow-up shifts away from the pending battery/device clarification."""
        if self._is_pure_device_clarification_answer(incoming_message):
            return False
        # Explicit dismissal/topic-shift combined with a clear non-battery topic (e.g., "Never mind charging, Wi-Fi/Bluetooth")
        if (
            (_TOPIC_SHIFT_MARKER_RE.search(incoming_message) and _NON_BATTERY_TOPIC_RE.search(incoming_message))
            or re.search(r"\b(?:double\s+charged|charged\s+(?:me\s+)?twice|subscription\s+bill)\b", incoming_message, re.IGNORECASE)
        ):
            return True
        if _BATTERY_TOPIC_RE.search(incoming_message):
            return False
        if _NON_BATTERY_TOPIC_RE.search(incoming_message):
            return True
        if _TOPIC_SHIFT_MARKER_RE.search(incoming_message):
            return True
        if (
            state.get("original_intent") == "battery_charging"
            and standalone_cls["intent"] != "battery_charging"
            and standalone_cls["confidence"] >= 0.65
        ):
            return True
        return False

    def _format_turn_output(
        self,
        raw_result: dict,
        *,
        public_customer_message: str,
        state: dict,
        awaiting_clarification: bool,
        clarification_resolved: bool,
        topic_changed: bool,
    ) -> dict:
        out = dict(raw_result)
        out["customer_message"] = public_customer_message
        out["conversation_id"] = state["conversation_id"]
        out["conversation_status"] = state["status"]
        out["turn_number"] = int(state.get("message_count", 1))
        out["awaiting_clarification"] = awaiting_clarification
        out["clarification_resolved"] = clarification_resolved
        out["topic_changed"] = topic_changed
        return out

    def process_turn(
        self,
        message: str,
        *,
        conversation_id: str | None = None,
        owner_id: str | None = None,
        idempotency_key: str | None = None,
        now=None,
    ) -> dict:
        """
        Execute single-turn or multi-turn conversation processing safely.

        Re-runs classification, safety checks, retrieval, action planning, deterministic
        rendering, and grounding validation on every incoming turn.
        """
        self.load()
        manager = self.get_conversation_manager()
        safe_incoming = sanitize_untrusted_text(message)
        payload_hash = hash_idempotency_payload(message)

        # Turn 1: Start a new tracked conversation (with optional Turn-1 idempotency protection)
        if conversation_id is None:
            cached_initial = None
            if idempotency_key:
                cached_initial = manager.claim_initial_idempotency(
                    owner_id=owner_id,
                    idempotency_key=idempotency_key,
                    incoming_message=message,
                    now=now,
                )
            if cached_initial is not None:
                logger.info(
                    "conversation_turn_replay request_id=%s turn=1 status=%s",
                    get_request_id(),
                    cached_initial.get("conversation_status"),
                )
                return cached_initial

            try:
                raw_res = self.process(message)
                bat = raw_res["battery_classification"]
                ret = raw_res["retrieval_info"]
                dev_ctx = resolve_device_context(safe_incoming)
                state = manager.create_conversation(
                    original_customer_message=safe_incoming or message,
                    owner_id=owner_id,
                    original_intent=raw_res["intent"],
                    original_sub_intent=bat.get("battery_sub_intent"),
                    detected_devices=dev_ctx["detected_devices"],
                    now=now,
                )

                clarification_used = bool(ret.get("clarification_used"))
                if clarification_used and raw_res["decision"] == "auto_handle":
                    placeholder_snapshot = self._format_turn_output(
                        raw_res,
                        public_customer_message=message,
                        state={**state, "status": "awaiting_clarification"},
                        awaiting_clarification=True,
                        clarification_resolved=False,
                        topic_changed=False,
                    )
                    state = manager.record_pending_clarification(
                        state["conversation_id"],
                        expected_version=state["version"],
                        clarification_type=ret.get("clarification_type") or "ambiguous_device_clarification",
                        question=raw_res.get("response") or "",
                        detected_devices=dev_ctx["detected_devices"],
                        source_kb_id=ret.get("kb_article_id"),
                        idempotency_key=idempotency_key,
                        idempotency_payload_hash=payload_hash,
                        response_snapshot=placeholder_snapshot,
                        now=now,
                    )
                    output = self._format_turn_output(
                        raw_res,
                        public_customer_message=message,
                        state=state,
                        awaiting_clarification=True,
                        clarification_resolved=False,
                        topic_changed=False,
                    )
                else:
                    final_status = "escalated" if raw_res["decision"] == "human_escalation" else "resolved"
                    preview_snapshot = self._format_turn_output(
                        raw_res,
                        public_customer_message=message,
                        state={**state, "status": final_status},
                        awaiting_clarification=False,
                        clarification_resolved=False,
                        topic_changed=False,
                    )
                    state = manager.resolve_conversation(
                        state["conversation_id"],
                        expected_version=state["version"],
                        final_status=final_status,
                        resolution_reason=raw_res["decision_reason"],
                        detected_devices=dev_ctx["detected_devices"],
                        idempotency_key=idempotency_key,
                        idempotency_payload_hash=payload_hash,
                        response_snapshot=preview_snapshot,
                        now=now,
                    )
                    output = self._format_turn_output(
                        raw_res,
                        public_customer_message=message,
                        state=state,
                        awaiting_clarification=False,
                        clarification_resolved=False,
                        topic_changed=False,
                    )

                if idempotency_key:
                    manager.complete_initial_idempotency(
                        owner_id=owner_id,
                        idempotency_key=idempotency_key,
                        incoming_message=message,
                        conversation_id=state["conversation_id"],
                        response_snapshot=output,
                        now=now,
                    )
                logger.info(
                    "conversation_turn_completed request_id=%s turn=%s status=%s decision=%s topic_changed=%s",
                    get_request_id(),
                    output["turn_number"],
                    output["conversation_status"],
                    output["decision"],
                    output["topic_changed"],
                )
                return output
            except Exception:
                if idempotency_key:
                    manager.release_initial_idempotency(owner_id=owner_id, idempotency_key=idempotency_key)
                raise

        # Follow-up Turn: Verify ownership, TTL, message limit, idempotency, and claim CAS single-flight turn slot
        state, cached_snapshot = manager.begin_turn(
            conversation_id,
            incoming_message=message,
            owner_id=owner_id,
            idempotency_key=idempotency_key,
            now=now,
            enforce_single_flight=True,
        )
        if cached_snapshot is not None:
            logger.info(
                "conversation_turn_replay request_id=%s turn=%s status=%s",
                get_request_id(),
                cached_snapshot.get("turn_number"),
                cached_snapshot.get("conversation_status"),
            )
            return cached_snapshot

        expected_version = state["version"]
        try:
            try:
                standalone_cls = self.classify_with_details(message)
            except Exception as exc:
                self.metrics.record_error("classification_error")
                logger.warning(
                    "followup_classification_fallback request_id=%s error_type=%s",
                    get_request_id(),
                    type(exc).__name__,
                )
                standalone_cls = {
                    "intent": "other_unclear",
                    "confidence": 0.0,
                    "battery_classification": classify_battery_sub_intent(
                        message=message,
                        broad_intent="other_unclear",
                        battery_model=None,
                    ),
                }
            standalone_bat = standalone_cls["battery_classification"]
            active_mode = standalone_bat["mode"] == "active"

            # 1. Safety, Liquid & High-Risk Hazard Override on EVERY incoming message
            has_explicit_risk_trigger = any(pat.search(message) for pat in COMPILED_RISK_PATTERNS)
            orig_msg_for_liquid = state.get("original_customer_message") or ""
            has_liquid_alert = bool(
                _LIQUID_ALERT_RE.search(message)
                or (
                    re.search(r"\b(?:liquid\s+detected|wet|moisture|water\s+damage)\b", message, re.IGNORECASE)
                    and _BATTERY_TOPIC_RE.search(orig_msg_for_liquid)
                )
            )
            has_physical_or_replacement_hazard = standalone_bat.get("safety_trigger") in {
                "dangerous_battery_condition",
                "battery_replacement_request",
            }

            if has_physical_or_replacement_hazard or has_explicit_risk_trigger or has_liquid_alert:
                hazard_topic_changed = (
                    bool(has_explicit_risk_trigger)
                    and not has_physical_or_replacement_hazard
                    and not has_liquid_alert
                    and self._detect_topic_change(message, standalone_cls, state)
                )
                if has_liquid_alert and not has_physical_or_replacement_hazard and active_mode:
                    liquid_check = validate_response(
                        response=LIQUID_SAFETY_ESCALATION_RESPONSE,
                        customer_message=message,
                    )
                    liquid_text = LIQUID_SAFETY_ESCALATION_RESPONSE if liquid_check["safe"] else None
                    raw_res = self._build_escalation_result(
                        message=message,
                        intent=standalone_cls["intent"],
                        confidence=standalone_cls["confidence"],
                        reason="Liquid-related hazard detected in follow-up message; pending clarification cancelled and escalated safely.",
                        battery_info=standalone_bat,
                        retrieval_info=build_retrieval_info(
                            None,
                            None,
                            retrieval_skipped=True,
                            escalated=True,
                        ),
                        response=liquid_text,
                    )
                    raw_res["retrieval_info"]["action_plan_status"] = "liquid_safety_escalation"
                else:
                    raw_res = self.process(message)
                    if raw_res["decision"] != "human_escalation" and has_liquid_alert:
                        raw_res = self._build_escalation_result(
                            message=message,
                            intent=standalone_cls["intent"],
                            confidence=standalone_cls["confidence"],
                            reason="Liquid-related hazard detected in follow-up message; escalated for safety.",
                            battery_info=standalone_bat,
                            retrieval_info=build_retrieval_info(
                                None,
                                None,
                                retrieval_skipped=True,
                                escalated=True,
                            ),
                            response=LIQUID_SAFETY_ESCALATION_RESPONSE if active_mode else None,
                        )

                snapshot = self._format_turn_output(
                    raw_res,
                    public_customer_message=message,
                    state={**state, "status": "escalated"},
                    awaiting_clarification=False,
                    clarification_resolved=False,
                    topic_changed=hazard_topic_changed,
                )
                state = manager.resolve_conversation(
                    conversation_id,
                    expected_version=expected_version,
                    final_status="escalated",
                    resolution_reason=raw_res["decision_reason"],
                    topic_changed=hazard_topic_changed,
                    idempotency_key=idempotency_key,
                    idempotency_payload_hash=payload_hash,
                    response_snapshot=snapshot,
                    now=now,
                )
                output = self._format_turn_output(
                    raw_res,
                    public_customer_message=message,
                    state=state,
                    awaiting_clarification=False,
                    clarification_resolved=False,
                    topic_changed=hazard_topic_changed,
                )
                logger.info(
                    "conversation_turn_completed request_id=%s turn=%s status=%s decision=%s topic_changed=%s",
                    get_request_id(),
                    output["turn_number"],
                    output["conversation_status"],
                    output["decision"],
                    output["topic_changed"],
                )
                return output

            # 2. Topic Change Detection: Do not merge unrelated new topic into prior clarification
            if self._detect_topic_change(message, standalone_cls, state):
                raw_res = self.process(message)
                final_status = "escalated" if raw_res["decision"] == "human_escalation" else "resolved"
                snapshot = self._format_turn_output(
                    raw_res,
                    public_customer_message=message,
                    state={**state, "status": final_status},
                    awaiting_clarification=False,
                    clarification_resolved=False,
                    topic_changed=True,
                )
                state = manager.resolve_conversation(
                    conversation_id,
                    expected_version=expected_version,
                    final_status=final_status,
                    resolution_reason=raw_res["decision_reason"],
                    original_customer_message=safe_incoming,
                    original_intent=raw_res["intent"],
                    original_sub_intent=raw_res["battery_classification"].get("battery_sub_intent"),
                    detected_devices=resolve_device_context(safe_incoming)["detected_devices"],
                    topic_changed=True,
                    idempotency_key=idempotency_key,
                    idempotency_payload_hash=payload_hash,
                    response_snapshot=snapshot,
                    now=now,
                )
                output = self._format_turn_output(
                    raw_res,
                    public_customer_message=message,
                    state=state,
                    awaiting_clarification=False,
                    clarification_resolved=False,
                    topic_changed=True,
                )
                logger.info(
                    "conversation_turn_completed request_id=%s turn=%s status=%s decision=%s topic_changed=%s",
                    get_request_id(),
                    output["turn_number"],
                    output["conversation_status"],
                    output["decision"],
                    output["topic_changed"],
                )
                return output

            # 3. Clarification Resolution: Combine sanitized original problem + sanitized clarification reply
            orig_msg = sanitize_untrusted_text(state.get("original_customer_message") or "")
            ans_dev_ctx = resolve_device_context(safe_incoming)
            orig_dev_ctx = resolve_device_context(orig_msg)

            cleaned_orig = orig_msg
            if ans_dev_ctx["status"] in {"explicit", "multi_device"} and orig_dev_ctx["status"] == "ambiguous":
                cleaned_orig = re.sub(
                    r"\b(?:iphone\s+or\s+ipad|ipad\s+or\s+iphone|mac\s+or\s+ipad|phone\s+or\s+tablet)\b",
                    "device",
                    cleaned_orig,
                    flags=re.IGNORECASE,
                )

            merged_message = _merge_clarification_naturally(
                cleaned_orig,
                safe_incoming,
                ans_dev_ctx["detected_devices"],
            )
            raw_res = self.process(merged_message)
            ret = raw_res["retrieval_info"]
            clarification_again = bool(ret.get("clarification_used"))

            merged_devices = sorted(
                set(ans_dev_ctx["detected_devices"])
                or (set(state.get("detected_devices") or []) | set(orig_dev_ctx["detected_devices"]))
            )

            # Prevent endless clarification loops across turns
            if clarification_again and raw_res["decision"] == "auto_handle":
                if int(state.get("clarification_rounds", 0)) >= manager.max_clarification_rounds:
                    escalated_res = self._build_escalation_result(
                        message=message,
                        intent=raw_res["intent"],
                        confidence=raw_res["classifier_confidence"],
                        reason="Device remained ambiguous after maximum clarification rounds; routed to human support.",
                        battery_info=raw_res["battery_classification"],
                        retrieval_info={**ret, "clarification_used": False},
                        response=None,
                        top_retrieval_similarity=raw_res["top_retrieval_similarity"],
                    )
                    snapshot = self._format_turn_output(
                        escalated_res,
                        public_customer_message=message,
                        state={**state, "status": "escalated"},
                        awaiting_clarification=False,
                        clarification_resolved=False,
                        topic_changed=False,
                    )
                    state = manager.resolve_conversation(
                        conversation_id,
                        expected_version=expected_version,
                        final_status="escalated",
                        resolution_reason=escalated_res["decision_reason"],
                        detected_devices=merged_devices,
                        idempotency_key=idempotency_key,
                        idempotency_payload_hash=payload_hash,
                        response_snapshot=snapshot,
                        now=now,
                    )
                    output = self._format_turn_output(
                        escalated_res,
                        public_customer_message=message,
                        state=state,
                        awaiting_clarification=False,
                        clarification_resolved=False,
                        topic_changed=False,
                    )
                    logger.info(
                        "conversation_turn_completed request_id=%s turn=%s status=%s decision=%s topic_changed=%s",
                        get_request_id(),
                        output["turn_number"],
                        output["conversation_status"],
                        output["decision"],
                        output["topic_changed"],
                    )
                    return output

                snapshot = self._format_turn_output(
                    raw_res,
                    public_customer_message=message,
                    state={**state, "status": "awaiting_clarification"},
                    awaiting_clarification=True,
                    clarification_resolved=False,
                    topic_changed=False,
                )
                state = manager.record_pending_clarification(
                    conversation_id,
                    expected_version=expected_version,
                    clarification_type=ret.get("clarification_type") or "ambiguous_device_clarification",
                    question=raw_res.get("response") or "",
                    detected_devices=merged_devices,
                    source_kb_id=ret.get("kb_article_id"),
                    idempotency_key=idempotency_key,
                    idempotency_payload_hash=payload_hash,
                    response_snapshot=snapshot,
                    now=now,
                )
                output = self._format_turn_output(
                    raw_res,
                    public_customer_message=message,
                    state=state,
                    awaiting_clarification=True,
                    clarification_resolved=False,
                    topic_changed=False,
                )
                logger.info(
                    "conversation_turn_completed request_id=%s turn=%s status=%s decision=%s topic_changed=%s",
                    get_request_id(),
                    output["turn_number"],
                    output["conversation_status"],
                    output["decision"],
                    output["topic_changed"],
                )
                return output

            final_status = "escalated" if raw_res["decision"] == "human_escalation" else "resolved"
            resolved_flag = final_status == "resolved"
            snapshot = self._format_turn_output(
                raw_res,
                public_customer_message=message,
                state={**state, "status": final_status},
                awaiting_clarification=False,
                clarification_resolved=resolved_flag,
                topic_changed=False,
            )
            state = manager.resolve_conversation(
                conversation_id,
                expected_version=expected_version,
                final_status=final_status,
                resolution_reason=raw_res["decision_reason"],
                detected_devices=merged_devices,
                idempotency_key=idempotency_key,
                idempotency_payload_hash=payload_hash,
                response_snapshot=snapshot,
                now=now,
            )
            output = self._format_turn_output(
                raw_res,
                public_customer_message=message,
                state=state,
                awaiting_clarification=False,
                clarification_resolved=resolved_flag,
                topic_changed=False,
            )
            logger.info(
                "conversation_turn_completed request_id=%s turn=%s status=%s decision=%s topic_changed=%s",
                get_request_id(),
                output["turn_number"],
                output["conversation_status"],
                output["decision"],
                output["topic_changed"],
            )
            return output
        except Exception:
            manager.abort_turn(conversation_id, expected_version=expected_version, now=now)
            raise
