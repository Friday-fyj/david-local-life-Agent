"""真实 LangGraph 售后审批入口（退单/赔付场景），保持现有 checkpoint/resume 契约。"""

from __future__ import annotations

import os
from datetime import date, datetime
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from agent_runtime.runtime_logging import log_runtime_event

from api.schemas import ChatRequest, Citation
from tools.runtime_context import logistics_status_from_order, order_status
from workflows.resume import build_refund_workflow_checkpoint

def fixed_today() -> date:
    """固定项目快照的默认日期；需要实时业务日期时可通过环境变量覆盖。"""
    configured = os.getenv("AGENT_FIXED_TODAY")
    # 演示订单是固定快照，默认基准日也必须固定，避免已发布案例随机器日期自然失效。
    return date.fromisoformat(configured) if configured else date(2026, 7, 15)


class RefundApprovalState(TypedDict, total=False):
    """未出餐退单 StateGraph 的共享状态：携带请求、订单事实、引用和节点执行轨迹。"""

    request: ChatRequest
    order: dict[str, Any] | None
    order_id: str | None
    citations: list[Citation]
    order_fact_status: str
    policy_ids: list[str]
    node_history: list[str]
    workflow: dict[str, Any]


class RefundApprovalGraph:
    """用三个显式节点展示事实、政策和 HITL checkpoint 如何串成售后流程。"""

    graph_name = "refund_approval_graph"

    def __init__(self) -> None:
        """按固定顺序装配三个节点：校验订单事实 → 挂政策依据 → 暂停等人工审批。"""
        graph = StateGraph(RefundApprovalState)
        graph.add_node("validate_order_fact", self._validate_order_fact)
        graph.add_node("attach_refund_policy", self._attach_refund_policy)
        graph.add_node("pause_for_human_approval", self._pause_for_human_approval)
        graph.set_entry_point("validate_order_fact")
        graph.add_edge("validate_order_fact", "attach_refund_policy")
        graph.add_edge("attach_refund_policy", "pause_for_human_approval")
        graph.add_edge("pause_for_human_approval", END)
        self.compiled_graph = graph.compile()

    def run(
        self,
        *,
        request: ChatRequest,
        order: dict[str, Any] | None,
        order_id: str | None,
        citations: list[Citation],
    ) -> dict[str, Any]:
        """运行 StateGraph，并返回与已发布 API 兼容的 workflow 摘要。"""
        eligible, reason = self.assess_eligibility(order)
        if not eligible:
            raise ValueError(reason)
        result = self.compiled_graph.invoke(
            {
                "request": request,
                "order": order,
                "order_id": order_id,
                "citations": citations,
                "node_history": [],
            }
        )
        return result["workflow"]

    @staticmethod
    def assess_eligibility(order: dict[str, Any] | None) -> tuple[bool, str]:
        """未出餐退单必须同时满足订单存在、已支付且尚未出餐。"""
        if order is None:
            return False, "order_not_verified"
        payment_status = str(order.get("paymentStatus") or order.get("payment_status") or "").upper()
        fulfillment = order_status(order).upper()
        logistics = logistics_status_from_order(order).upper()
        if payment_status and payment_status != "PAID":
            return False, "payment_not_paid"
        if fulfillment not in {"PAID_PENDING_SHIPMENT", "PENDING_SHIPMENT"} or logistics not in {"NOT_SHIPPED", "UNKNOWN"}:
            return False, "order_already_shipped_or_not_eligible"
        return True, "eligible"

    @staticmethod
    def _append_node(state: RefundApprovalState, node: str) -> list[str]:
        """向 node_history 追加当前节点名，用于对外暴露图的执行轨迹。"""
        return [*state.get("node_history", []), node]

    def _validate_order_fact(self, state: RefundApprovalState) -> dict[str, Any]:
        """状态机首节点：确认订单事实是否已核实；未核实只标记人工复核，不凭空补事实。"""
        log_runtime_event("WORKFLOW_NODE", "退单工作流已校验订单事实", highlight=True, node="validate_order_fact", verified=state.get("order") is not None)
        return {
            "order_fact_status": "verified" if state.get("order") is not None else "manual_review_required",
            "node_history": self._append_node(state, "validate_order_fact"),
        }

    def _attach_refund_policy(self, state: RefundApprovalState) -> dict[str, Any]:
        """从引用元数据提取 policy_id，把退单话术绑定到可追溯的政策依据。"""
        policy_ids = [
            str((citation.metadata or {}).get("policy_id"))
            for citation in state.get("citations", [])
            if (citation.metadata or {}).get("policy_id")
        ]
        log_runtime_event("WORKFLOW_NODE", "退单工作流已挂接政策依据", highlight=True, node="attach_refund_policy", policy_ids=policy_ids)
        return {
            "policy_ids": policy_ids,
            "node_history": self._append_node(state, "attach_refund_policy"),
        }

    def _pause_for_human_approval(self, state: RefundApprovalState) -> dict[str, Any]:
        """末节点：生成 HITL checkpoint（冻结用户/订单/物流事实）并暂停等待人工审批，绝不自动执行退单。"""
        workflow = build_refund_workflow_checkpoint(
            request=state["request"],
            order=state.get("order"),
            order_id=state.get("order_id"),
            citations=state.get("citations", []),
        )
        log_runtime_event("WORKFLOW_NODE", "退单工作流已保存 Checkpoint 并暂停等待人工审批", highlight=True, node="pause_for_human_approval", workflow_id=workflow["workflow_id"], approval_id=workflow["approval_id"])
        node_history = self._append_node(state, "pause_for_human_approval")
        workflow.update(
            {
                "used_langgraph": True,
                "graph_name": self.graph_name,
                "current_node": "pause_for_human_approval",
                "node_history": node_history,
                "order_fact_status": state.get("order_fact_status"),
                "policy_ids": state.get("policy_ids", []),
            }
        )
        return {"workflow": workflow, "node_history": node_history}


REFUND_APPROVAL_GRAPH = RefundApprovalGraph()


class ReceivedReturnState(TypedDict, total=False):
    """送达后退单 StateGraph 的共享状态：记录资格判定、签收天数与细分拒绝原因。"""

    order: dict[str, Any]
    order_id: str
    eligible: bool
    reason: str
    signed_days: int | None
    return_reason: str | None
    citations: list[Citation]
    policy_ids: list[str]
    node_history: list[str]
    workflow: dict[str, Any]


class ReceivedReturnGraph:
    """送达后退单只做资格准备，不自动提交或批准退单。"""

    graph_name = "received_return_graph"

    def __init__(self) -> None:
        """装配三个节点：校验送达状态 → 检查退单窗口 → 停在提交前边界。"""
        graph = StateGraph(ReceivedReturnState)
        graph.add_node("validate_received_order", self._validate_received_order)
        graph.add_node("check_return_window", self._check_return_window)
        graph.add_node("stop_before_return_submission", self._stop_before_submission)
        graph.set_entry_point("validate_received_order")
        graph.add_edge("validate_received_order", "check_return_window")
        graph.add_edge("check_return_window", "stop_before_return_submission")
        graph.add_edge("stop_before_return_submission", END)
        self.compiled_graph = graph.compile()

    def run(self, order: dict[str, Any], *, return_reason: str | None, citations: list[Citation]) -> dict[str, Any]:
        """运行送达后退单资格图，返回只做资格准备、不自动提交或批准的 workflow 摘要。"""
        result = self.compiled_graph.invoke(
            {
                "order": order,
                "order_id": str(order.get("orderNo") or order.get("order_id")),
                "return_reason": return_reason,
                "citations": citations,
                "node_history": [],
            }
        )
        return result["workflow"]

    @staticmethod
    def _nodes(state: ReceivedReturnState, node: str) -> list[str]:
        """向 node_history 追加当前节点名，用于对外暴露图的执行轨迹。"""
        return [*state.get("node_history", []), node]

    def _validate_received_order(self, state: ReceivedReturnState) -> dict[str, Any]:
        """校验订单是否已送达/签收；未送达直接判定不具备退单资格。"""
        status = order_status(state["order"]).upper()
        received = status in {"DELIVERED", "SIGNED", "COMPLETED"}
        log_runtime_event("WORKFLOW_NODE", "送达后退单工作流已校验订单状态", highlight=True, node="validate_received_order", status=status, received=received)
        return {
            "eligible": received,
            "reason": "order_received" if received else "order_not_received",
            "node_history": self._nodes(state, "validate_received_order"),
        }

    def _check_return_window(self, state: ReceivedReturnState) -> dict[str, Any]:
        """检查签收是否在 7 天窗口内、餐品是否可退、退单原因是否齐全，并给出细分失败原因。"""
        order = state["order"]
        raw_signed_at = order.get("deliveredAt") or order.get("signedAt") or order.get("signed_date")
        signed_days: int | None = None
        if raw_signed_at:
            try:
                signed_days = (fixed_today() - datetime.fromisoformat(str(raw_signed_at).replace("Z", "+00:00")).date()).days
            except ValueError:
                signed_days = None
        returnable = order.get("returnable")
        if returnable is None:
            item_returnability = [
                item.get("returnable")
                for item in order.get("items", [])
                if isinstance(item, dict)
            ]
            if item_returnability and all(value is True for value in item_returnability):
                returnable = True
            elif any(value is False for value in item_returnability):
                returnable = False
        has_reason = bool(state.get("return_reason"))
        eligible = bool(state.get("eligible")) and returnable is True and signed_days is not None and 0 <= signed_days <= 7 and has_reason
        if not state.get("eligible"):
            reason = "order_not_received"
        elif returnable is False:
            reason = "product_not_returnable"
        elif returnable is not True:
            reason = "product_returnability_unknown"
        elif signed_days is None:
            reason = "signed_time_missing"
        elif signed_days < 0:
            reason = "signed_time_in_future"
        elif signed_days > 7:
            reason = "return_window_expired"
        elif not has_reason:
            reason = "return_reason_missing"
        else:
            reason = "eligible_for_application"
        log_runtime_event("WORKFLOW_NODE", "送达后退单窗口与餐品属性检查完成", highlight=True, node="check_return_window", eligible=eligible, reason=reason, signed_days=signed_days)
        return {
            "eligible": eligible,
            "reason": reason,
            "signed_days": signed_days,
            "node_history": self._nodes(state, "check_return_window"),
        }

    def _stop_before_submission(self, state: ReceivedReturnState) -> dict[str, Any]:
        """终点节点：只产出资格结论与证据清单，停在提交前边界，不代用户提交退单。"""
        eligible = bool(state.get("eligible"))
        nodes = self._nodes(state, "stop_before_return_submission")
        policy_ids = [
            str((citation.metadata or {}).get("policy_id"))
            for citation in state.get("citations", [])
            if (citation.metadata or {}).get("policy_id")
        ]
        workflow = {
            "workflow_id": f"return-{state['order_id']}",
            "workflow_type": "received_return",
            "used_langgraph": True,
            "graph_name": self.graph_name,
            "current_node": "stop_before_return_submission",
            "node_history": nodes,
            "status": "paused" if eligible else "blocked",
            "pending_action": "prepare_return_application" if eligible else "explain_boundary",
            "eligibility_status": "eligible_for_application" if eligible else "not_eligible",
            "eligibility_reason": state.get("reason"),
            "signed_days": state.get("signed_days"),
            "return_reason": state.get("return_reason"),
            "policy_ids": policy_ids,
            "evidence_checklist": ["订单状态", "配送状态", "售后政策依据", "送达时间", "餐品可退属性", "退单原因"],
            "needs_human_approval": eligible,
        }
        log_runtime_event("WORKFLOW_NODE", "送达后退单流程已停在提交前边界", highlight=True, node="stop_before_return_submission", status=workflow["status"], pending_action=workflow["pending_action"])
        return {"workflow": workflow, "node_history": nodes}


RECEIVED_RETURN_GRAPH = ReceivedReturnGraph()
