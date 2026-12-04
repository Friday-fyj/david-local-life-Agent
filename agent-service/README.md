# agent-service 后端说明

大卫本地生活智能客服 Agent 的后端服务（FastAPI + LangChain/LangGraph），业务对象是外卖顾客和到店顾客：订单物流对应外卖订单与骑手配送轨迹，退款审批对应退单/赔付审批，知识库覆盖商家规则、配送范围和活动规则。Tool、RAG、Workflow/HITL、Resume、降级和安全拒绝统一收敛在同一个聊天入口里。

## 模块划分

- `api/`：聊天、恢复、Trace 和 Eval 路由；路由只负责接入，不写业务分支。
- `agents/`：综合客服 Agent 编排层，串联 Tool、RAG、Workflow/HITL、降级和安全。
- `models/router_client.py`：真实大模型路由层；配置 `AGENT_OPENAI_API_KEY` 后，由模型生成结构化 RoutePlan 候选，再交给服务端策略收敛。
- `models/answer_client.py`：真实大模型回答层；只基于 Tool Observation、RAG citations、Workflow 状态等受控事实生成最终客服话术。
- `tools/`、`integrations/`：外卖订单详情、骑手配送查询和商家业务后端集成；实时事实由 Tool 和业务后端提供，不由模型推测。
- `rag/`：退单赔付、发票、活动和会员规则的可引用知识片段；活动/会员规则先形成候选池，再用轻量 reranker 重排，保持“候选池 → 重排 → citation”的可观察链路。
- `workflows/`：HITL checkpoint、恢复令牌、冻结字段复核和幂等提交。
- `observability/`、`evals/`：公开 Trace 和回归评测。
- `state/`、`config/`：内存状态与共享运行配置。

## 核心链路

```text
/chat
  -> classify_intent(user_message) 作为回退
  -> route_model_client.plan_route_candidate(...) 生成结构化 RoutePlan 候选
  -> Pydantic 严格校验 + Tool/知识域白名单 + 风险与 Workflow 边界收敛
  -> runtime_context_built / context_built
  -> Tool path / RAG path / Workflow-HITL path / degradation path / security path
  -> answer_model_client.compose_answer(...) 用受控事实生成最终客服话术
  -> trace_store.add(final_answer_generated)
  -> ChatResponse(tool_calls, citations, session_state.workflow, session_state.trace)

/chat/resume
  -> 校验 workflow_id + resume_token
  -> 复核冻结业务事实
  -> 记录人工审批结果
  -> 返回 ChatResumeResponse

/eval/run
  -> 运行 cases.yml 中的回归场景
```

## 关键验证场景

- 骑手配送查询：`SO20260602103000009-a1000009` 必须走 `get_order_detail` 和 `get_order_logistics`。
- 活动/会员规则：618 外卖满减和金卡会员券必须走 RAG + reranker，并返回 `promotion_618_stack_rule`、`member_coupon_gold_rule` 引用，同时在 `session_state.rag` 和公开 trace 里记录重排信号。
- 大模型接入：配置真实 `AGENT_OPENAI_API_KEY` 时，路由模型会输出 8 字段结构化候选，并记录 `candidate_validated`、`candidate_applied` 和最终 `policy_constraints`；未配置或候选无效时保留可运行回退。
- 未出餐退单：`SO20260601090000008-a1000008` 必须进入 workflow，停在 `require_approval`，并返回 `resume_token`。
- 审批恢复：`/chat/resume` 校验 checkpoint、恢复令牌和冻结字段，重复审批保持幂等。
- 综合兜底：配送服务超时走降级转人工，低置信活动规则不编造，安全请求不泄露受保护内容。

## 设计边界

- 最终版支持真实大模型调用；没有配置模型 Key 时，非 RAG 路径会用规则路由和确定性话术兜底。RAG 路径不会静默伪造语义检索，离线测试需显式设置 `AGENT_OFFLINE_RAG=1` 才使用本地字符向量；调试状态会公开当前 embedding 模式。
- 餐品、订单和售后状态默认来自商家业务后端；Tool 参数中的 `fact_source=business_api` 可证明在线事实来源。只有独立设置 `AGENT_OFFLINE_FACTS=1` 时，才允许使用与业务种子完全一致的 `offline_seed_mirror`（外卖订单 + 骑手轨迹 + 餐品数据）。`AGENT_DISABLE_LLM=1` 只禁用模型，不会授权业务镜像，因此在线接口失败不会被镜像数据静默掩盖。
- 普通餐品、订单、FAQ 和活动由模型候选参与规划；退单、赔付、安全和故障降级仍经过确定性规则守卫，因为这些规则承担权限、安全和业务状态机边界，而不是替代自然语言理解。
- FAQ 使用用户原始问题执行 Hybrid RAG，再由知识域、排序分数和证据阈值选择 Citation；公共缓存按索引版本与 `policy_id` 隔离，只保存知识答案，不保存带用户身份的模型最终话术。
- 高风险退单只记录模拟审批结果，不执行真实资金退款。
- 这是演示级项目快照，不是完整生产 FinOps、工单系统、客服质检平台或线上监控平台。

## 启动与验证

```bash
cd agent-service/backend
python main.py
```

启动后，可以用 `/eval/run` 触发 19 条回归场景：

```bash
curl -s -X POST http://127.0.0.1:8000/eval/run -H "Content-Type: application/json" -d "{}"
```

返回里的 `passed` 应为 19，`failed` 应为 0。每次运行会先清空公共知识缓存，从冷态开始按固定顺序执行，因此同进程内重复运行结果一致；评测检查 answer、Tool、RAG citation、Trace、session_state，以及审批恢复 / resume 场景，不只是最终话术。
