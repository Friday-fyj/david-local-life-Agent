# 大卫本地生活 —— 智能客服 Agent 后端

面向外卖/到店顾客的智能客服 Agent 服务：以真实大模型驱动路由与话术生成，用 Tool 获取实时业务事实，用可引用的 RAG 回答平台规则，用 Workflow / HITL 管控高风险售后动作（退单 / 赔付），并内置公开审计 Trace 与 19 条边界回归评测。

## 架构

FastAPI + LangChain / LangGraph 单体服务，业务对象是外卖顾客和到店顾客：订单物流对应外卖订单与骑手配送轨迹，退款审批对应退单/赔付审批，知识库覆盖商家规则、配送范围和活动规则。Tool、RAG、Workflow/HITL、Resume、降级和安全拒绝统一收敛在同一个聊天入口里。

## 核心能力

| 能力 | 说明 |
|---|---|
| 智能路由 | 大模型生成结构化 RoutePlan 候选，服务端策略白名单收敛，规则兜底 |
| Tool 调用 | 外卖订单详情、骑手配送轨迹、餐品余量、退款进度等实时事实查询 |
| RAG | 退单赔付/发票/活动/会员规则问答：Query Rewrite + 向量/关键词双路召回 → 证据阈值 → 轻量重排 → Citation 引用；低置信兜底转人工，拒绝编造 |
| Workflow / HITL | 高风险退单走 LangGraph 显式状态机，暂停在人工审批节点；checkpoint 冻结订单/物流/赔付窗口等关键事实，恢复时先做 business_recheck 复核，事实漂移即阻断 |
| 可观测性 | 公开 Trace 事件流、隐藏推理保护、工具 Observation 脱敏摘要、Prompt 注入检测 |
| 评测 | 19 条固定回归场景，同时断言正向行为与禁止性行为 |

## 目录结构

```
david-local-life-agent/
├── agent-service/               # FastAPI Agent 服务（端口 8000）
│   ├── backend/                 # 全部业务代码：agents / api / rag / workflows / tools / safety / evals ...
│   └── README.md                # 后端模块说明
├── agent_runtime/               # 运行时日志与观测组件（agent-service 的依赖）
├── requirements.txt
└── .env.example                 # 模型配置模板（复制为 .env 后填入你的 Key）
```

## 启动步骤

### 1. 配置模型 Key

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，把 `AGENT_OPENAI_API_KEY` 换成你自己的模型平台 Key（默认按硅基流动 OpenAI 兼容接口预填）。`.env` 已被 `.gitignore` 排除，不会提交到仓库。

### 2. 安装依赖并启动

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

cd agent-service\backend
python main.py
```

Agent 服务地址：`http://127.0.0.1:8000`（接口文档：`/docs`）。

### 3. 业务事实来源

Tool 的实时事实（订单、骑手轨迹、退款进度）默认从商家业务后端 `http://127.0.0.1:8081` 获取，可用环境变量 `ECOMMERCE_BASE_URL` 指向任意兼容实现。没有业务后端时，可临时设置 `AGENT_OFFLINE_FACTS=1` 使用与种子数据一致的离线镜像做本地验证。

## 验证：运行回归评测

```bash
curl -s -X POST http://127.0.0.1:8000/eval/run -H "Content-Type: application/json" -d "{}"
```

返回 `passed: 19, failed: 0` 表示全链路正常（答案、Tool 调用、RAG citation、Trace、session_state、HITL 审批恢复都会被检查）。

## 设计边界

- 最终版支持真实大模型调用；没有配置模型 Key 时，非 RAG 路径会用规则路由和确定性话术兜底。RAG 路径不会静默伪造语义检索，离线测试需显式设置 `AGENT_OFFLINE_RAG=1` 才使用本地字符向量。
- 高风险退单只记录审批结果与状态流转，不执行真实资金退款。
- 全链路只记录公开审计事件：手机号/地址等 PII、内部异常堆栈和隐藏推理不会写入 Trace。
