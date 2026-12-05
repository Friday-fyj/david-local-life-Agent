# -*- coding: utf-8 -*-
"""RAG 检索命中率 A/B 实验 v2：扩充语料版。

与 v1 的区别：通过 monkeypatch 把索引指向 TEMP 下的扩充语料（生产知识文件不动），
语料含 8 个业务 policy 文档 + 6 个干扰文档（misc 域，路由不可达）。
before：原始问题 -> 纯向量 top-k（无路由/改写/关键词）
after ：retrieve_knowledge 完整管线（路由限定知识域 + 查询改写 + 双路召回 + 融合重排）
命中：期望 policy_id 进入 top-k；同时记录 hit@1。
Batch A = v1 原 20 题（可比性），Batch B = 10 个区分度问题（同义改写/跨域混淆/干扰域目标）。
"""
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]
CORPUS_DIR = Path(__file__).resolve().parent / "rag_ab_corpus"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(REPO_ROOT))

import rag.documents as rd  # noqa: E402
import rag.hybrid_retrieval as hr  # noqa: E402

# 注入实验语料（仅本进程生效，生产文件与后端服务不受影响）
rd.KNOWLEDGE_DIR = CORPUS_DIR
hr.KNOWLEDGE_DIR = CORPUS_DIR
hr.KNOWLEDGE_FILES = tuple(sorted(p.name for p in CORPUS_DIR.glob("*.md")))
hr.reset_hybrid_index_and_cache()

BATCH_A = [
    ("我刚付了款但商家还没开始做，这单能退吗？", "refund_request", "refund_before_shipping"),
    ("骑手还没来取餐，我不想要了，怎么退钱？", "refund_request", "refund_before_shipping"),
    ("订单还没出餐，帮我申请退款", "refund_request", "refund_before_shipping"),
    ("外卖还没做好，取消订单退钱可以吗", "refund_request", "refund_before_shipping"),
    ("点完外卖多久能开电子发票？", "faq_query", "invoice_issue"),
    ("发票在哪里下载？", "faq_query", "invoice_issue"),
    ("订单完成后多久可以拿到发票？", "faq_query", "invoice_issue"),
    ("怎么查看和下载电子发票？", "faq_query", "invoice_issue"),
    ("电子发票抬头填错了，开具前还能修改吗？", "faq_query", "invoice_title_update"),
    ("发票已经开出来了，抬头写错了怎么办？", "faq_query", "invoice_title_update"),
    ("开票之前能改发票抬头吗？", "faq_query", "invoice_title_update"),
    ("发票信息填错了想改一下抬头", "faq_query", "invoice_title_update"),
    ("618 大促外卖满减和金卡会员券能不能叠加？", "promotion_query", "promotion_618_stack_rule"),
    ("满 40 减 8 可以和会员券一起用吗？", "promotion_query", "promotion_618_stack_rule"),
    ("大促的满减券能重复叠加使用吗？", "promotion_query", "promotion_618_stack_rule"),
    ("618 活动期间满减和其他优惠可以叠券吗", "promotion_query", "promotion_618_stack_rule"),
    ("金卡会员怎么领平台会员券？", "promotion_query", "member_coupon_gold_rule"),
    ("会员券过期了还能用吗？", "promotion_query", "member_coupon_gold_rule"),
    ("会员券能转让给别人吗？", "promotion_query", "member_coupon_gold_rule"),
    ("优惠券的使用有什么限制？", "promotion_query", "member_coupon_gold_rule"),
]

BATCH_B = [
    ("用支付宝付的钱，退款会退回哪里？多久到账？", "refund_request", "refund_arrival_time"),
    ("骑手正在送餐，我地址填错了还能退单吗？", "refund_request", "refund_while_shipping"),
    ("外卖洒了，签收超过 7 天了还能申请退单吗？", "return_request", "return_after_delivery"),
    ("优惠券退款之后还能不能再用？", "refund_request", "refund_coupon_rule"),
    ("增值税专用发票怎么开？", "faq_query", "invoice_type_rule"),
    ("发票抬头写公司名称需要提供什么信息？", "faq_query", "invoice_title_content"),
    ("金卡和银卡会员的权益有什么区别？", "promotion_query", "member_level_benefits"),
    ("消费积分什么时候会清零？", "promotion_query", "member_points_rule"),
    ("配送费是怎么计算的？", "product_query", "delivery_fee_rule"),
    ("到店用餐可以自带酒水吗？", "product_query", "dine_in_rule"),
]

TOP_K = 4
RERANK_TOP_K = 10  # 精排路线：先放宽召回到 10，再由 reranker 精排取 4


def rerank(query: str, documents: list[str]) -> list[float]:
    """调用硅基流动 rerank 接口，返回每个候选的 relevance_score（顺序与输入一致）。"""
    import os

    import httpx

    base_url = os.getenv("AGENT_RAG_RERANK_BASE_URL") or os.getenv("AGENT_OPENAI_BASE_URL")
    model = os.getenv("AGENT_RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    api_key = os.getenv("AGENT_OPENAI_API_KEY")
    resp = httpx.post(
        f"{base_url.rstrip('/')}/rerank",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "query": query, "documents": documents, "return_documents": False},
        timeout=30,
    )
    resp.raise_for_status()
    scores = [0.0] * len(documents)
    for item in resp.json()["results"]:
        scores[item["index"]] = float(item.get("relevance_score", 0.0))
    return scores


def run_batch(index, batch, label):
    """跑完一批问题的三条检索路线（纯向量/完整管线/rerank 精排），统计 hit@1 与 hit@4 并返回逐题明细。"""
    rows = []
    b1 = b4 = a1 = a4 = c1 = c4 = 0
    for question, intent, expected in batch:
        # 路线一：原始问题 -> 纯向量 top-4
        before_ids = [
            str(doc.metadata["policy_id"])
            for doc, _s in index.vector_store.similarity_search_with_score(question, k=TOP_K)
        ]
        # 路线二：路由 + 改写 + 双路召回 + 规则融合排序 -> top-4
        # 检索缓存 key 不含 top_k，清掉避免路线三的 top-10 召回拿到路线二的缓存结果
        hr.RAG_RETRIEVAL_CACHE.clear()
        result = hr.retrieve_knowledge(question, intent, top_k=TOP_K)
        after_ids = [str(c.metadata["policy_id"]) for c in result.citations]
        # 路线三：先按路线二放宽召回到 top-10，再用 cross-encoder reranker 精排取 top-4
        hr.RAG_RETRIEVAL_CACHE.clear()
        recall = hr.retrieve_knowledge(question, intent, top_k=RERANK_TOP_K)
        rerank_input = [c.snippet for c in recall.citations]
        if rerank_input:
            scores = rerank(question, rerank_input)
            ranked = sorted(zip(recall.citations, scores), key=lambda pair: pair[1], reverse=True)
            rerank_ids = [str(c.metadata["policy_id"]) for c, _s in ranked[:TOP_K]]
        else:
            rerank_ids = []
        hit_b1, hit_b4 = before_ids[:1] == [expected], expected in before_ids
        hit_a1, hit_a4 = after_ids[:1] == [expected], expected in after_ids
        hit_c1, hit_c4 = rerank_ids[:1] == [expected], expected in rerank_ids
        b1 += hit_b1; b4 += hit_b4; a1 += hit_a1; a4 += hit_a4; c1 += hit_c1; c4 += hit_c4
        rows.append({
            "question": question, "intent": intent, "expected": expected,
            "before_top4": before_ids, "after_top4": after_ids, "rerank_top4": rerank_ids,
            "before_hit1": hit_b1, "before_hit4": hit_b4,
            "after_hit1": hit_a1, "after_hit4": hit_a4,
            "rerank_hit1": hit_c1, "rerank_hit4": hit_c4,
        })
    n = len(batch)
    summary = {
        "batch": label, "total": n,
        "before_hit1": f"{b1}/{n}", "before_hit4": f"{b4}/{n}",
        "after_hit1": f"{a1}/{n}", "after_hit4": f"{a4}/{n}",
        "rerank_hit1": f"{c1}/{n}", "rerank_hit4": f"{c4}/{n}",
        "before_rate1": f"{b1 / n:.0%}", "after_rate1": f"{a1 / n:.0%}", "rerank_rate1": f"{c1 / n:.0%}",
        "before_rate4": f"{b4 / n:.0%}", "after_rate4": f"{a4 / n:.0%}", "rerank_rate4": f"{c4 / n:.0%}",
        "rows": rows,
    }
    print(f"[{label}] hit@1 {summary['before_hit1']} -> {summary['after_hit1']} -> {summary['rerank_hit1']} | "
          f"hit@4 {summary['before_hit4']} ({summary['before_rate4']}) -> {summary['after_hit4']} ({summary['after_rate4']})"
          f" -> {summary['rerank_hit4']} ({summary['rerank_rate4']})")
    return summary


def main():
    """构建实验索引，依次运行 A/B 两批问题的检索命中率对比，并把汇总结果写入 JSON 文件。"""
    index, _ = hr.get_knowledge_index()
    print(f"index_version={index.version} docs={len(hr.KNOWLEDGE_FILES)} chunks={len(index.documents)} "
          f"embedding={index.embedding_mode}")
    summaries = [run_batch(index, BATCH_A, "A-原20题"), run_batch(index, BATCH_B, "B-区分度10题")]
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR / "rag_hitrate_ab_v2_result.json"
    out.write_text(json.dumps({
        "index_version": index.version,
        "chunk_count": len(index.documents),
        "embedding": index.embedding_mode,
        "summaries": summaries,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
