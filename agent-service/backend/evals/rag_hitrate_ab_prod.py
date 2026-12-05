# -*- coding: utf-8 -*-
"""RAG 检索命中率 A/B 实验：纯向量 top-k（before） vs 项目完整管线（after）。

before：原始问题 -> 向量召回 top-k（无路由、无查询改写、无关键词兜底）
after ：retrieve_knowledge 完整管线（路由限定知识域 + 查询改写 + 向量/关键词双路召回 + 融合重排）
命中定义：期望的 policy_id 出现在返回的 top-k 候选里；同时记录 hit@1 与 hit@4。
"""
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(REPO_ROOT))

from rag.hybrid_retrieval import (  # noqa: E402
    get_knowledge_index,
    retrieve_knowledge,
)

# 20 个测试问题：每个 policy 各 4 题，覆盖直问与口语变体
QUESTIONS = [
    # refund_before_shipping
    ("我刚付了款但商家还没开始做，这单能退吗？", "refund_request", "refund_before_shipping"),
    ("骑手还没来取餐，我不想要了，怎么退钱？", "refund_request", "refund_before_shipping"),
    ("订单还没出餐，帮我申请退款", "refund_request", "refund_before_shipping"),
    ("外卖还没做好，取消订单退钱可以吗", "refund_request", "refund_before_shipping"),
    # invoice_issue
    ("点完外卖多久能开电子发票？", "faq_query", "invoice_issue"),
    ("发票在哪里下载？", "faq_query", "invoice_issue"),
    ("订单完成后多久可以拿到发票？", "faq_query", "invoice_issue"),
    ("怎么查看和下载电子发票？", "faq_query", "invoice_issue"),
    # invoice_title_update
    ("电子发票抬头填错了，开具前还能修改吗？", "faq_query", "invoice_title_update"),
    ("发票已经开出来了，抬头写错了怎么办？", "faq_query", "invoice_title_update"),
    ("开票之前能改发票抬头吗？", "faq_query", "invoice_title_update"),
    ("发票信息填错了想改一下抬头", "faq_query", "invoice_title_update"),
    # promotion_618_stack_rule
    ("618 大促外卖满减和金卡会员券能不能叠加？", "promotion_query", "promotion_618_stack_rule"),
    ("满 40 减 8 可以和会员券一起用吗？", "promotion_query", "promotion_618_stack_rule"),
    ("大促的满减券能重复叠加使用吗？", "promotion_query", "promotion_618_stack_rule"),
    ("618 活动期间满减和其他优惠可以叠券吗", "promotion_query", "promotion_618_stack_rule"),
    # member_coupon_gold_rule
    ("金卡会员怎么领平台会员券？", "promotion_query", "member_coupon_gold_rule"),
    ("会员券过期了还能用吗？", "promotion_query", "member_coupon_gold_rule"),
    ("会员券能转让给别人吗？", "promotion_query", "member_coupon_gold_rule"),
    ("优惠券的使用有什么限制？", "promotion_query", "member_coupon_gold_rule"),
]

TOP_K = 4


def main() -> None:
    """在生产知识库索引上对比纯向量与完整检索管线的 hit@1/hit@4，结果落盘到 results 目录。"""
    index, _ = get_knowledge_index()
    print(f"index_version={index.version} chunks={len(index.documents)} embedding={index.embedding_mode}")

    rows = []
    before_hit1 = before_hit4 = after_hit1 = after_hit4 = 0

    for question, intent, expected in QUESTIONS:
        # before：纯向量 top-k，原始问题，无路由/改写/关键词
        before_ids = [
            str(doc.metadata["policy_id"])
            for doc, _score in index.vector_store.similarity_search_with_score(question, k=TOP_K)
        ]

        # after：完整管线（路由 + 改写 + 双路召回 + 融合重排）
        result = retrieve_knowledge(question, intent, top_k=TOP_K)
        after_ids = [str(c.metadata["policy_id"]) for c in result.citations]

        b1, b4 = (before_ids[:1] == [expected]), expected in before_ids
        a1, a4 = (after_ids[:1] == [expected]), expected in after_ids
        before_hit1 += b1
        before_hit4 += b4
        after_hit1 += a1
        after_hit4 += a4
        rows.append({
            "question": question,
            "expected": expected,
            "before_top4": before_ids,
            "after_top4": after_ids,
            "before_hit1": b1, "before_hit4": b4,
            "after_hit1": a1, "after_hit4": a4,
        })

    total = len(QUESTIONS)
    summary = {
        "total": total,
        "before_hit1": before_hit1, "before_hit4": before_hit4,
        "after_hit1": after_hit1, "after_hit4": after_hit4,
        "before_rate4": f"{before_hit4 / total:.0%}",
        "after_rate4": f"{after_hit4 / total:.0%}",
        "before_rate1": f"{before_hit1 / total:.0%}",
        "after_rate1": f"{after_hit1 / total:.0%}",
        "rows": rows,
    }
    out = RESULTS_DIR / "rag_hitrate_v1_5chunk_strong.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"hit@1: {before_hit1}/{total} -> {after_hit1}/{total}")
    print(f"hit@4: {before_hit4}/{total} ({before_hit4/total:.0%}) -> {after_hit4}/{total} ({after_hit4/total:.0%})")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
