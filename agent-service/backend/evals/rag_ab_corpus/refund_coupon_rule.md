---
policy_id: refund_coupon_rule
scene_key: after_sale_refund
knowledge_domain: after_sale_policy
knowledge_version: refund-policy-v1
cache_scope: public_shared
title: 大卫本地生活退单后的优惠券处理规则
score: 0.88
retrieval_stage: pre_retrieval
---
订单退款时，订单中已使用的平台优惠券会按以下规则处理：全额退款的订单，订单中使用的平台优惠券若仍在有效期内，将自动返还到用户账户，可继续在有效期内使用；若优惠券已过期，返还后不可使用，平台不补偿现金。
部分退款的订单（如只退部分餐品），优惠券一般不予返还，也不按比例折现。
商家券的返还以商家设置为准，平台券和商家券互不影响。返还的优惠券有效期不延长，请在有效期内尽快使用。
