---
policy_id: order_change_rule
scene_key: misc
knowledge_domain: misc
knowledge_version: misc-v1
cache_scope: request_only
title: 大卫本地生活订单内容修改规则
score: 0.85
retrieval_stage: pre_retrieval
---
订单支付后、商家接单前，可以取消订单并全额退款；商家已接单或已出餐的订单，不可在平台侧直接修改餐品内容，需要退单后重新下单。
备注、餐具份数、联系方式等附属信息在商家出餐前均可修改，修改后以商家看到的最新备注为准。
订单金额发生变化时（如改价、换购），平台会推送确认通知，未在 5 分钟内确认的修改将自动撤销，订单按原内容继续执行。
