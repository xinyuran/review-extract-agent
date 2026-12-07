"""Run fixed, parameterized analytical queries; the model never supplies SQL."""
from __future__ import annotations

from typing import Iterable, Optional

from .contracts import ASPECTS, review_key, validate_facts, validate_plan, validate_reviews


def compare_products(
    rows: list[dict],
    results: dict,
    plan: dict,
    *,
    allowed_aspects: Optional[Iterable[str]] = ASPECTS,
    allow_single_product: bool = False,
) -> dict:
    import duckdb

    rows = validate_reviews(rows)
    validate_plan(
        plan,
        rows,
        allowed_aspects=allowed_aspects,
        allow_single_product=allow_single_product,
    )
    if plan["status"] != "ready":
        raise ValueError("只有 ready 计划可以执行查询")
    selected = [row for row in rows if row["product_id"] in plan["product_ids"]]
    if set(results) != {review_key(row) for row in selected}:
        raise ValueError("抽取结果覆盖与已选评论不一致")
    if any(result["status"] not in ("ok", "excluded") for result in results.values()):
        raise ValueError("仍有未处理的抽取失败，不能生成报告")
    fields = ("aspect", "polarity", "target", "opinion", "condition", "quote")
    plan_aspects = plan["aspects"]
    for row in selected:
        result = results[review_key(row)]
        if result["status"] == "ok":
            verified = validate_facts(
                row,
                {"facts": [{key: fact[key] for key in fields} for fact in result["facts"]]},
                allowed_aspects=allowed_aspects,
            )
            if verified != result["facts"]:
                raise ValueError("事实元数据或原文位置与源评论不一致")
    con = duckdb.connect(":memory:", config={"enable_external_access": "false"})
    try:
        con.execute("CREATE TABLE reviews(product_id VARCHAR, review_id VARCHAR, status VARCHAR)")
        con.executemany(
            "INSERT INTO reviews VALUES (?, ?, ?)",
            [(row["product_id"], row["review_id"], results[review_key(row)]["status"]) for row in selected],
        )
        con.execute("""CREATE TABLE facts(product_id VARCHAR, review_id VARCHAR, aspect VARCHAR,
                    polarity VARCHAR, target VARCHAR, opinion VARCHAR, condition_text VARCHAR,
                    quote VARCHAR, start_pos INTEGER, end_pos INTEGER, source VARCHAR, fact_id VARCHAR)""")
        facts = [fact for result in results.values() if result["status"] == "ok" for fact in result["facts"]]
        if facts:
            con.executemany(
                "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(f["product_id"], f["review_id"], f["aspect"], f["polarity"], f["target"],
                  f["opinion"], f["condition"], f["quote"], f["start"], f["end"], f["source"], f["fact_id"])
                 for f in facts],
            )
        groups = []
        polarized_groups = []
        for product in plan["product_ids"]:
            total, analyzed = con.execute(
                """SELECT count(*), count(*) FILTER (WHERE status = 'ok')
                   FROM reviews WHERE product_id = ?""",
                [product],
            ).fetchone()
            for aspect in plan_aspects:
                counts = con.execute(
                    """SELECT count(DISTINCT review_id),
                        count(DISTINCT review_id) FILTER (WHERE polarity = 'negative'),
                        count(DISTINCT review_id) FILTER (WHERE polarity = 'positive'),
                        count(DISTINCT review_id) FILTER (WHERE polarity = 'neutral')
                        FROM facts WHERE product_id = ? AND aspect = ? AND target = 'reviewed_product'""",
                    [product, aspect],
                ).fetchone()
                evidence_cursor = con.execute(
                    """SELECT product_id, review_id, polarity, opinion, condition_text AS condition,
                        quote, start_pos AS start, end_pos AS end, source, fact_id
                        FROM facts WHERE product_id = ? AND aspect = ? AND target = 'reviewed_product'
                        ORDER BY review_id, start_pos, fact_id""",
                    [product, aspect],
                )
                columns = [description[0] for description in evidence_cursor.description]
                evidence = [dict(zip(columns, row)) for row in evidence_cursor.fetchall()]
                # shortcut: group literal conditions; normalize synonyms only with labeled equivalence data.
                conditions = con.execute(
                    """SELECT condition_text, count(DISTINCT review_id) FROM facts
                        WHERE product_id = ? AND aspect = ? AND target = 'reviewed_product' AND polarity = 'negative'
                        GROUP BY condition_text ORDER BY count(DISTINCT review_id) DESC, condition_text""",
                    [product, aspect],
                ).fetchall()
                group_entry = {
                    "product_id": product,
                    "aspect": aspect,
                    "total_reviews": total,
                    "analyzed_reviews": analyzed,
                    "excluded_reviews": total - analyzed,
                    "mention_reviews": counts[0],
                    "negative_reviews": counts[1],
                    "positive_reviews": counts[2],
                    "neutral_reviews": counts[3],
                    "negative_share_of_analyzed": counts[1] / analyzed if analyzed else None,
                    "evidence_status": "observed" if counts[0] else "no_observed_evidence",
                    "evidence": evidence,
                    "negative_conditions": [
                        {"condition": condition, "review_count": count}
                        for condition, count in conditions
                    ],
                }
                groups.append(group_entry)
                if counts[1] > 0 and counts[2] > 0:
                    polarized_groups.append({
                        "product_id": product,
                        "aspect": aspect,
                        "positive_reviews": counts[2],
                        "negative_reviews": counts[1],
                    })
        ignored = sum(fact["target"] != "reviewed_product" for fact in facts)
        review_texts = {review_key(row): row["text"] for row in selected}
        return {
            "groups": groups,
            "polarized_groups": polarized_groups,
            "review_texts": review_texts,
            "ignored_other_or_uncertain_target_facts": ignored,
            "complete_coverage": all(result["status"] == "ok" for result in results.values()),
        }
    finally:
        con.close()


def render_report(state: dict) -> str:
    """Render measured counts and verbatim citations without an LLM rewriting them."""
    def escape(value):
        return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "\\|").replace("\n", " ")

    if state.get("status") == "unsupported":
        return "# 暂不支持此分析任务\n\n" + escape(state["plan"]["reason"]) + "\n"
    if state.get("pending_review"):
        return "# 等待人工复核\n\n存在未通过原文合约的抽取结果，尚未生成统计结论。详见 result.json。\n"
    analysis = state["analysis"]
    product_count = len(state.get("plan", {}).get("product_ids", []))
    title = "# 单商品评论深度分析" if product_count == 1 else "# 双商品评论对比" if product_count <= 2 else "# 多商品评论对比"
    lines = [
        title, "", escape(state["question"]), "",
        "运行模式：" + escape(state["backend_mode"]) + "。", "",
        "统计范围仅为本次输入评论。负面占比的分母为已成功分析的评论条数；排除项单列。",
        "同一评论可同时表达正负观点，因此正负中立条数之和可能大于提及条数。未提及不等于不存在问题。", "",
        "| 商品 | 方面 | 输入/已分析/排除 | 提及 | 负面 | 正面 | 中立 | 负面/已分析 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in analysis["groups"]:
        rate = group["negative_share_of_analyzed"]
        share = f"{rate:.1%}" if rate is not None else "不可计算"
        lines.append(
            f"| {escape(group['product_id'])} | {escape(group['aspect'])} | "
            f"{group['total_reviews']}/{group['analyzed_reviews']}/{group['excluded_reviews']} | "
            f"{group['mention_reviews']} | {group['negative_reviews']} | {group['positive_reviews']} | "
            f"{group['neutral_reviews']} | {share} |"
        )
    lines += ["", "## 原文证据与使用条件", "", "下面保留正、负和中立证据；不同评价者的相反体验不自动构成事实矛盾。"]
    if state.get("plan", {}).get("focus") == "conditions":
        lines += ["", "本次重点为使用条件；条件按原文短语分别统计，同义表达尚未合并，各条件条数可能重叠。"]
    elif state.get("plan", {}).get("focus") == "evidence":
        lines += ["", "本次重点为原文核查；下列条目完整保留本次抽取的正面与负面证据。"]
    for group in analysis["groups"]:
        lines += ["", f"### {escape(group['product_id'])} · {escape(group['aspect'])}", ""]
        if not group["evidence"]:
            lines.append("本次成功分析的评论中没有该方面的可引用事实。")
        for condition in group["negative_conditions"]:
            lines.append(f"- 负面条件：{escape(condition['condition'] or '原文未说明')}；涉及 {condition['review_count']} 条评论。")
        for item in group["evidence"]:
            lines.append(
                f"- [{item['polarity']}] {escape(item['review_id'])} · 原文字符 [{item['start']}, {item['end']})："
                f"「{escape(item['quote'])}」；来源：{escape(item['source'])}"
            )
    lines += [
        "", f"未计入当前商品统计的其他对象/对象不明事实：{analysis['ignored_other_or_uncertain_target_facts']} 条。",
        "原文定位只验证引用出处；方面、对象、情感判断是否正确仍需独立语义评测。", "",
    ]
    if state["backend_mode"] == "fixture":
        lines += ["本报告使用合成开发案例的预置事实，仅用于验证工程链路，未调用模型，不代表抽取准确率。", ""]
    return "\n".join(lines)
