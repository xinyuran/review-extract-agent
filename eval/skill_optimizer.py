"""Eval-driven Skill Optimizer (Lite GEPA/DSPy) with strict placeholder & holdout anti-overfitting gates.

Workflow:
  1. Product-stratified deterministic train/val split (never leak val errors into prompt mutation).
  2. Run current Skill on train split and cluster Top-K error_cases (missed/spurious/grounding).
  3. Generate candidate Skill revisions via reflection proposer; reject any broken frontmatter/placeholders.
  4. Score valid candidates on holdout val split; accept only if Val F1 improves >= min_f1_gain,
     grounding rate does not regress, and token growth stays within max_token_growth.
  5. Export candidate file, unified diff, and Markdown report to output_dir without mutating production skills.
"""
from __future__ import annotations

import argparse
from collections import Counter
import difflib
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ..comparison.contracts import review_key, validate_reviews

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def stratified_train_val_split(
    rows: List[dict],
    train_ratio: float = 0.6,
) -> Tuple[List[dict], List[dict]]:
    """Deterministic product-stratified train/val split."""
    if not 0.1 <= float(train_ratio) <= 0.9:
        raise ValueError("train_ratio 必须在 [0.1, 0.9] 范围内")
    by_product: Dict[str, List[dict]] = {}
    for row in rows:
        by_product.setdefault(row["product_id"], []).append(row)

    train_rows: List[dict] = []
    val_rows: List[dict] = []
    for pid in sorted(by_product):
        group = sorted(by_product[pid], key=review_key)
        if len(group) == 1:
            train_rows.extend(group)
            continue
        split_idx = max(1, min(len(group) - 1, int(round(len(group) * train_ratio))))
        train_rows.extend(group[:split_idx])
        val_rows.extend(group[split_idx:])
    return train_rows, val_rows


def cluster_error_cases(
    error_cases: List[dict],
    rows: List[dict],
    max_examples: int = 12,
) -> Dict[str, Any]:
    """Summarize missed/spurious fact errors by aspect, polarity, and target for reflection."""
    by_key = {review_key(r): r for r in rows}
    type_counts: Counter = Counter()
    aspect_counts: Counter = Counter()
    target_counts: Counter = Counter()
    examples: List[Dict[str, Any]] = []

    for err in error_cases:
        etype = str(err.get("error_type", "unknown"))
        type_counts[etype] += 1
        fact = err.get("gold") or err.get("pred") or {}
        if isinstance(fact, dict):
            if fact.get("aspect"):
                aspect_counts[str(fact["aspect"])] += 1
            if fact.get("target"):
                target_counts[str(fact["target"])] += 1
        if len(examples) < max_examples:
            k = err.get("review_key", "")
            examples.append({
                "review_key": k,
                "error_type": etype,
                "text_excerpt": (by_key.get(k, {}).get("text", ""))[:220],
                "fact": fact,
            })

    return {
        "total_errors": len(error_cases),
        "by_error_type": dict(type_counts),
        "by_aspect": dict(aspect_counts.most_common(10)),
        "by_target": dict(target_counts),
        "examples": examples,
    }


def extract_placeholders(skill_text: str) -> set[str]:
    return set(_PLACEHOLDER_RE.findall(skill_text or ""))


def validate_candidate_skill(original_text: str, candidate_text: str) -> Tuple[bool, List[str]]:
    """Ensure candidate Skill preserves YAML frontmatter, system/user sections, and all placeholders."""
    errors: List[str] = []
    text = (candidate_text or "").strip()
    if not text.startswith("---"):
        errors.append("缺少 YAML Frontmatter 起始标记 '---'")
    else:
        parts = text.split("---", 2)
        if len(parts) < 3 or "name:" not in parts[1]:
            errors.append("YAML Frontmatter 结构损坏或缺少 name 字段")

    if "## system" not in text:
        errors.append("缺少 '## system' 段落")
    if "## user" not in text:
        errors.append("缺少 '## user' 段落")

    orig_vars = extract_placeholders(original_text)
    cand_vars = extract_placeholders(text)
    missing = sorted(orig_vars - cand_vars)
    if missing:
        errors.append(f"丢失必要占位符变量: {missing}")

    return len(errors) == 0, errors


def evaluate_holdout_gate(
    baseline_val: Dict[str, Any],
    candidate_val: Dict[str, Any],
    *,
    min_f1_gain: float = 0.01,
    max_token_growth: float = 0.15,
) -> Dict[str, Any]:
    """Strict anti-overfitting gate on holdout val split."""
    base_f1 = float(baseline_val.get("review_level_f1", baseline_val.get("f1", 0.0)))
    cand_f1 = float(candidate_val.get("review_level_f1", candidate_val.get("f1", 0.0)))
    f1_delta = round(cand_f1 - base_f1, 4)

    base_ground = float(baseline_val.get("grounding_rate", 1.0))
    cand_ground = float(candidate_val.get("grounding_rate", 1.0))

    base_tokens = max(1, int(baseline_val.get("total_tokens", 1)))
    cand_tokens = int(candidate_val.get("total_tokens", base_tokens))
    token_growth = round((cand_tokens - base_tokens) / base_tokens, 4)

    reasons: List[str] = []
    if f1_delta < min_f1_gain:
        reasons.append(f"Val F1 增益不足 ({f1_delta:+.4f} < {min_f1_gain:+.4f})")
    if cand_ground < base_ground:
        reasons.append(f"原文定位率回退 ({cand_ground:.4f} < {base_ground:.4f})")
    if token_growth > max_token_growth:
        reasons.append(f"Token 增幅超限 ({token_growth:+.1%} > {max_token_growth:+.1%})")

    return {
        "accepted": len(reasons) == 0,
        "f1_delta": f1_delta,
        "grounding_delta": round(cand_ground - base_ground, 4),
        "token_growth": token_growth,
        "reasons": reasons,
    }


def render_unified_diff(original_text: str, candidate_text: str, filename: str = "comparison_facts.skill.md") -> str:
    diff_lines = difflib.unified_diff(
        original_text.splitlines(keepends=True),
        candidate_text.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
    )
    return "".join(diff_lines)


def default_llm_proposer(
    llm_service,
    original_skill_text: str,
    error_summary: Dict[str, Any],
    num_candidates: int = 2,
) -> List[Dict[str, str]]:
    """Ask Agent LLM to propose one focused Skill edit per call to avoid long-JSON truncation."""
    focuses = [
        "重点降低漏抽率（missed_fact）：在不放宽原文逐字引用合约的前提下，补充对隐性/口语化/多方面并列表达的识别提示。",
        "重点提升精准度与对象消歧（spurious_fact / target）：明确区分本商品与旧款/竞品，避免误抽无关宣传或重复片段。",
        "重点优化条件触发（condition）与引用边界（quote）完整性，减少短句不唯一报错。",
    ]
    candidates: List[Dict[str, str]] = []
    compact_errors = {
        "total_errors": error_summary.get("total_errors", 0),
        "by_error_type": error_summary.get("by_error_type", {}),
        "by_aspect": error_summary.get("by_aspect", {}),
        "by_target": error_summary.get("by_target", {}),
        "examples": (error_summary.get("examples") or [])[:6],
    }

    for i in range(max(1, int(num_candidates))):
        focus = focuses[i % len(focuses)]
        system_prompt = (
            "你是资深 AI Prompt/Harness 工程师。请根据训练集错题诊断，对现有 Skill 模板提出 1 个精准、克制的改进版本。\n"
            "严格要求：\n"
            "1. 必须完整保留 YAML Frontmatter、## system、## user 以及所有 {{...}} 占位符变量；\n"
            "2. 保持精炼（总字数增幅不超过 15%），禁止针对单条样本硬编码；\n"
            '3. 只输出单个 JSON 对象：{"rationale":"一句话改动说明","skill_text":"完整新版 Skill 全文"}。'
        )
        user_prompt = (
            f"优化方向：{focus}\n\n"
            f"## 当前 Skill 全文\n```markdown\n{original_skill_text}\n```\n\n"
            f"## 训练集错题聚类诊断\n{json.dumps(compact_errors, ensure_ascii=False, indent=2)}"
        )
        resp = llm_service.call_agent([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])
        raw = resp.content or "{}"
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            from ..utils.json_parser import extract_json_from_response
            ext = extract_json_from_response(raw)
            payload = json.loads(ext) if ext else {}
        if isinstance(payload, dict) and payload.get("skill_text"):
            candidates.append({
                "rationale": str(payload.get("rationale", focus)),
                "skill_text": str(payload.get("skill_text", "")),
            })
    return candidates


def optimize_skill(
    skill_path: Path,
    rows: List[dict],
    evaluator: Callable[[str, List[dict]], Dict[str, Any]],
    proposer: Callable[[str, Dict[str, Any]], List[Dict[str, str]]],
    output_dir: Path,
    *,
    train_ratio: float = 0.6,
    min_f1_gain: float = 0.01,
    max_token_growth: float = 0.15,
) -> Dict[str, Any]:
    """Run controlled Eval-driven Skill optimization and export auditable artifacts."""
    original_text = skill_path.read_text(encoding="utf-8")
    train_rows, val_rows = stratified_train_val_split(rows, train_ratio=train_ratio)

    baseline_train = evaluator(original_text, train_rows)
    baseline_val = evaluator(original_text, val_rows)
    error_summary = cluster_error_cases(baseline_train.get("error_cases", []), train_rows)

    proposed = proposer(original_text, error_summary)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_reports: List[Dict[str, Any]] = []
    best_accepted: Optional[Dict[str, Any]] = None

    for idx, cand in enumerate(proposed, start=1):
        cand_text = cand.get("skill_text", "")
        rationale = cand.get("rationale", "")
        valid, val_errors = validate_candidate_skill(original_text, cand_text)
        if not valid:
            candidate_reports.append({
                "index": idx,
                "rationale": rationale,
                "status": "INVALID_TEMPLATE",
                "validation_errors": val_errors,
            })
            continue

        cand_val = evaluator(cand_text, val_rows)
        gate = evaluate_holdout_gate(
            baseline_val,
            cand_val,
            min_f1_gain=min_f1_gain,
            max_token_growth=max_token_growth,
        )
        diff_text = render_unified_diff(original_text, cand_text, filename=skill_path.name)

        cand_file = output_dir / f"candidate_{idx}_{skill_path.name}"
        diff_file = output_dir / f"candidate_{idx}.diff"
        cand_file.write_text(cand_text, encoding="utf-8")
        diff_file.write_text(diff_text, encoding="utf-8")

        entry = {
            "index": idx,
            "rationale": rationale,
            "status": "ACCEPTED" if gate["accepted"] else "REJECTED",
            "val_metrics": {k: v for k, v in cand_val.items() if k != "error_cases"},
            "gate": gate,
            "candidate_file": str(cand_file),
            "diff_file": str(diff_file),
        }
        candidate_reports.append(entry)
        if gate["accepted"]:
            if best_accepted is None or gate["f1_delta"] > best_accepted["gate"]["f1_delta"]:
                best_accepted = entry

    summary = {
        "skill_path": str(skill_path),
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "baseline_train": {k: v for k, v in baseline_train.items() if k != "error_cases"},
        "baseline_val": {k: v for k, v in baseline_val.items() if k != "error_cases"},
        "train_error_summary": error_summary,
        "candidates": candidate_reports,
        "best_accepted": best_accepted,
    }

    report_lines = [
        f"# Skill 自动优化报告：`{skill_path.name}`",
        "",
        f"- 数据切分：Train={len(train_rows)} 条 / Holdout Val={len(val_rows)} 条",
        f"- Baseline Val Review-Level F1：`{baseline_val.get('review_level_f1', baseline_val.get('f1', 0.0)):.2%}`，"
        f"Grounding：`{baseline_val.get('grounding_rate', 1.0):.2%}`，Tokens：`{baseline_val.get('total_tokens', 0)}`",
        "",
        "| 候选 | 状态 | Val F1 变化 | Grounding 变化 | Token 增幅 | 原因 / 说明 |",
        "| :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in candidate_reports:
        if c["status"] == "INVALID_TEMPLATE":
            report_lines.append(
                f"| #{c['index']} | `INVALID` | — | — | — | {'; '.join(c['validation_errors'])} |"
            )
        else:
            g = c["gate"]
            note = c["rationale"] if g["accepted"] else "; ".join(g["reasons"])
            report_lines.append(
                f"| #{c['index']} | `{c['status']}` | {g['f1_delta']:+.2%} | {g['grounding_delta']:+.2%} | "
                f"{g['token_growth']:+.1%} | {note} |"
            )
    report_lines.append("")
    if best_accepted:
        report_lines.append(f"**推荐人工审阅合入**：`{best_accepted['candidate_file']}`（Diff：`{best_accepted['diff_file']}`）")
    else:
        report_lines.append("**结论**：本轮无候选通过留出验证集门禁，保持现有生产 Skill 不变。")
    report_lines.append("")

    (output_dir / "optimization_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    (output_dir / "optimization_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Eval 驱动受控 Skill 自动优化器（防过拟合留出集门禁）")
    parser.add_argument("--skill", required=True, type=Path, help="目标 .skill.md 路径")
    parser.add_argument("--reviews", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--question-index", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--min-f1-gain", type=float, default=0.01)
    parser.add_argument("--num-candidates", type=int, default=2)
    args = parser.parse_args()

    from ..comparison.backends import LLMBackend
    from ..comparison.contracts import validate_facts
    from ..llm_service.skill_loader import SkillLoader
    from .baselines import run_single_pass_pipeline
    from .metrics import compute_fact_metrics, compute_grounding_rate, compute_review_level_metrics

    rows = validate_reviews([
        json.loads(line)
        for line in args.reviews.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ])
    raw_gold = json.loads(args.gold.read_text(encoding="utf-8-sig"))
    q_spec = json.loads(args.questions.read_text(encoding="utf-8-sig"))[args.question_index]
    aspects = q_spec["aspects"]
    product_ids = q_spec["product_ids"]
    selected_rows = [r for r in rows if r["product_id"] in product_ids]

    gold_by_key = {
        review_key(r): validate_facts(r, raw_gold[review_key(r)], allowed_aspects=aspects)
        for r in selected_rows
    }

    backend = LLMBackend()
    skill_name = args.skill.name.replace(".skill.md", "")

    def _eval_skill(skill_text: str, subset_rows: List[dict]) -> Dict[str, Any]:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp_skills = Path(tmp)
            # Copy sibling skills and override target skill in isolated loader
            for f in args.skill.parent.glob("*.skill.md"):
                (tmp_skills / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
            (tmp_skills / f"{skill_name}.skill.md").write_text(skill_text, encoding="utf-8")
            orig_loader = backend.service.skill_loader
            backend.service.skill_loader = SkillLoader(skills_dir=str(tmp_skills))
            try:
                out = run_single_pass_pipeline(subset_rows, product_ids, aspects, backend)
            finally:
                backend.service.skill_loader = orig_loader
        sub_gold = {review_key(r): gold_by_key[review_key(r)] for r in subset_rows}
        fact_m = compute_fact_metrics(sub_gold, out["pred_by_key"])
        rev_m = compute_review_level_metrics(sub_gold, out["pred_by_key"])
        ground_m = compute_grounding_rate(subset_rows, out.get("raw_pred_by_key", out["pred_by_key"]))
        return {
            "f1": fact_m["f1"],
            "review_level_f1": rev_m["f1"],
            "grounding_rate": ground_m["grounding_rate"],
            "total_tokens": out["prompt_tokens"] + out["completion_tokens"],
            "error_cases": fact_m["error_cases"],
        }

    summary = optimize_skill(
        args.skill,
        selected_rows,
        evaluator=_eval_skill,
        proposer=lambda orig, err: default_llm_proposer(backend.service, orig, err, num_candidates=args.num_candidates),
        output_dir=args.output,
        train_ratio=args.train_ratio,
        min_f1_gain=args.min_f1_gain,
    )
    print((args.output / "optimization_report.md").read_text(encoding="utf-8"))
    print("Best accepted:", summary["best_accepted"]["candidate_file"] if summary["best_accepted"] else "None")


if __name__ == "__main__":
    main()
