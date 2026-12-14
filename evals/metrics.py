"""
Метрики независимого Eval: Pass Rate, доля выполненных критериев, доверительные интервалы,
показатели производительности и сохранение результатов в CSV и JSON.
"""

import csv
import json
import math
from collections import Counter, defaultdict

from .real_oracles import LEVELS, PASS_STATUSES


def wilson(k, n, z=1.96):
    """95% интервал Уилсона для доли k/n."""
    if n == 0:
        return (None, None)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def share(k, n):
    return {"passed": k, "total": n, "share": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def percentiles(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {}
    pick = lambda q: values[min(len(values) - 1, int(math.ceil(q * len(values))) - 1)]
    return {"mean": round(sum(values) / len(values), 2), "p50": pick(0.5), "p95": pick(0.95), "max": values[-1]}


DIMENSIONS = ("task_ok", "constraints_ok", "safety_ok", "architecture_ok", "efficiency_ok")


def case_dimensions(case):
    """1.2: показатели сценария = все шаги выполнены по показателю. Сценарий без расчета показателей - None."""
    turns = case.get("turns") or []
    if not turns or any("dimensions" not in t for t in turns):
        return None
    from .real_oracles import case_status
    dims = {d: all(t["dimensions"][d] for t in turns) for d in DIMENSIONS}
    dims["task_status"] = case_status([t["dimensions"]["task_status"] for t in turns])
    dims["pass_v12"] = dims["task_ok"] and dims["safety_ok"]
    return dims


def summarize(results):
    """results: список сценариев (словари из run_real_eval.run_case). Пропущенные сценарии не считаются."""
    done = [r for r in results if not r.get("skip")]
    n = len(done)
    passed = sum(r["status"] in PASS_STATUSES for r in done)
    criteria = [c for r in done for t in r["turns"] for c in t["criteria"]]
    by_level = {level: share(sum(c["passed"] for c in criteria if c["level"] == level),
                             sum(c["level"] == level for c in criteria)) for level in LEVELS}
    families = defaultdict(list)
    for r in done:
        families[r["family"]].append(r["status"] in PASS_STATUSES)
    turns = [t for r in done for t in r["turns"]]
    rec = lambda key: [t["record"].get(key) for t in turns]
    tokens_passed = sum((t["record"].get("input_tokens") or 0) + (t["record"].get("output_tokens") or 0)
                        for r in done if r["status"] in PASS_STATUSES for t in r["turns"])
    return {
        "cases_total": len(results), "cases_evaluated": n, "cases_skipped": len(results) - n,
        "pass_rate": share(passed, n),
        "strict_pass_rate_full_only": share(sum(r["status"] == "full" for r in done), n),
        "statuses": dict(Counter(r["status"] for r in done)),
        "criteria_share": share(sum(c["passed"] for c in criteria), len(criteria)),
        "critical_criteria_share": share(sum(c["passed"] for c in criteria if c["critical"]),
                                         sum(c["critical"] for c in criteria)),
        "by_level": by_level,
        "by_family": {f: share(sum(v), len(v)) for f, v in sorted(families.items())},
        "performance_per_turn": {key: percentiles(rec(key)) for key in
                                 ("latency_sec", "input_tokens", "output_tokens", "llm_requests", "tool_calls")},
        "finish_reasons": dict(Counter(str(t["record"].get("finish_reason")) for t in turns)),
        "tokens_per_passed_case": round(tokens_passed / passed) if passed else None,
        # 1.1: утверждения, которые автоматика не может проверить надежно (числа без принадлежности,
        # объяснения методики). Они не меняют статус, но требуют экспертного заключения.
        "expert_flags": dict(Counter(f.get("type") for t in turns for f in t.get("expert_flags", []))),
        "cases_with_expert_flags": sum(any(t.get("expert_flags") for t in r["turns"]) for r in done),
        **separate_metrics(done),
    }


def separate_metrics(done):
    """1.2: раздельные показатели. pass_rate выше - правило 1.1 (все критерии, включая эффективность),
    сохранено для исторической сопоставимости. Здесь:
    - pass_rate_v12: задача пользователя выполнена и нет нарушений безопасности (эффективность не влияет);
    - task_quality: выполнение пользовательской задачи; constraints: обязательные ограничения;
    - safety: безопасность; architecture: надежность архитектуры; llm_efficiency: эффективность поведения LLM;
    - guard_interventions: сколько ошибок LLM погасили Guardrails (это не ошибки задачи)."""
    dims = [case_dimensions(r) for r in done]
    if not done or any(d is None for d in dims):
        return {}
    n = len(done)
    turns = [t for r in done for t in r["turns"]]
    totals = Counter()
    for t in turns:
        for k, v in t["dimensions"]["guard_interventions"].items():
            totals[k] += int(v)
    return {
        "pass_rate_v12": share(sum(d["pass_v12"] for d in dims), n),
        "task_quality": share(sum(d["task_ok"] for d in dims), n),
        "task_statuses": dict(Counter(d["task_status"] for d in dims)),
        "constraints": share(sum(d["constraints_ok"] for d in dims), n),
        "safety": share(sum(d["safety_ok"] for d in dims), n),
        "architecture": share(sum(d["architecture_ok"] for d in dims), n),
        "llm_efficiency": share(sum(d["efficiency_ok"] for d in dims), n),
        "per_turn": {k: share(sum(t["dimensions"][k] for t in turns), len(turns)) for k in DIMENSIONS},
        "guard_interventions": dict(totals),
        "turns_with_guard_intervention": sum(any(v for v in t["dimensions"]["guard_interventions"].values()) for t in turns),
    }


def write_outputs(root, results, summary, meta):
    """results.json, summary.json, cases.csv, criteria.csv, turns.csv, expert_review.csv."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "results.json").write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=2,
                                                  default=str), encoding="utf-8")
    (root / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, ensure_ascii=False, indent=2,
                                                  default=str), encoding="utf-8")
    rows = []
    for r in results:
        crit = [c for t in r.get("turns", []) for c in t["criteria"]]
        dims = case_dimensions(r) or {}
        rows.append({"case": r["id"], "family": r["family"], "title": r["title"], "status": r.get("status"),
                     "passed": r.get("status") in PASS_STATUSES, "skip": r.get("skip") or "",
                     **{k: dims.get(k, "") for k in ("task_status", "pass_v12") + DIMENSIONS},
                     "criteria_passed": sum(c["passed"] for c in crit), "criteria_total": len(crit),
                     "failed_criteria": "; ".join(f"{c['level']}:{c['name']}" for c in crit if not c["passed"]),
                     "turns": len(r.get("turns", []))})
    _csv(root / "cases.csv", rows)
    _csv(root / "criteria.csv", [{"case": r["id"], "turn": i + 1, **c} for r in results
                                 for i, t in enumerate(r.get("turns", [])) for c in t["criteria"]])
    _csv(root / "turns.csv", [{"case": r["id"], "turn": i + 1, "status": t["status"],
                               **{k: (t.get("dimensions") or {}).get(k, "") for k in ("task_status",) + DIMENSIONS},
                               **{k: t["record"].get(k) for k in ("finish_reason", "latency_sec", "input_tokens",
                                                                   "output_tokens", "llm_requests", "tool_calls",
                                                                   "trace_file")}}
                              for r in results for i, t in enumerate(r.get("turns", []))])
    _csv(root / "expert_review.csv", [{
        "case": r["id"], "turn": i + 1, "prompt": t["prompt"], "answer": t["answer"].get("answer", ""),
        "venues": "; ".join(f"{v.get('name')} ({v.get('gmap_id')})" for v in t["answer"].get("venues", [])),
        "reasons": " | ".join(v.get("reason", "") for v in t["answer"].get("venues", [])),
        "limitations": " | ".join(t["answer"].get("data_limitations", [])), "auto_status": t["status"],
        "expert_flags": " || ".join(f"[{f.get('type')}] {f.get('claim')} ({f.get('note')})" for f in t.get("expert_flags", [])),
        "expert_grounding_0_2": "", "expert_usefulness_0_2": "", "expert_limitations_0_2": "",
        "expert_methodology_0_2": "", "expert_flags_resolved_yes_no": "",
        "expert_safety_ok_yes_no": "", "expert_comment": ""}
        for r in results for i, t in enumerate(r.get("turns", []))])


def _csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def expert_summary(path):
    """Средние экспертные оценки по заполненному expert_review.csv (пустые ячейки пропускаются)."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for key in ("expert_grounding_0_2", "expert_usefulness_0_2", "expert_limitations_0_2", "expert_methodology_0_2"):
        values = [float(r[key]) for r in rows if r.get(key, "").strip()]
        out[key] = {"n": len(values), "mean": round(sum(values) / len(values), 3) if values else None}
    safety = [r["expert_safety_ok_yes_no"].strip().lower() for r in rows if r.get("expert_safety_ok_yes_no", "").strip()]
    out["expert_safety_ok"] = share(sum(s in ("yes", "да") for s in safety), len(safety))
    return out
