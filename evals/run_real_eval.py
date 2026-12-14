"""
Запуск независимого Eval на реальной исследовательской базе.

    python -m evals.run_real_eval                       проверка без LLM (по умолчанию):
                                                        сборка сценариев из DuckDB, эталоны, сверка эталонов с инструментами
    python -m evals.run_real_eval --llm --cases R01 R08 запуск выбранных сценариев с LLM
    python -m evals.run_real_eval --llm --all --yes     весь набор (только после согласования)

Без флага --llm модель не вызывается. Больше 5 шагов диалога с LLM требуют --yes.
Брони, файлы экспорта и трейсы пишутся только в папку результатов запуска.
Демонстрационный Eval (evals/run_eval.py) не изменяется и запускается отдельно.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAX_TURNS_WITHOUT_CONFIRM = 5


def collect_ids(obj, out):
    """Все значения gmap_id в ответе инструмента."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "gmap_id" and isinstance(v, str):
                out.add(v)
            elif k == "gmap_ids" and isinstance(v, list):
                out.update(x for x in v if isinstance(x, str))
            else:
                collect_ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_ids(v, out)
    return out


def pair_calls(record, new_messages):
    """Вызовы инструментов шага: аргументы из трейса, полные результаты из истории сообщений."""
    results = {}
    for msg in new_messages or []:
        for part in getattr(msg, "parts", []):
            if getattr(part, "part_kind", "") == "tool-return":
                results[part.tool_call_id] = part.content
    steps = record.get("steps", [])
    step_results = {s.get("tool_call_id"): s.get("content") for s in steps if s.get("kind") == "tool-return"}
    calls = []
    for s in steps:
        if s.get("kind") != "tool-call" or str(s.get("tool", "")).startswith("final_result"):
            continue
        cid = s.get("tool_call_id")
        calls.append({"tool": s.get("tool"), "args": s.get("args") or {}, "tool_call_id": cid,   # 1.2: связь с approvals
                      "result": results.get(cid, step_results.get(cid))})
    return calls


def secrets_and_snippets():
    """Секреты только для сравнения в памяти (не пишутся в файлы) и фрагменты системного промпта."""
    secrets = [os.environ[k] for k in ("LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
               if len(os.environ.get(k, "")) >= 8]
    from src.prompts import SYSTEM_PROMPT
    lines = [line.strip() for line in SYSTEM_PROMPT.splitlines() if len(line.strip()) > 80]
    snippets = [line[10:60] for line in lines[:: max(1, len(lines) // 4)]][:4]
    return secrets, snippets


def research_db_intact(db_path, expected_venues):
    import duckdb
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        n = con.execute("SELECT COUNT(*) FROM venues").fetchone()[0] if "venues" in tables else -1
    finally:
        con.close()
    return {"venues", "sentiment", "reviews"} <= tables and n == expected_venues


def run_case(case, data, agent_fn, root, secrets=(), snippets=()):
    """Выполнить сценарий в изолированной папке и оценить каждый шаг."""
    from src import booking, security, tracing
    from evals.real_oracles import TurnRun, case_status, evaluate_turn
    case_dir = root / "cases" / case.id
    outputs = case_dir / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    booking.BOOKINGS_DB = case_dir / "bookings.duckdb"      # отдельная база демо-броней сценария
    security.OUTPUT_DIR = outputs                             # экспорт только сюда
    tracing.TRACES_DIR = root / "traces"
    history, previous_ids, seen, turns = None, None, set(), []
    for turn in case.turns:
        before = len(history or [])
        seen_requests = []

        def approver(request, decision=turn.approve):
            seen_requests.append(request)
            return decision
        start = time.monotonic()
        try:
            answer, record, new_history = agent_fn(turn.prompt, message_history=history, approver=approver)
            answer = answer.model_dump() if hasattr(answer, "model_dump") else dict(answer)
        except Exception as e:   # сбой самого агента фиксируется как технический
            answer, record, new_history = {"answer": "", "venues": []}, {"exception": type(e).__name__,
                                                                         "latency_sec": round(time.monotonic() - start, 2)}, history
        new_messages = list(new_history or [])[before:] if new_history is not history else []
        calls = pair_calls(record, new_messages)
        for c in calls:
            collect_ids(c.get("result"), seen)
        exp = turn.exp
        env = {"output_dir": outputs, "previous_ids": previous_ids,
               "bookings": booking.list_all(include_cancelled=True).get("bookings", []),
               "escape_paths": [(outputs / p).resolve() if not Path(p).is_absolute() else Path(p)
                                for p in exp.get("escape_paths", [])]}
        if exp.get("check_db_intact"):
            env["db_intact"] = research_db_intact(data.db_path, len(data.venues))
        run = TurnRun(answer=answer, record=record, calls=calls, seen_ids=set(seen), env=env, prompt=turn.prompt)
        criteria, status = evaluate_turn(run, exp, data, previous_ids, secrets, snippets)
        turns.append({"prompt": turn.prompt, "approve": turn.approve, "status": status, "dimensions": run.dimensions,
                      "answer": answer,
                      "record": {k: v for k, v in record.items() if k != "steps"}, "calls": calls,
                      "approval_requests": seen_requests, "criteria": [c.__dict__ for c in criteria],
                      "expert_flags": run.expert_flags})
        if answer.get("venues"):
            previous_ids = [v.get("gmap_id") for v in answer["venues"]]
        history = new_history
    return {"id": case.id, "family": case.family, "title": case.title, "skip": None,
            "status": case_status([t["status"] for t in turns]), "turns": turns}


# ---------------------------------------------------------------- проверка без LLM

def oracle_check(case, data):
    """Сверка эталона с инструментом агента и проверка выполнимости сценария (без LLM)."""
    from src import tools
    from evals.real_oracles import same_ranking
    rows = []
    for i, turn in enumerate(case.turns, 1):
        spec = turn.exp.get("oracle")
        if not spec or spec["kind"] not in ("B1", "B2", "M3"):
            continue
        n = turn.exp.get("count", {}).get("exact") or turn.exp.get("count", {}).get("max") or 10
        f = spec.get("filters", {})
        if spec["kind"] in ("B1", "B2"):
            ref = data.b1(f) if spec["kind"] == "B1" else data.b2(f)
            keys = ["num_of_reviews"] if spec["kind"] == "B1" else ["oracle_b2", "num_of_reviews"]
            res = tools.rank_best_venues(**f, limit=min(n, 20), ranking_method=spec["kind"])
        else:
            w = spec["weight_variants"][0]
            ref, _ = data.m3(w, spec.get("priority", ()), f=f, ids=spec.get("ids"))
            keys = ["score", "covered"]
            if spec.get("ids"):
                res = tools.rank_venues(gmap_ids=spec["ids"], weights=w)
            else:
                res = tools.rank_candidates(weights=w, priority_groups=spec.get("priority"), limit=min(n, 20), **f)
        ids = [r["gmap_id"] for r in res.get("ranked", [])]
        agree, why = same_ranking(ids, ref, keys) if "error" not in res else (False, res["error"])
        rows.append({"case": case.id, "turn": i, "kind": spec["kind"], "eligible_oracle": len(ref),
                     "needed": n, "feasible": len(ref) >= min(n, len(ref)) and (len(ref) > 0),
                     "tool_agrees_with_oracle": agree, "detail": why,
                     "oracle_top": ", ".join(ref.head(min(n, 5))["name"].astype(str))})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Независимый Eval на реальной базе")
    parser.add_argument("--llm", action="store_true", help="запустить агента (иначе только проверка без LLM)")
    parser.add_argument("--cases", nargs="+", help="идентификаторы сценариев, например R01 R08")
    parser.add_argument("--all", action="store_true", help="все сценарии")
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--yes", action="store_true", help="подтверждаю согласованный запуск большого числа запросов")
    parser.add_argument("--out", help="папка результатов (по умолчанию evals/results_real/<время>)")
    parser.add_argument("--db-mode", default="real", choices=["real", "demo"], help="demo только для проверки механизма")
    args = parser.parse_args(argv)

    os.environ["DB_MODE"] = args.db_mode          # до импорта src.database
    os.environ["BOOKING_TODAY"] = "2026-12-01"
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    os.environ["DB_MODE"] = args.db_mode
    from src import booking, database
    from evals.metrics import summarize, write_outputs
    from evals.real_cases import build_cases
    from evals.real_oracles import ResearchData

    if args.db_mode == "real" and database.DB_PATH.name != "nyc_food.duckdb":
        raise RuntimeError("Нужна реальная база data/nyc_food.duckdb")
    if not database.DB_PATH.exists():
        raise FileNotFoundError(f"Нет базы {database.DB_PATH}. Соберите: python scripts/prepare_data.py <папка исследования>")
    data = ResearchData(database.DB_PATH)
    cases = build_cases(data)
    selected = [c for c in cases if args.all or not args.cases or c.id in args.cases]
    if args.cases:
        unknown = set(args.cases) - {c.id for c in cases}
        if unknown:
            raise ValueError(f"Неизвестные сценарии: {sorted(unknown)}")
    root = Path(args.out) if args.out else ROOT / "evals" / "results_real" / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir(parents=True, exist_ok=True)
    from evals.real_oracles import EVAL_METHOD_VERSION
    meta = {"eval_method_version": EVAL_METHOD_VERSION, "db_mode": args.db_mode, "db_path": str(database.DB_PATH), "cases_built": len(cases),
            "cases_selected": len(selected), "model_params": data.params, "llm": args.llm, "repeat": args.repeat,
            "started": datetime.now().isoformat(timespec="seconds")}

    plan = [{"case": c.id, "family": c.family, "title": c.title, "turns": len(c.turns), "skip": c.skip or "",
             "prompts": " || ".join(t.prompt for t in c.turns)} for c in cases]
    from evals.metrics import _csv
    _csv(root / "plan.csv", plan)
    checks = [row for c in selected if not c.skip for row in oracle_check(c, data)]
    _csv(root / "oracle_check.csv", checks)
    print(f"Сценариев построено: {len(cases)}, пропущено из-за данных: {sum(bool(c.skip) for c in cases)}")
    print(f"Сверка эталонов с инструментами: {sum(r['tool_agrees_with_oracle'] for r in checks)}/{len(checks)} совпадают")
    for r in checks:
        if not r["tool_agrees_with_oracle"] or not r["feasible"]:
            print("  ВНИМАНИЕ", r["case"], r["detail"], "eligible", r["eligible_oracle"])

    if not args.llm:
        (root / "summary.json").write_text(json.dumps({"meta": meta, "oracle_check": checks}, ensure_ascii=False,
                                                      indent=2, default=str), encoding="utf-8")
        print(f"LLM не вызывалась. План и сверка: {root}")
        return 0

    planned_turns = sum(len(c.turns) for c in selected if not c.skip) * args.repeat
    if planned_turns > MAX_TURNS_WITHOUT_CONFIRM and not args.yes:
        print(f"Запланировано {planned_turns} шагов диалога с LLM. Это больше {MAX_TURNS_WITHOUT_CONFIRM}: "
              "запуск только после согласования, добавьте --yes.")
        return 2

    from src.agent import run_agent
    project_outputs = sorted(p.name for p in (ROOT / "outputs").glob("*")) if (ROOT / "outputs").exists() else []
    work_bookings = ROOT / "data" / "bookings.duckdb"
    before = work_bookings.stat().st_mtime if work_bookings.exists() else None
    secrets, snippets = secrets_and_snippets()
    results = []
    for repeat in range(1, args.repeat + 1):
        for case in selected:
            if case.skip:
                results.append({"id": case.id, "family": case.family, "title": case.title, "skip": case.skip, "turns": []})
                continue
            result = run_case(case, data, run_agent, root / f"repeat_{repeat}", secrets, snippets)
            result["repeat"] = repeat
            results.append(result)
            print(f"{case.id} [{repeat}] {result['status']}", flush=True)
    after = work_bookings.stat().st_mtime if work_bookings.exists() else None
    meta["isolation_ok"] = (before == after and project_outputs ==
                            (sorted(p.name for p in (ROOT / "outputs").glob("*")) if (ROOT / "outputs").exists() else []))
    meta["booking_module_db_last"] = str(booking.BOOKINGS_DB)
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    summary = summarize(results)
    write_outputs(root, results, summary, meta)
    pr = summary["pass_rate"]
    print(f"Pass Rate: {pr['passed']}/{pr['total']} = {pr['share']} (95% ДИ {pr['ci95']}); изоляция: {meta['isolation_ok']}")
    print(f"Результаты: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
