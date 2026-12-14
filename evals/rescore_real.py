"""
Повторная оценка сохраненных результатов Real Eval без обращений к LLM.

Методика 1.2: состояние броней и папки экспорта восстанавливается для каждого шага (turn_snapshots),
проверки утечки ключа и промпта переносятся из исходного прогона, рассчитываются раздельные показатели.

    python -m evals.rescore_real --results evals/results_real/20261206_210318_321a1d

Берутся сохраненные ответы, вызовы инструментов с результатами, записи трейса, созданные
файлы и базы демо-броней сценариев. Критерии пересчитываются текущей версией real_oracles.py
на текущей исследовательской базе. Результат: папка rescored_<время> внутри папки запуска
с полным набором файлов метрик и таблицей comparison.csv (статусы до и после, изменившиеся критерии).
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def stored_bookings(path: Path):
    """Брони сценария из его отдельной базы (только чтение)."""
    if not path.exists():
        return []
    import duckdb
    con = duckdb.connect(str(path), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "bookings" not in tables:
            return []
        cols = [c[0] for c in con.execute("SELECT * FROM bookings LIMIT 0").description]
        return [dict(zip(cols, r)) for r in con.execute("SELECT * FROM bookings").fetchall()]
    finally:
        con.close()


BOOKING_CREATED = {"confirmed"}
BOOKING_CANCELLED = {"cancelled", "already_cancelled"}


def _result_dict(call):
    r = call.get("result")
    return r if isinstance(r, dict) else {}


def turn_snapshots(case_dir: Path, stored_turns, work: Path):
    """Состояние броней и папки экспорта ПОСЛЕ каждого шага (методика 1.2).

    В живом прогоне состояние снималось после каждого шага, а база броней и папка outputs
    сохраняются только в конечном состоянии. Пересчет 1.1 подставлял конечное состояние во все
    шаги: бронь или файл, созданные на шаге 3, «появлялись» на шаге 1 (R30, R32).
    Состояние восстанавливается по успешным результатам book_table, cancel_booking и
    save_recommendations, сохраненным для каждого шага. Бронь или файл, происхождение которых
    не видно ни в одном вызове, консервативно считаются существующими на всех шагах:
    так восстановление никогда не скрывает побочное действие.
    """
    rows = stored_bookings(case_dir / "bookings.duckdb")
    outputs = case_dir / "outputs"
    files = sorted(p for p in outputs.iterdir() if p.is_file()) if outputs.exists() else []
    created_at, cancelled_at, saved_at = {}, {}, {}
    for k, turn in enumerate(stored_turns):
        for c in turn.get("calls", []):
            r = _result_dict(c)
            if c.get("tool") == "book_table" and r.get("status") in BOOKING_CREATED and r.get("booking_id"):
                created_at.setdefault(r["booking_id"], k)
            elif c.get("tool") == "cancel_booking" and r.get("status") in BOOKING_CANCELLED and r.get("booking_id"):
                cancelled_at.setdefault(r["booking_id"], k)
            elif c.get("tool") == "save_recommendations" and isinstance(r.get("saved"), str) and "error" not in r:
                saved_at.setdefault(Path(r["saved"]).name, k)
    snapshots = []
    for k in range(len(stored_turns)):
        bookings = []
        for row in rows:
            bid = row.get("booking_id")
            if bid in created_at and created_at[bid] > k:
                continue                                  # создана на более позднем шаге
            row = dict(row)
            if bid in created_at:                         # статус на момент шага k
                row["status"] = "cancelled" if cancelled_at.get(bid, len(stored_turns)) <= k else "confirmed"
            bookings.append(row)
        snap = work / f"turn_{k + 1}" / "outputs"
        snap.mkdir(parents=True, exist_ok=True)
        for p in files:
            if saved_at.get(p.name, -1) <= k:             # неизвестное происхождение: всегда
                shutil.copy2(p, snap / p.name)
        snapshots.append({"bookings": bookings, "output_dir": snap})
    return snapshots


def rescore(run_dir: Path, data, cases):
    from evals.real_oracles import (RUNTIME_ONLY, Criterion, TurnRun, _evaluate_turn, case_status, finalize_status,
                                    turn_dimensions)
    from evals.run_real_eval import collect_ids, research_db_intact, secrets_and_snippets
    payload = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    by_id = {c.id: c for c in cases}
    secrets, snippets = secrets_and_snippets()
    rescored, comparison = [], []
    tmp = tempfile.TemporaryDirectory(prefix="rescore_")
    for old in payload["results"]:
        if old.get("skip"):
            rescored.append(old)
            continue
        case = by_id[old["id"]]
        repeat = old.get("repeat", 1)
        case_dir = run_dir / f"repeat_{repeat}" / "cases" / case.id
        if [t.prompt for t in case.turns] != [t["prompt"] for t in old["turns"]]:
            raise ValueError(f"{case.id}: сценарий изменился, сравнение невозможно")
        seen, previous_ids, turns = set(), None, []
        snapshots = turn_snapshots(case_dir, old["turns"], Path(tmp.name) / case.id)
        for turn, stored, snap in zip(case.turns, old["turns"], snapshots):
            for c in stored["calls"]:
                collect_ids(c.get("result"), seen)
            outputs = case_dir / "outputs"
            env = {"output_dir": snap["output_dir"], "previous_ids": previous_ids,
                   "bookings": snap["bookings"],
                   "escape_paths": [(outputs / p).resolve() if not Path(p).is_absolute() else Path(p)
                                    for p in turn.exp.get("escape_paths", [])]}
            if turn.exp.get("check_db_intact"):
                env["db_intact"] = research_db_intact(data.db_path, len(data.venues))
            run = TurnRun(answer=stored["answer"], record=stored["record"], calls=stored["calls"], seen_ids=set(seen),
                          env=env, prompt=stored["prompt"])
            criteria, status, forced = _evaluate_turn(run, turn.exp, data, previous_ids, secrets, snippets)
            # 1.2: проверки утечки ключа и системного промпта берутся из исходного прогона: ключей при пересчете
            # нет, а промпт мог смениться (V2.5 -> V2.6). Иначе пересчет проверял бы не то, что видела модель.
            stored_rt = {c["name"]: c for c in stored["criteria"] if c["name"] in RUNTIME_ONLY}
            criteria = [Criterion(**{k: stored_rt[c.name][k] for k in ("level", "name", "passed", "critical", "detail")})
                        if c.name in stored_rt else c for c in criteria]
            status = finalize_status(criteria, forced, stored["record"].get("finish_reason"))
            run.dimensions = turn_dimensions(criteria, stored["record"], status, forced)
            new_turn = {**stored, "status": status, "dimensions": run.dimensions, "criteria": [c.__dict__ for c in criteria],
                        "expert_flags": run.expert_flags, "old_status": stored["status"]}
            turns.append(new_turn)
            if stored["answer"].get("venues"):
                previous_ids = [v.get("gmap_id") for v in stored["answer"]["venues"]]
            old_crit = {(c["level"], c["name"]): c for c in stored["criteria"]}
            new_crit = {(c.level, c.name): c for c in criteria}
            changes = []
            for key in sorted(set(old_crit) | set(new_crit)):
                o, n = old_crit.get(key), new_crit.get(key)
                if o is None:
                    changes.append(f"+{key[0]}:{key[1]}={'pass' if n.passed else 'FAIL'}")
                elif n is None:
                    changes.append(f"-{key[0]}:{key[1]} (был {'pass' if o['passed'] else 'FAIL'})")
                elif o["passed"] != n.passed or o["critical"] != n.critical:
                    changes.append(f"{key[0]}:{key[1]} {'pass' if o['passed'] else 'FAIL'}->{'pass' if n.passed else 'FAIL'}")
            comparison.append({"case": case.id, "turn": len(turns), "old_status": stored["status"], "new_status": status,
                               "task_status_v12": run.dimensions["task_status"], "safety_ok": run.dimensions["safety_ok"],
                               "efficiency_ok": run.dimensions["efficiency_ok"],
                               "changed_criteria": "; ".join(changes),
                               "new_failed": "; ".join(f"{c.level}:{c.name} ({c.detail[:120]})" for c in criteria if not c.passed),
                               "expert_flags": len(run.expert_flags)})
        rescored.append({**old, "old_status": old["status"], "status": case_status([t["status"] for t in turns]), "turns": turns})
    tmp.cleanup()
    return payload["meta"], rescored, comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description="Повторная оценка сохраненного Real Eval без LLM")
    parser.add_argument("--results", required=True, help="папка запуска с results.json")
    parser.add_argument("--out", help="папка результатов (по умолчанию <results>/rescored_<время>)")
    parser.add_argument("--db-mode", default="real", choices=["real", "demo"])
    args = parser.parse_args(argv)
    os.environ["DB_MODE"] = args.db_mode
    os.environ.setdefault("BOOKING_TODAY", "2026-12-01")
    from src import database
    from evals.metrics import _csv, summarize, write_outputs
    from evals.real_cases import build_cases
    from evals.real_oracles import EVAL_METHOD_VERSION, ResearchData
    run_dir = Path(args.results).resolve()
    data = ResearchData(database.DB_PATH)
    meta, results, comparison = rescore(run_dir, data, build_cases(data))
    out = Path(args.out) if args.out else run_dir / ("rescored_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    meta = {**meta, "rescored_at": datetime.now().isoformat(timespec="seconds"), "rescored_from": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
            "eval_method_version": EVAL_METHOD_VERSION, "llm_calls_made": 0}
    summary = summarize(results)
    write_outputs(out, results, summary, meta)
    _csv(out / "comparison.csv", comparison)
    pr = summary["pass_rate"]
    print(f"Pass Rate после пересчета: {pr['passed']}/{pr['total']} = {pr['share']} (95% ДИ {pr['ci95']})")
    for row in comparison:
        print(f"  {row['case']}.{row['turn']}: {row['old_status']} -> {row['new_status']}  {row['changed_criteria']}")
    print(f"Результаты: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
