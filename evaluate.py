"""Замер сборки контекста: python evaluate.py [--set dev|test] [--k 5] [--save]"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from context_builder import ContextBuilder


TYPES = {"typical": "типичный", "complex": "сложный", "edge": "пограничный"}


def check(case, result):
    exp = case["expected"]
    got = [f["id"] for f in result["fragments"]]
    need = exp["fragments"]
    company = (result["company"] or {}).get("inn")
    text = " ".join(f["text"] for f in result["fragments"])
    expected_candidates = sorted(exp.get("candidates", []))
    actual_candidates = sorted({c["inn"] for c in result["candidates"]})
    row = {
        "id": case["id"], "type": case["type"], "query": case["query"],
        "pass_condition": case["pass_condition"],
        "expected_status": exp["status"], "expected_inn": exp["inn"], "expected_candidates": expected_candidates,
        "expected_fragments": need, "status": result["status"], "inn": company, "candidates": actual_candidates,
        "status_ok": result["status"] == exp["status"] and company == exp["inn"]
        and actual_candidates == expected_candidates,
        "recall": sum(i in got for i in need) / len(need) if need else None,
        "missing": [i for i in need if i not in got], "got": got,
        "unexpected_when_empty": got if not need else [],
        "foreign": sum(f["inn"] != exp["inn"] for f in result["fragments"]),
        "leaked": [t for t in exp.get("forbidden_text", []) if t in text],
    }
    row["passed"] = (row["status_ok"] and not row["missing"] and not row["foreign"]
                     and not row["leaked"] and not row["unexpected_when_empty"])
    return row


def report(summary, rows):
    """Таблица для чтения: вход, эталон, условие, факт."""
    lines = [f"# Результаты на наборе {summary['set']}", "",
             "Файл создаёт `python evaluate.py --save`.", "",
             f"Recall@{summary['k']} = {summary['recall_at_k']}, точность статуса и идентификации = {summary['status_accuracy']}, "
             f"пройдено {summary['passed']} из {summary['cases']}.", "",
             "| № | Тип | Запрос | Ожидаем | Условие прохождения | Получили | Recall | Итог |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        expected = r["expected_status"] + "".join(f"<br>`{i}`" for i in r["expected_fragments"])
        if r["expected_inn"]:
            expected += f"<br>ИНН: `{r['expected_inn']}`"
        if r["expected_candidates"]:
            expected += "<br>Кандидаты: " + ", ".join(r["expected_candidates"])
        actual = r["status"]
        if r["inn"]:
            actual += f"<br>ИНН: `{r['inn']}`"
        if r["candidates"]:
            actual += "<br>Кандидаты: " + ", ".join(r["candidates"])
        actual += "".join(f"<br>`{i}`" for i in r["got"])
        recall = "—" if r["recall"] is None else f"{r['recall']:.2f}"
        lines.append(f"| {r['id']} | {TYPES[r['type']]} | {r['query'] or '(пустой запрос)'} | {expected} | "
                     f"{r['pass_condition']} | {actual} | {recall} | {'✅' if r['passed'] else '❌'} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=("dev", "test"), default="test")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k должен быть положительным")
    cases = [json.loads(x) for x in Path(f"tests/{args.set}.jsonl").read_text(encoding="utf-8").splitlines()]
    builder = ContextBuilder()
    rows = [check(c, builder.build(c["query"], args.k)) for c in cases]

    for r in rows:
        recall = "—" if r["recall"] is None else f"{r['recall']:.2f}"
        print(f"{'PASS' if r['passed'] else 'FAIL'} {r['id']} {r['type']:8} status={r['status']:17} recall={recall} "
              f"{r['query'][:60]}" + (f"\n     нет: {r['missing']}" if r["missing"] else ""))
    recalls = [r["recall"] for r in rows if r["recall"] is not None]
    # Ожидаемый Recall@K, если брать K случайных фрагментов нужной компании.
    pools = defaultdict(int)
    for f in builder.fragments:
        pools[f["inn"]] += 1
    chance = [min(1, args.k / pools[c["expected"]["inn"]]) for c in cases if c["expected"]["fragments"]]
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r["passed"])
    summary = {
        "set": args.set, "k": args.k, "cases": len(rows), "cases_with_fragments": len(recalls),
        "recall_at_k": round(sum(recalls) / len(recalls), 3),
        "random_recall_at_k": round(sum(chance) / len(chance), 3),
        "status_accuracy": round(sum(r["status_ok"] for r in rows) / len(rows), 3),
        "passed": sum(r["passed"] for r in rows),
        "passed_by_type": {t: f"{sum(v)}/{len(v)}" for t, v in by_type.items()},
        "foreign_fragments": sum(r["foreign"] for r in rows), "leaks": sum(len(r["leaked"]) for r in rows),
        "unexpected_fragments_when_empty": sum(len(r["unexpected_when_empty"]) for r in rows),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.save:
        out = Path("results") / f"{args.set}.json"
        out.with_suffix(".md").write_text(report(summary, rows), encoding="utf-8")
        out.write_text(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
