"""Пересчёт таблиц из журнала без API; числовая модель и график при заполненных допущениях."""
import argparse
import html
import json
import math
from pathlib import Path
from statistics import mean

from .benchmark import number, complete_sum, write_json

METRICS = ("seconds", "input_tokens", "output_tokens", "total_tokens")


def quantile(values, q):
    """Линейная интерполяция (R type 7), от 0 до 1."""
    values = sorted(values)
    if not values:
        return None
    h = (len(values)-1)*q
    a, b = math.floor(h), math.ceil(h)
    return values[a] + (values[b]-values[a])*(h-a)


def summarize(manifest, rows):
    expected = manifest["case_ids"]
    specs = manifest["models"]
    allowed = {(s["model"], case) for s in specs for case in expected}
    actual = [(r["model"], r["case_id"]) for r in rows]
    if len(set(actual)) != len(actual) or not set(actual) <= allowed:
        raise ValueError("Повторные или посторонние строки в журнале.")
    groups = []
    for spec in specs:
        model = spec["model"]
        group = [r for r in rows if r["model"] == model]
        solved = sum(r["solved"] for r in group)
        present = len(group) == len(expected)
        stats = {}
        for metric in METRICS:
            vals = []
            for row in group:
                value = (complete_sum([row["input_tokens"], row["output_tokens"]])
                         if metric == "total_tokens" else row[metric])
                if value is not None:
                    vals.append(value)
            stats[metric] = {"n": len(vals), "missing": len(group)-len(vals),
                             **{f"p{int(q*100)}": quantile(vals, q) for q in (0.5, 0.9, 0.95)}}
        cost = complete_sum([r["cost_usd"] for r in group])
        input_total = complete_sum([r["input_tokens"] for r in group])
        output_total = complete_sum([r["output_tokens"] for r in group])
        example = next((r for r in group if r["calls"] and r["cost_usd"] is not None), None)
        groups.append({
            "example_run": {"case_id": example["case_id"], "attempt_costs_usd": [a["cost_usd"] for a in example["attempts"]],
                            "input_tokens": example["input_tokens"], "output_tokens": example["output_tokens"],
                            "total_cost_usd": example["cost_usd"]} if example else None,
            "model": model, "reference_benchmark": manifest.get("set") == "test" and not manifest.get("subset", False), "provider_requested": spec.get("provider") if spec.get("provider_pin_verified") else None,
            "providers_observed": sorted({a["provider"] for r in group for a in r["attempts"] if a["provider"]}),
            "model_versions_observed": sorted({a["response_model"] for r in group for a in r["attempts"] if a["response_model"]}),
            "runs": len(group), "expected_runs": len(expected), "complete": present,
            "solved": solved, "not_solved": len(group)-solved,
            "calls": sum(r["calls"] for r in group),
            "api_error_runs": sum(r["outcome"] == "api_error" for r in group),
            "failed_attempts": sum(bool(a["error"]) for r in group for a in r["attempts"]),
            "invalid_output_runs": sum(r["outcome"] == "invalid_output" for r in group),
            "missing_cost_runs": sum(r["cost_usd"] is None for r in group),
            "cost_usd": cost if group else None,
            "cost_per_solved_usd": cost/solved if present and cost is not None and solved else None,
            "input_total": input_total, "output_total": output_total,
            "context_seconds_total": sum(r["context_seconds"] for r in group),
            "quantiles": stats,
        })
    return groups


def nonnegative(conf, key, positive=False):
    v = number(conf.get(key))
    if v is None or (positive and v <= 0):
        raise ValueError(f"Заполните параметр {key}.")
    return v


def compare(groups, config):
    """Месячный бюджет в USD. Локальная производительность — сценарная, не замер API."""
    if config.get("currency") != "USD":
        raise ValueError("В этой версии используется USD; пересчитайте рублёвые котировки по одному курсу.")
    n = nonnegative(config, "monthly_solved_tasks", True)
    if int(n) != n:
        raise ValueError("monthly_solved_tasks — целое число.")
    api_fixed = nonnegative(config, "api_fixed_month_usd")
    external_fixed = nonnegative(config, "external_fixed_month_usd")
    external_variable = nonnegative(config, "external_per_solved_usd")
    fee = nonnegative(config, "api_credit_fee_fraction")
    lines = []
    for group in groups:
        if group.get("reference_benchmark") is False:
            raise ValueError("Месячный вывод строится на полном test-прогоне, а не smoke/dev.")
        if group["cost_per_solved_usd"] is None:
            raise ValueError(f"{group['model']}: нельзя оценить цену решения (нет полного журнала/стоимости/успехов).")
        variable = group["cost_per_solved_usd"]*(1+fee)+external_variable
        fixed = api_fixed+external_fixed
        lines.append({"name": group["model"], "fixed": fixed, "variable": variable,
                      "at_expected": fixed+n*variable, "full_cost_per_solved": fixed/n+variable,
                      "kind": "api"})
    server = config["server"]
    model = server["model"]
    matching = next((g for g in groups if g["model"] == model), None)
    if not matching or not matching["solved"] or matching["input_total"] is None or matching["output_total"] is None:
        raise ValueError("Нет полных токенов выбранной открытой модели.")
    for key in ("configuration", "price_source", "throughput_source", "assumptions", "as_of"):
        if not server.get(key):
            raise ValueError(f"Заполните обоснование server.{key}.")
    capex = nonnegative(server, "purchase_usd", True)
    lifetime = nonnegative(server, "lifetime_months", True)
    hours = nonnegative(server, "powered_hours_month", True)
    if hours > 744:
        raise ValueError("Число часов работы в месяце превышает 31×24.")
    utilization = nonnegative(server, "usable_fraction", True)
    if utilization > 1:
        raise ValueError("usable_fraction должна быть не больше 1.")
    prefill = nonnegative(server, "prefill_tokens_per_second", True)
    decode = nonnegative(server, "decode_tokens_per_second", True)
    overhead = nonnegative(server, "overhead_seconds_per_call")
    idle_kw = nonnegative(server, "idle_kw")
    incremental_kw = nonnegative(server, "incremental_busy_kw")
    electricity = nonnegative(server, "electricity_usd_per_kwh")
    hosting = nonnegative(server, "hosting_month_usd")
    maintenance = nonnegative(server, "maintenance_month_usd")
    solved = matching["solved"]
    # Суммы всех фактических запусков, включая неудачные, на успешно решённую задачу.
    gpu_s = (matching["input_total"]/prefill+matching["output_total"]/decode+
             matching["calls"]*overhead)/solved
    cpu_s = matching["context_seconds_total"]/solved
    elapsed_s = gpu_s+cpu_s  # Последовательный консервативный режим.
    if elapsed_s <= 0:
        raise ValueError("Нулевая расчётная длительность.")
    capacity = math.floor(hours*3600*utilization/elapsed_s)
    fixed = capex/lifetime+hours*idle_kw*electricity+hosting+maintenance+external_fixed
    variable = gpu_s/3600*incremental_kw*electricity+external_variable
    server_line = {"name": "Свой сервер: "+model, "fixed": fixed, "variable": variable,
                   "capacity": capacity, "kind": "server",
                   "at_expected": fixed+variable*n if n <= capacity else None,
                   "full_cost_per_solved": fixed/n+variable if n <= capacity else None,
                   "estimated_seconds_per_solved": elapsed_s}
    intersections = []
    for api in lines:
        slope_diff = api["variable"]-variable
        x = (fixed-api["fixed"])/slope_diff if slope_diff != 0 else None
        intersections.append({"api": api["name"], "tasks": x,
                              "within_capacity": x is not None and 0 <= x <= capacity})
    def cheaper_interval(apis):
        # Решаем строгие линейные неравенства по целому числу решённых задач.
        lower, upper = 0, capacity
        for api in apis:
            d = api["variable"]-variable
            c = fixed-api["fixed"]
            if d > 0:
                lower = max(lower, math.floor(c/d)+1)
            elif d < 0:
                upper = min(upper, math.ceil(c/d)-1)
            elif c >= 0:
                return None
        return [lower, upper] if lower <= upper else None
    own_api = next(api for api in lines if api["name"] == model)
    return {"currency": "USD", "monthly_solved_tasks": int(n), "lines": lines+[server_line],
            "intersections": intersections, "server_cheaper_than_same_model_api": cheaper_interval([own_api]),
            "server_cheaper_than_all_apis": cheaper_interval(lines),
            "lowest_at_expected": min((line for line in lines+[server_line] if line["at_expected"] is not None),
                                      key=lambda line: line["at_expected"])["name"],
            "server_assumptions": server}


def format_num(v):
    return "н/д" if v is None else f"{v:.6g}" if isinstance(v, (int, float)) else str(v)


def report(groups, economics=None):
    text = ["# Чекпоинт 3 — расчёт по журналу",
            "", "p50/p90/p95 — линейная интерполяция Type 7; отсутствующие значения исключаются отдельно по каждой метрике, n указан. "
            "Даже при 36 наблюдениях p95 определяется несколькими крайними значениями, поэтому это оценка, а не гарантированный SLA.",
            "", "| Модель | Запуски | Решено | Вызовы | Ошибки API | Ошибочные попытки | Некорректный результат | Пропуски цены | Сумма, USD | USD/решение |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        text.append(f"| {g['model']} | {g['runs']}/{g['expected_runs']} | {g['solved']} | {g['calls']} | {g['api_error_runs']} | {g['failed_attempts']} | {g['invalid_output_runs']} | {g['missing_cost_runs']} | {format_num(g['cost_usd'])} | {format_num(g['cost_per_solved_usd'])} |")
    for g in groups:
        text += ["", f"### {g['model']}", f"Провайдеры: {', '.join(g['providers_observed']) or 'не получены'}; версии: {', '.join(g['model_versions_observed']) or 'не получены'}.",
                 "", "| Метрика | n | Пропуски | p50 | p90 | p95 |", "|---|---:|---:|---:|---:|---:|"]
        for metric, stat in g["quantiles"].items():
            text.append("| " + " | ".join([metric]+[format_num(stat[k]) for k in ("n","missing","p50","p90","p95")]) + " |")
        example = g["example_run"]
        if example:
            parts = " + ".join(format_num(v) for v in example["attempt_costs_usd"])
            text += ["", f"Пример: {example['case_id']}, вход {format_num(example['input_tokens'])}, выход {format_num(example['output_tokens'])} токенов. "
                     f"Стоимость = {parts} = {format_num(example['total_cost_usd'])} USD по usage.cost всех попыток; кэш и reasoning не начисляются повторно."]
    if economics:
        text += ["", "## Месячная экономика", f"Нагрузка: {economics['monthly_solved_tasks']} решённых задач/мес.",
                 "", "| Вариант | Постоянные, USD/мес | Переменные, USD/решение | Бюджет, USD/мес | Полная цена, USD/решение |",
                 "|---|---:|---:|---:|---:|"]
        for line in economics["lines"]:
            text.append("| " + " | ".join([line["name"]]+[format_num(line[k]) for k in ("fixed","variable","at_expected","full_cost_per_solved")]) + " |")
        text += ["", f"Предел сервера: {economics['lines'][-1]['capacity']} решённых задач/мес.",
                 f"Сервер дешевле API той же модели: {economics['server_cheaper_than_same_model_api'] or 'нет диапазона в пределах мощности'}.",
                 f"Сервер дешевле всех API: {economics['server_cheaper_than_all_apis'] or 'нет диапазона в пределах мощности'}.",
                 f"Минимальная стоимость при ожидаемой нагрузке: {economics['lowest_at_expected']}.",
                 "Окончательный выбор для пилота требует сопоставить указанную стоимость с фактическим p95 и приемлемым временем ожидания."]
    return "\n".join(text)+"\n"


def svg_chart(e):
    """Один график, серверная линия ограничена рассчитанной мощностью."""
    lines = e["lines"]
    cap = lines[-1]["capacity"]
    expected = e["monthly_solved_tasks"]
    xmax = max(1, cap, expected)*1.12
    ymax = max(1e-6, *(line["fixed"]+line["variable"]*(min(xmax,cap) if line["kind"]=="server" else xmax)
                        for line in lines))*1.12
    left, top, width, height = 88, 55, 820, 420
    X = lambda x: left+width*x/xmax
    Y = lambda y: top+height*(1-y/ymax)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="650" viewBox="0 0 1000 650">',
             '<rect width="1000" height="650" fill="white"/>',
             '<g font-family="Arial,sans-serif" fill="#172334" font-size="12">',
             '<text x="88" y="27" font-size="19" font-weight="bold">Полная стоимость: API и собственный сервер</text>']
    for i in range(6):
        x, y = xmax*i/5, ymax*i/5
        parts += [f'<path d="M {left} {Y(y)} H {left+width}" stroke="#e0e5eb"/>',
                  f'<text x="{left-8}" y="{Y(y)+4}" text-anchor="end">{y:,.2f}</text>',
                  f'<text x="{X(x)}" y="{top+height+17}" text-anchor="middle">{x:,.0f}</text>']
    parts += [f'<path d="M {left} {top} V {top+height} H {left+width}" stroke="#334155" fill="none"/>',
              f'<text x="{left+width/2}" y="{top+height+36}" text-anchor="middle">Решённые задачи / месяц</text>',
              f'<text x="19" y="{top+height/2}" transform="rotate(-90 19 {top+height/2})" text-anchor="middle">USD / месяц</text>']
    colors = ["#2563eb", "#0f766e", "#c2410c", "#7c3aed", "#be185d"]
    for i, line in enumerate(lines):
        color = colors[i % len(colors)]
        end = cap if line["kind"]=="server" else xmax
        parts += [f'<path d="M {X(0)} {Y(line["fixed"])} L {X(end)} {Y(line["fixed"]+end*line["variable"])}" stroke="{color}" stroke-width="2.8" fill="none"/>',
                  f'<path d="M 88 {535+i*21} h 24" stroke="{color}" stroke-width="3"/>',
                  f'<text x="120" y="{539+i*21}">{html.escape(line["name"])}</text>']
    for x, label, color in [(expected, "Ожидаемая нагрузка", "#475569"), (cap, "Предел сервера", "#7c3aed")]:
        parts += [f'<path d="M {X(x)} {top} V {top+height}" stroke="{color}" stroke-dasharray="4 4"/>']
    # Метки пересечений нумерованы в нижней легенде, чтобы не перекрывать линии.
    for i, item in enumerate(e["intersections"]):
        if item["within_capacity"]:
            x = item["tasks"]
            y = lines[-1]["fixed"]+x*lines[-1]["variable"]
            parts += [f'<circle cx="{X(x)}" cy="{Y(y)}" r="5" fill="#111827" stroke="white"/>',
                      f'<text x="{X(x)+8}" y="{Y(y)-8}" font-weight="bold">{i+1}</text>']
    parts += [f'<text x="560" y="539">Ожидаемая нагрузка: {expected:,}</text>',
              f'<text x="560" y="560">Предел сервера: {cap:,}</text>']
    for i, item in enumerate(e["intersections"]):
        if item["within_capacity"]:
            parts.append(f'<text x="560" y="{581+i*17}">{i+1}: {html.escape(item["api"])} — {item["tasks"]:,.0f}</text>')
    parts += ["</g></svg>"]
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--economics", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir/"manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (args.run_dir/"runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    groups = summarize(manifest, rows)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"summary.json", groups)
    (args.out/"summary.md").write_text(report(groups), encoding="utf-8")
    if args.economics:
        e = compare(groups, json.loads(args.economics.read_text(encoding="utf-8")))
        write_json(args.out/"economics.json", e)
        (args.out/"summary.md").write_text(report(groups, e), encoding="utf-8")
        (args.out/"monthly.svg").write_text(svg_chart(e), encoding="utf-8")


if __name__ == "__main__":
    main()
