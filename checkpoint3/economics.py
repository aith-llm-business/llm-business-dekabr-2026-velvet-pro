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
            "cost_source": "usage.cost" if cost is not None else None,
            "cost_per_solved_usd": cost/solved if present and cost is not None and solved else None,
            "input_total": input_total, "output_total": output_total,
            "context_seconds_total": sum(r["context_seconds"] for r in group),
            "quantiles": stats,
            "api_branch_seconds": {"n": sum(r["calls"] > 0 for r in group),
                **{f"p{int(q*100)}": quantile([r["seconds"] for r in group if r["calls"] > 0], q)
                   for q in (0.5, 0.9, 0.95)}},
        })
    return groups


def reconcile_dashboard(groups, rows, evidence):
    """Сверка округлённых агрегатов Disputa. Не подменяем неизвестную точную цену нулём."""
    models = evidence.get("models", {})
    reconciled = []
    for group in groups:
        ev = models.get(group["model"])
        if ev is None:
            continue
        model = group["model"]
        if ev.get("exclusive_window_confirmed") is not True:
            raise ValueError(f"{model}: окно расходов не изолировано от других запросов команды.")
        if not ev.get("source") or not ev.get("before_evidence") or not ev.get("after_evidence"):
            raise ValueError(f"{model}: нужны ссылка и ссылки/имена доказательств до и после.")
        before, after = ev["before"], ev["after"]
        for field in ("calls", "input_tokens", "output_tokens"):
            if number(before.get(field)) is None or number(after.get(field)) is None:
                raise ValueError(f"{model}: не заполнено {field} до/после.")
            value = after[field]-before[field]
            expected = group[{"calls": "calls", "input_tokens": "input_total", "output_tokens": "output_total"}[field]]
            # Панель сокращает токены до десятых долей тысячи. Счётчик вызовов точен.
            tolerance = sum(snap.get(field + "_resolution", 0) for snap in (before, after))
            if field == "calls":
                tolerance = 0
            if expected is None or abs(value-expected) > tolerance:
                raise ValueError(f"{model}: {field}: дельта панели {value}, журнал {expected}; допуск {tolerance}, нельзя утверждать сверку.")
        resolution = nonnegative(ev, "display_resolution_usd", True)
        start = nonnegative(before, "cost_usd")
        end = nonnegative(after, "cost_usd")
        delta = round(end-start, 10)
        if delta < 0:
            raise ValueError(f"{model}: счётчик расходов уменьшился.")
        # Консервативная неопределённость: до одного шага отображения на каждое считывание.
        tolerance = sum(snap.get("cost_resolution_usd", resolution) for snap in (before, after))
        cost_low = max(0, delta-tolerance)
        cost_high = delta+tolerance
        api_cost = group.get("cost_usd")
        if api_cost is not None and not cost_low-1e-10 <= api_cost <= cost_high+1e-10:
            raise ValueError(f"{model}: точная сумма usage.cost не согласуется с округлённой панелью.")
        group["dashboard"] = {
            "source": ev["source"], "before_evidence": ev["before_evidence"], "after_evidence": ev["after_evidence"],
            "before": before, "after": after, "display_resolution_usd": resolution,
            "observed_difference_usd": delta,
            "conservative_interval_usd": [cost_low, cost_high],
        }
        if api_cost is None:
            group["cost_usd"] = delta
            group["cost_source"] = "dashboard_display_delta"
            group["cost_per_solved_usd"] = delta/group["solved"] if group["complete"] and group["solved"] and delta > 0 else None
            group["cost_per_solved_interval_usd"] = [cost_low/group["solved"], cost_high/group["solved"]] if group["solved"] else None
        # Не приписываем сумму агрегата отдельным запускам. Индивидуальные значения
        # переносим только при наличии доказательств и явном соответствии case_id → строка.
        paid_rows = [r for r in rows if r["model"] == model and r["calls"] > 0]
        individual = ev.get("displayed_calls", [])
        seen = set()
        for item in individual:
            case_id = item.get("case_id")
            if case_id in seen:
                raise ValueError(f"{model}: дублирующийся case_id {case_id}.")
            seen.add(case_id)
            r = next((r for r in paid_rows if r["case_id"] == case_id), None)
            v = number(item.get("displayed_cost_usd"))
            if not r or r["calls"] != 1 or v is None or not item.get("evidence"):
                raise ValueError(f"{model}: не доказано соответствие отдельного вызова {case_id}.")
            reconciled.append({"model": model, "case_id": case_id, "input_tokens": r["input_tokens"],
                               "output_tokens": r["output_tokens"], "displayed_cost_usd": v,
                               "display_resolution_usd": resolution, "evidence": item["evidence"],
                               "cost_source": "dashboard_recent_call_rounded"})
        if len(individual) == len(paid_rows) and individual:
            total_display = sum(item["displayed_cost_usd"] for item in individual)
            if abs(total_display-delta) > (len(individual)+2)*resolution+1e-10:
                raise ValueError(f"{model}: сумма отображаемых вызовов не согласуется с агрегатом в пределах округления.")
        group["dashboard_individual_calls_matched"] = len(individual)
        group["dashboard_example"] = next((r for r in reconciled if r["model"] == model), None)
    return reconciled


def load_runs(paths):
    manifests, all_rows = [], []
    for path in paths:
        manifests.append(json.loads((path/"manifest.json").read_text(encoding="utf-8")))
        all_rows += [json.loads(line) for line in (path/"runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    base = manifests[0]
    if len(manifests) > 1:
        for other in manifests[1:]:
            for field in ("set", "case_ids", "test_sha256", "playbook_sha256", "prompt_sha256"):
                if base.get(field) != other.get(field):
                    raise ValueError(f"Несопоставимые прогоны: {field}.")
        specs = [spec for m in manifests for spec in m["models"]]
        if len({spec["model"] for spec in specs}) != len(specs):
            raise ValueError("Повторная модель в нескольких каталогах: выберите один контрольный прогон.")
        base = dict(base, models=specs, subset=any(m.get("subset") for m in manifests))
    return base, all_rows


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
        line = {"name": group["model"], "fixed": fixed, "variable": variable,
                "at_expected": fixed+n*variable, "full_cost_per_solved": fixed/n+variable, "kind": "api"}
        if group.get("cost_per_solved_interval_usd"):
            line["monthly_interval_usd"] = [fixed+n*(v*(1+fee)+external_variable)
                                           for v in group["cost_per_solved_interval_usd"]]
        lines.append(line)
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
            "", "| Модель | Запуски | Решено | Вызовы | Ошибки API | Ошибочные попытки | Некорректный результат | Пропуски цены API | Сумма, USD | USD/решение | Источник цены |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for g in groups:
        text.append(f"| {g['model']} | {g['runs']}/{g['expected_runs']} | {g['solved']} | {g['calls']} | {g['api_error_runs']} | {g['failed_attempts']} | {g['invalid_output_runs']} | {g['missing_cost_runs']} | {format_num(g['cost_usd'])} | {format_num(g['cost_per_solved_usd'])} | {g.get('cost_source') or 'неизвестно'} |")
    for g in groups:
        text += ["", f"### {g['model']}", f"Провайдеры: {', '.join(g['providers_observed']) or 'не получены'}; версии: {', '.join(g['model_versions_observed']) or 'не получены'}.",
                 "", "| Метрика | n | Пропуски | p50 | p90 | p95 |", "|---|---:|---:|---:|---:|---:|"]
        for metric, stat in g["quantiles"].items():
            text.append("| " + " | ".join([metric]+[format_num(stat[k]) for k in ("n","missing","p50","p90","p95")]) + " |")
        a = g["api_branch_seconds"]
        text += ["", f"Только запуски с API (n={a['n']}): p50/p90/p95 полного времени = "
                 f"{format_num(a['p50'])} / {format_num(a['p90'])} / {format_num(a['p95'])} с."]
        if g.get("dashboard"):
            d = g["dashboard"]
            text += ["", f"Сверено по панели Disputa: {format_num(d['after']['cost_usd'])} − {format_num(d['before']['cost_usd'])} = {format_num(d['observed_difference_usd'])} USD.",
                     f"Консервативный интервал округления панели: {d['conservative_interval_usd']} USD.",
                     f"Дельта вызовов точная; дельты токенов согласуются с журналом в пределах разрешения панели. Сопоставлены отдельные отображаемые вызовы: {g['dashboard_individual_calls_matched']}/{g['calls']}.",
                     f"Источник итоговой цены: {g['cost_source']}. Нули на панели не доказывают бесплатность."]
            ex = g.get("dashboard_example")
            if ex:
                text.append(f"Пример: {ex['case_id']}, {ex['input_tokens']} входных и {ex['output_tokens']} выходных токенов; один вызов на панели = {ex['displayed_cost_usd']:.3f} USD (округлено), источник: {ex['evidence']}.")
        if g.get("tariff_total_usd") is not None:
            text += ["", f"Сумма по публичным ставкам: {g['tariff_total_usd']:.8f} USD; "
                     f"сверено точных вызовов: {g['tariff_attempts_verified']}; оценено без usage.cost: {g['tariff_attempts_estimated']}. "
                     "Подробности: charges.jsonl. Оценки не заменяют измеренную цену."]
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
        for line in economics["lines"]:
            if line.get("monthly_interval_usd"):
                text.append(f"Интервал месячных расходов {line['name']} из-за точности панели: {line['monthly_interval_usd']} USD (график по центральной оценке).")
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
    for x, label, color in [(expected, "Пилот", "#475569"), (cap, "Предел сервера", "#7c3aed")]:
        parts += [f'<path d="M {X(x)} {top} V {top+height}" stroke="{color}" stroke-dasharray="4 4" stroke-width="1.5"/>',
                  f'<text x="{X(x)+5 if x == expected else X(x)-5}" y="{top+15}" text-anchor="{"start" if x == expected else "end"}" font-size="12" fill="{color}">{label}: {x:,.0f}</text>']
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
        if item["tasks"] is not None and item["tasks"] >= 0:
            status = f"{i+1}: " if item["within_capacity"] else "вне мощности: "
            parts.append(f'<text x="560" y="{581+i*17}" font-size="11">{status}{html.escape(item["api"])} — {item["tasks"]:,.0f}</text>')
    parts += ["</g></svg>"]
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="+")
    parser.add_argument("--economics", type=Path)
    parser.add_argument("--dashboard", type=Path, help="Снимки расходов до/после с фактическими доказательствами.")
    parser.add_argument("--tariffs", type=Path, help="Снимок опубликованных тарифов для сверки и оценок отдельных вызовов.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest, rows = load_runs(args.run_dir)
    groups = summarize(manifest, rows)
    reconciled = reconcile_dashboard(groups, rows, json.loads(args.dashboard.read_text(encoding="utf-8"))) if args.dashboard else None
    args.out.mkdir(parents=True, exist_ok=False)
    if reconciled is not None:
        with (args.out/"dashboard_calls.jsonl").open("x", encoding="utf-8") as file:
            for item in reconciled:
                file.write(json.dumps(item, ensure_ascii=False)+"\n")
    if args.tariffs:
        from .billing import calculate_charges
        charges = calculate_charges(groups, rows, json.loads(args.tariffs.read_text(encoding="utf-8")))
        with (args.out/"charges.jsonl").open("x", encoding="utf-8") as file:
            for charge in charges:
                file.write(json.dumps(charge, ensure_ascii=False)+"\n")
    write_json(args.out/"summary.json", groups)
    (args.out/"summary.md").write_text(report(groups), encoding="utf-8")
    if args.economics:
        e = compare(groups, json.loads(args.economics.read_text(encoding="utf-8")))
        write_json(args.out/"economics.json", e)
        (args.out/"summary.md").write_text(report(groups, e), encoding="utf-8")
        (args.out/"monthly.svg").write_text(svg_chart(e), encoding="utf-8")


if __name__ == "__main__":
    main()
