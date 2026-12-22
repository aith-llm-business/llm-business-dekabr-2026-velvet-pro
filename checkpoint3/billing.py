"""Сверка публичных ставок со стоимостью в журнале без изменения измеренных записей."""
from .benchmark import number

def calculate_charges(groups, rows, tariffs):
    result = []
    for group in groups:
        model = group["model"]
        rates_by_provider = tariffs["models"][model]
        total, verified, estimated = 0., 0, 0
        complete = True
        for row in (r for r in rows if r["model"] == model):
            attempts = []
            for a in row["attempts"]:
                rate = rates_by_provider.get(a["provider"] or "unreported")
                i, o, c = a["input_tokens"], a["output_tokens"], a["cached_tokens"]
                estimate = None
                if rate and number(i) is not None and number(o) is not None:
                    # Для Haiku API не сообщает кэш; цена без скидки является оценкой.
                    effective_cache = c if c is not None else 0
                    if 0 <= effective_cache <= i:
                        estimate = round(((i-effective_cache)*rate["input_per_million"]
                            + effective_cache*rate["cache_read_per_million"] + o*rate["output_per_million"])/1e6, 12)
                if estimate is None:
                    complete = False
                else:
                    total += estimate
                    if a["cost_usd"] is None:
                        estimated += 1
                    elif abs(estimate-a["cost_usd"]) <= 1e-9:
                        verified += 1
                    else:
                        raise ValueError(f"{model} {row['case_id']}: публичная ставка не совпала с usage.cost")
                attempts.append({"provider": a["provider"], "input_tokens": i, "output_tokens": o,
                    "cached_tokens": c, "reasoning_tokens": a["reasoning_tokens"], "rates": rate,
                    "tariff_estimate_usd": estimate, "measured_api_cost_usd": a["cost_usd"]})
            values = [a["tariff_estimate_usd"] for a in attempts]
            result.append({"model": model, "case_id": row["case_id"], "solved": row["solved"],
                "outcome": row["outcome"], "measured_api_cost_usd": row["cost_usd"],
                "tariff_estimate_usd": round(sum(values),12) if all(v is not None for v in values) else None,
                "cost_source": "local_no_api" if not attempts else "usage.cost" if row["cost_usd"] is not None else "public_tariff_estimate_no_cache_details",
                "attempts": attempts})
        if complete and group.get("dashboard"):
            low, high = group["dashboard"]["conservative_interval_usd"]
            if not low-1e-9 <= total <= high+1e-9:
                raise ValueError(f"{model}: сумма по ставкам не согласуется с панелью Disputa")
        group["tariff_total_usd"] = round(total,12) if complete else None
        group["tariff_attempts_verified"] = verified
        group["tariff_attempts_estimated"] = estimated
    return result
