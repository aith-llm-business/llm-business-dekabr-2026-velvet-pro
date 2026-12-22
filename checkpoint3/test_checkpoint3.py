"""Локальные unit-тесты; ни одного сетевого обращения."""
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from io import BytesIO
from unittest.mock import patch
from xml.etree import ElementTree

from context_builder import ContextBuilder
from .benchmark import (
    ROOT, attempt_record, load_cases, load_playbook, run_case, complete_sum,
    BASE_URL, ENDPOINT, NoRedirect, call_model, load_specs, key_from_env, main as benchmark_main,
)
from .economics import quantile, summarize, compare, report, svg_chart, reconcile_dashboard

SPEC = {"model": "test/model", "provider": "test-provider"}


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = ContextBuilder(str(ROOT/"data"))
        cls.cases = load_cases("test")
        cls.playbook, _ = load_playbook()

    def fake(self, spec, messages):
        self.assertIn("Регламент", messages[0]["content"])
        return attempt_record({
            "id": "test-only", "model": spec["model"], "provider": "test-provider",
            "choices": [{"finish_reason": "stop", "message": {"content": "Факт [severny-profil--site#2]"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "cost": 0.002}
        }, 0.25, 200)

    def test_valid_answer(self):
        row, answer = run_case(self.builder, self.cases[0], SPEC, self.playbook, self.fake)
        self.assertTrue(row["solved"])
        self.assertEqual(row["calls"], 1)
        self.assertEqual(row["cost_usd"], .002)
        self.assertNotIn("answer", row)

    def test_no_model_on_non_ok(self):
        case = next(c for c in self.cases if c["expected"]["status"] == "ambiguous"
                    and self.builder.build(c["query"])["status"] == "ambiguous")
        def never(*args):
            self.fail("Unexpected LLM call")
        row, answer = run_case(self.builder, case, SPEC, self.playbook, never)
        self.assertTrue(row["solved"])
        self.assertEqual((row["calls"], row["input_tokens"], row["cost_usd"]), (0, 0, 0))

    def test_retry_and_cost(self):
        calls = []
        def caller(s, m):
            calls.append(1)
            if len(calls) == 1:
                return attempt_record({"usage": {"prompt_tokens": 10, "completion_tokens": 2,
                                                 "cost": 0.001}}, .1, 503, "http_503")
            return self.fake(s, m)
        row, _ = run_case(self.builder, self.cases[0], SPEC, self.playbook, caller, 1, lambda _: None)
        self.assertTrue(row["solved"])
        self.assertEqual(row["input_tokens"], 130)
        self.assertAlmostEqual(row["cost_usd"], .003)
        self.assertEqual(len(row["attempts"]), 2)

    def test_missing_usage(self):
        a, _ = attempt_record({}, 1.0, 503, "http_503")
        self.assertIsNone(a["cost_usd"])
        self.assertIsNone(complete_sum([a["cost_usd"], .002]))

    def test_wrong_citation(self):
        def caller(s, m):
            a, _ = self.fake(s,m)
            return a, "Факт [wrong-source#1]"
        row, _ = run_case(self.builder, self.cases[0], SPEC, self.playbook, caller)
        self.assertFalse(row["solved"])
        self.assertEqual(row["outcome"], "invalid_output")

    def test_regression_and_full_suite(self):
        self.assertEqual(len(self.cases), 36)
        rows = [run_case(self.builder, c, SPEC, self.playbook, self.fake)[0] for c in self.cases]
        self.assertEqual(sum(r["context_passed"] for r in rows), 25)
        self.assertEqual(sum(r["calls"] for r in rows), 19)
        groups = summarize({"case_ids": [c["id"] for c in self.cases], "models": [SPEC]}, rows)
        self.assertEqual(groups[0]["runs"], 36)
        self.assertEqual(groups[0]["quantiles"]["total_tokens"]["n"], 36)
        self.assertIn("36/36", report(groups))
        self.assertIsNone(summarize({"case_ids": [c["id"] for c in self.cases], "models": [SPEC]}, rows[:-1])[0]["cost_per_solved_usd"])

    def test_quantile_total(self):
        self.assertEqual(quantile([1, 5, 9], .5), 5)
        self.assertAlmostEqual(quantile([1, 5, 9], .95), 8.6)
        self.assertIsNone(quantile([], .95))


class GatewayTests(unittest.TestCase):
    def test_gateway_only_and_no_unverified_extensions(self):
        class FakeResponse(BytesIO):
            status = 200
        obj = {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": .001}}
        spec = {"model": "claude-haiku-5-5", "temperature": .2, "max_tokens": 4096,
                "provider": "unknown", "reasoning": {"effort": "low"}}
        with patch("checkpoint3.benchmark.OPENER.open", return_value=FakeResponse(json.dumps(obj).encode())) as opened:
            row, _ = call_model(spec, [{"role": "user", "content": "test"}], "fake-for-unit-test", 2)
            req = opened.call_args.args[0]
            self.assertEqual(req.full_url, ENDPOINT)
            self.assertEqual(ENDPOINT, BASE_URL+"/chat/completions")
            data = json.loads(req.data)
            self.assertNotIn("provider", data)
            self.assertNotIn("reasoning", data)
            self.assertNotIn("temperature", data)
            self.assertNotIn("stream", data)
            self.assertEqual(data["max_tokens"], 4096)
            self.assertEqual(row["cost_usd"], .001)
        self.assertIsNone(NoRedirect().redirect_request(None, None, 302, "", None, "https://example.org"))
    
    def test_openai_key_not_used_without_correct_address(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-only", "OPENAI_BASE_URL": "https://api.openai.com/v1"}, clear=True):
            with patch("checkpoint3.benchmark.ROOT") as root:
                root.__truediv__.return_value.is_file.return_value = False
                with self.assertRaises(ValueError):
                    key_from_env()

    def test_catalog_config(self):
        specs = load_specs(ROOT/"checkpoint3"/"models.example.json")
        self.assertEqual([s["model"] for s in specs], ["claude-haiku-5-5", "amazon/nova-2-lite-v1", "openai/gpt-oss-20b"])


    def test_dashboard_smoke_without_usage_cost(self):
        def fake(spec, messages, key, timeout):
            return attempt_record({
                "model": spec["model"], "choices": [{"finish_reason": "stop",
                    "message": {"content": "Факт [severny-profil--site#2]"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}
            }, .1, 200)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"
            argv = ["benchmark", "run", "--set", "test", "--case-id", "test-01",
                    "--model", "claude-haiku-5-5", "--config", str(ROOT/"checkpoint3"/"models.example.json"),
                    "--out", str(out), "--confirm-paid", "--dashboard-accounting", "--max-calls", "1"]
            with patch("sys.argv", argv), patch("checkpoint3.benchmark.call_model", fake), patch("checkpoint3.benchmark.key_from_env", return_value="fake"):
                benchmark_main()
            manifest = json.loads((out/"manifest.json").read_text())
            self.assertIn("finished_at", manifest)
            self.assertEqual(manifest["billing_mode"], "dashboard")
            row = json.loads((out/"runs.jsonl").read_text())
            self.assertIsNone(row["cost_usd"])
            self.assertTrue(row["solved"])

    def test_dashboard_reconciliation(self):
        groups = [{"model": "m", "calls": 1, "input_total": 10, "output_total": 2,
                   "complete": True, "solved": 1, "cost_per_solved_usd": None}]
        rows = [{"model": "m", "case_id": "test-01", "calls": 1,
                 "input_tokens": 10, "output_tokens": 2}]
        evidence = {"models": {"m": {"source": "https://disputa.ru/app/models",
            "before_evidence": "before.png", "after_evidence": "after.png",
            "exclusive_window_confirmed": True, "display_resolution_usd": .001,
            "before": {"calls": 2, "input_tokens": 20, "output_tokens": 4, "cost_usd": .004},
            "after": {"calls": 3, "input_tokens": 30, "output_tokens": 6, "cost_usd": .007},
            "displayed_calls": [{"case_id": "test-01", "displayed_cost_usd": .003, "evidence": "recent.png"}]}}}
        matched = reconcile_dashboard(groups, rows, evidence)
        self.assertAlmostEqual(groups[0]["cost_per_solved_usd"], .003)
        self.assertEqual(matched[0]["displayed_cost_usd"], .003)
        self.assertAlmostEqual(groups[0]["dashboard"]["conservative_interval_usd"][1], .005)
        evidence["models"]["m"]["after"]["calls"] = 4
        with self.assertRaises(ValueError):
            reconcile_dashboard(groups, rows, evidence)


    def test_dashboard_rounded_tokens_keep_exact_api_cost(self):
        groups = [{"model":"m", "calls":1, "input_total":1099, "output_total":201,
                   "complete":True, "solved":1, "cost_usd":.0069,
                   "cost_source":"usage.cost", "cost_per_solved_usd":.0069}]
        ev = {"models":{"m":{"source":"https://disputa.ru/app/models", "before_evidence":"a",
             "after_evidence":"b", "exclusive_window_confirmed":True, "display_resolution_usd":.001,
             "before":{"calls":0,"input_tokens":0,"output_tokens":0,"cost_usd":0},
             "after":{"calls":1,"input_tokens":1100,"output_tokens":200,"input_tokens_resolution":100,
                      "output_tokens_resolution":100,"cost_usd":.007}}}}
        reconcile_dashboard(groups, [], ev)
        self.assertEqual(groups[0]["cost_usd"], .0069)
        ev["models"]["m"]["after"]["input_tokens"] = 900
        with self.assertRaises(ValueError):
            reconcile_dashboard(groups, [], ev)

    def test_tariff_cache_not_double_counted(self):
        from .billing import calculate_charges
        rates = {"models":{"m":{"p":{"input_per_million":.17,"output_per_million":.36,
                                    "cache_read_per_million":.09,"source":"test"}}}}
        groups = [{"model":"m"}]
        rows = [{"model":"m","case_id":"test-32","solved":True,"outcome":"answer",
                 "cost_usd":.0005231,"attempts":[{"provider":"p","input_tokens":3174,
                 "output_tokens":580,"cached_tokens":2816,"reasoning_tokens":100,"cost_usd":.0005231}]}]
        out = calculate_charges(groups, rows, rates)
        self.assertEqual(groups[0]["tariff_attempts_verified"],1)
        self.assertAlmostEqual(out[0]["tariff_estimate_usd"], .0005231)


class EconomicsTests(unittest.TestCase):
    def test_monthly_and_svg(self):
        # Условные числа только для проверки алгебры; не результаты проекта.
        groups = [
            {"model": "open", "cost_per_solved_usd": .1, "solved": 10, "input_total": 1000,
             "output_total": 500, "calls": 10, "context_seconds_total": 1},
            {"model": "closed", "cost_per_solved_usd": .2},
        ]
        config = {"currency": "USD", "monthly_solved_tasks": 100,
                  "api_fixed_month_usd": 0, "api_credit_fee_fraction": 0,
                  "external_fixed_month_usd": 0, "external_per_solved_usd": 0,
                  "server": {"model": "open", "configuration": "test", "price_source": "test",
                             "throughput_source": "test", "assumptions": "test", "as_of": "test",
                             "purchase_usd": 1200, "lifetime_months": 12, "powered_hours_month": 720,
                             "usable_fraction": .5, "prefill_tokens_per_second": 100,
                             "decode_tokens_per_second": 20, "overhead_seconds_per_call": 1,
                             "idle_kw": 0, "incremental_busy_kw": 0, "electricity_usd_per_kwh": .1,
                             "hosting_month_usd": 0, "maintenance_month_usd": 0}}
        e = compare(groups, config)
        self.assertAlmostEqual(e["lines"][0]["at_expected"], 10)
        self.assertEqual(e["lines"][-1]["fixed"], 100)
        self.assertEqual(e["server_cheaper_than_all_apis"][0], 1001)
        self.assertEqual(e["lowest_at_expected"], "open")
        self.assertEqual(ElementTree.fromstring(svg_chart(e)).tag, "{http://www.w3.org/2000/svg}svg")
        config["monthly_solved_tasks"] = 100000000
        e = compare(groups, config)
        self.assertIsNone(e["lines"][-1]["at_expected"])


if __name__ == "__main__":
    unittest.main()
