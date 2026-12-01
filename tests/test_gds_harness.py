import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gds_harness
import gds_harness.tasks as benchmark_tasks


class FakeLlama:
    def __init__(self):
        self.call = None

    def create_chat_completion(self, **kwargs):
        self.call = kwargs
        return {"choices": [{"message": {"content": "local response"}}]}


class SequencedLlama:
    def __init__(self):
        self.responses = iter(
            [
                "```repl\npersistent_value = 41\n```\nFINAL(41)",
                "```repl\nprint(persistent_value + 1)\n```\nFINAL(42)",
            ]
        )

    def create_chat_completion(self, **kwargs):
        return {"choices": [{"message": {"content": next(self.responses)}}]}


class GDSHarnessTests(unittest.TestCase):
    def test_local_client_ignores_openai_timeout_and_returns_chat_text(self):
        model = FakeLlama()

        result = gds_harness.local_llm_completion(
            model,
            [{"role": "user", "content": "hello"}],
            timeout=10,
        )

        self.assertEqual(result, "local response")
        self.assertEqual(model.call["max_tokens"], 768)
        self.assertNotIn("timeout", model.call)

    def test_gpu_offload_requires_a_gpu_build_unless_cpu_is_explicit(self):
        import llama_cpp

        with patch.object(llama_cpp, "llama_supports_gpu_offload", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "GGML_VULKAN"):
                gds_harness._validate_gpu_offload(-1)
            gds_harness._validate_gpu_offload(0)

    def test_python_repl_persists_across_completions_and_resets(self):
        os.environ.setdefault("OPENAI_API_KEY", "local-only")
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            rlm = gds_harness._create_rlm(
                SequencedLlama(),
                language="python",
                output_dir=output_dir,
                max_iterations=1,
                enable_logging=False,
                vision_analyzer=None,
                vision_backend="llama-cpp",
                metalhead_model_id="Qwen/Qwen3.5-0.8B",
                julia_project=output_dir / "julia",
                julia_mcp_root=Path("/not-used-for-python"),
                metalhead_cache_dir=output_dir / "hf-cache",
            )
            try:
                self.assertEqual(rlm.completion({}, "set a persistent value"), "41")
                self.assertEqual(rlm.completion({}, "reuse the value"), "42")
                rlm.reset()
                missing = rlm.repl_env.evaluate("print(persistent_value)")
                self.assertIn("not defined", missing.stderr)
            finally:
                rlm.close()
            self.assertIsNone(rlm.repl_env)

    def test_dabstep_references_are_derived_from_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            payments_path = Path(temporary_directory) / "payments.csv"
            columns = [
                "year",
                "shopper_interaction",
                "has_fraudulent_dispute",
                "ip_address",
                "email_address",
            ]
            rows = [
                ["2023", "Ecommerce", "True", "ip-1", "email-1"],
                ["2023", "Ecommerce", "False", "ip-1", "email-2"],
                ["2023", "POS", "False", "ip-2", "email-2"],
                ["2022", "POS", "True", "ip-2", ""],
            ]
            with payments_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerows(rows)

            references = gds_harness.derive_dabstep_references(payments_path)

        self.assertEqual(
            references,
            {
                "30": "yes",
                "31": "B. email_address",
                "32": "5.000",
                "33": "2",
                "34": "2",
            },
        )

    def test_dabstep_scoring_checks_each_answer_format(self):
        references = {
            "30": "yes",
            "31": "C. both ip_address and email_address",
            "32": "1.429",
            "33": "46284",
        }

        self.assertTrue(gds_harness.score_dabstep_answer("30", "Yes.", references))
        self.assertTrue(
            gds_harness.score_dabstep_answer(
                "31", "C. both ip_address and email_address", references
            )
        )
        self.assertTrue(
            gds_harness.score_dabstep_answer("32", "1.429", references)
        )
        self.assertFalse(gds_harness.score_dabstep_answer("33", "46283", references))
        self.assertIsNone(gds_harness.score_dabstep_answer("99", "answer", references))

    def test_metalhead_prompt_escapes_image_and_output_values(self):
        image_path = Path("/tmp/plot's image.png")
        tool_output = 'stdout says "completed"\n'

        code = gds_harness._metalhead_analysis_code(image_path, tool_output)

        self.assertIn(json.dumps(str(image_path)), code)
        self.assertIn(json.dumps(tool_output), code)
        self.assertIn("gds_vlm_processor", code)
        self.assertIn("gds_vlm_model", code)

    def test_report_summarizes_derived_score(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "results.md"
            gds_harness.write_benchmark_report(
                [
                    {
                        "task_id": "30",
                        "question": "Compare rates",
                        "reference": "yes",
                        "answer": "Yes",
                        "correct": True,
                        "seconds": "1.2",
                    },
                    {
                        "task_id": "31",
                        "question": "Missing columns",
                        "reference": "C",
                        "answer": "A",
                        "correct": False,
                        "seconds": "0.8",
                    },
                ],
                report_path,
                model=Path("local-model.gguf"),
                language="python",
            )
            report = report_path.read_text(encoding="utf-8")

        self.assertIn("1/2 (50.0%)", report)
        self.assertIn("Vulkan GPU offload (`n_gpu_layers=-1`)", report)
        self.assertIn("not an official DABStep leaderboard score", report)
        self.assertIn("| 30 | Compare rates | yes | Yes | Yes | 1.2 |", report)
        self.assertIn("| 31 | Missing columns | C | A | No | 0.8 |", report)

    def test_geoanalystbench_loads_task_without_exposing_reference_code(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            tasks_path = Path(temporary_directory) / "GeoAnalystBench.csv"
            tasks_path.write_text(
                "id,Task,Instruction,Domain Knowledge,Dataset Description,"
                "Human Designed Workflow,CodeString\n"
                "9,Deforestation,Calculate the rate,Buffer definition,"
                "dataset/roads.geojson: roads,Load and buffer,secret code\n",
                encoding="utf-8",
            )
            with patch.object(benchmark_tasks, "GEOANALYST_TASKS_PATH", tasks_path):
                task = benchmark_tasks.load_benchmark_task("GeoAnalystBench", "9")

        self.assertEqual(task["question"], "Calculate the rate")
        self.assertEqual(task["data_sources"], ["dataset/roads.geojson"])
        self.assertIsNone(task["reference_answer"])
        self.assertNotIn("secret code", json.dumps(task))

    def test_benchmark_scoring_uses_only_available_reference_formats(self):
        krama_task = {
            "answer_type": "numeric_exact",
            "reference_answer": 4.796,
        }
        gab_task = {
            "answer_type": "numeric_fraction_or_percent",
            "reference_answer": "0.4793110356552816",
        }
        earth_task = {
            "answer_type": "multiple_choice",
            "choices": ["first", "second"],
            "reference_answer": "B",
        }
        unscored_task = {
            "answer_type": None,
            "reference_answer": None,
        }

        self.assertTrue(benchmark_tasks.score_benchmark_answer(krama_task, "4.796"))
        self.assertTrue(
            benchmark_tasks.score_benchmark_answer(
                krama_task, "738 violations out of 15,388 samples; 4.796%"
            )
        )
        self.assertFalse(benchmark_tasks.score_benchmark_answer(krama_task, "4.797"))
        self.assertTrue(benchmark_tasks.score_benchmark_answer(gab_task, "47.93%"))
        self.assertTrue(benchmark_tasks.score_benchmark_answer(earth_task, "Answer: B"))
        self.assertTrue(
            benchmark_tasks.score_benchmark_answer(earth_task, "FINAL_VAR(B)")
        )
        self.assertIsNone(benchmark_tasks.score_benchmark_answer(unscored_task, "any"))
        self.assertEqual(
            benchmark_tasks.normalize_benchmark_name("GeoAgentBench"), "GABench"
        )

    def test_benchmark_context_does_not_include_answer_key(self):
        task = {
            "benchmark": "Earth-Bench-V2",
            "task_id": "101",
            "question": "Choose an answer",
            "guidelines": "",
            "reference_answer": "B",
            "choices": ["first", "second"],
        }

        context = gds_harness._benchmark_task_context(
            task,
            {"sample.tif": "/data/sample.tif"},
            Path("/output"),
        )

        self.assertEqual(context["task"]["choices"], {"A": "first", "B": "second"})
        self.assertNotIn("reference_answer", context["task"])

    def test_generic_report_marks_unscored_benchmarks_as_not_available(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "geobenchx.md"
            gds_harness.write_benchmark_report(
                [
                    {
                        "task_id": "sample",
                        "question": "A control prompt",
                        "reference": "",
                        "answer": "response",
                        "correct": None,
                        "seconds": "1.0",
                    }
                ],
                report_path,
                model=Path("local-model.gguf"),
                language="python",
                benchmark="GeoBenchX",
                scoring_note="Reference trajectories are not final answers.",
            )
            report = report_path.read_text(encoding="utf-8")

        self.assertIn("# GDS Harness: GeoBenchX Subset Results", report)
        self.assertIn("Reference exact match: not available for this subset", report)
        self.assertIn("Reference trajectories are not final answers.", report)


if __name__ == "__main__":
    unittest.main()
