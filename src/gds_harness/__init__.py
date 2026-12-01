#!/usr/bin/env python3
"""Run local-model CodeAct RLMs against geospatial benchmark and custom tasks."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from llama_cpp import Llama
from .tasks import (
    DEFAULT_TASK_IDS,
    SUPPORTED_BENCHMARKS,
    DABstep,
    load_benchmark_data_files,
    load_benchmark_task,
    normalize_benchmark_name,
    score_benchmark_answer,
)
from .utils import get_base_dir

GDS_ROOT = Path(__file__).resolve().parents[2]
AGENCY_ROOT = GDS_ROOT.parent
RLM_ROOT = AGENCY_ROOT / "rlm-minimal"
JULIA_MCP_ROOT = AGENCY_ROOT / "julia-mcp"
DEFAULT_MODEL = AGENCY_ROOT / "models" / "qwen1_5-7b-chat-q4_k_m.gguf"
DEFAULT_VLM_DIR = Path(
    "/media/jphardee/82615e34-d3fd-42b4-a7a6-06a31aab319d/models"
)
DEFAULT_VLM_MODEL = DEFAULT_VLM_DIR / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
DEFAULT_VLM_MMPROJ = (
    DEFAULT_VLM_DIR / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
)
DABSTEP_CONTEXT_URL = (
    "https://huggingface.co/datasets/adyen/DABstep/resolve/main/data/context"
)
SUPPORTED_DABSTEP_TASKS = ("30", "31", "32", "33", "34")
IMAGE_SUFFIXES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

JULIA_GEOSPATIAL_SYSTEM_PROMPT = """You are a geospatial data-analysis agent using a persistent Julia REPL. The `context` variable contains the current request, `context["data_files"]` maps input names to local paths, and `context["output_dir"]` is the writable result directory.

Write Julia code in fenced blocks labeled `repl`; inspect actual inputs and print concise evidence. Sessions persist between completions. Use `llm_query(prompt)` for concise sub-RLM analysis of selected excerpts. Never pass the whole dataset to it or invent file names, columns, package APIs, CRS information, units, or results. Return a final answer with `FINAL(...)` or `FINAL_VAR(...)` only after completing the task.

Geospatial package constraint:
- Prefer Julia standard libraries, GeoIO.jl for geospatial file I/O, and GeoStats.jl for geospatial analysis.
- Do not assume either package is installed. Check the active project and installed package state first.
- Before using a GeoIO or GeoStats API, verify it against the installed package's documentation or source; do not guess at function names or signatures.
- Do not add unrelated geospatial packages. Add another dependency only if the task cannot be completed with standard libraries, GeoIO.jl, and GeoStats.jl, and only after verifying that it is registered and its documented API supports the operation.
- Do not install packages automatically. If a necessary package is missing, explain the requirement and ask for approval in the answer rather than silently changing the Julia environment.
- For explicitly requested pretrained image or vision-language inference, Metalhead.jl is an optional Julia/Flux model provider; verify its installed model and processor APIs. It does not replace GeoIO/GeoStats for geospatial I/O or analysis.
- Preserve and report coordinate reference systems, units, nodata handling, and spatial/temporal assumptions.
- Save requested files under `context["output_dir"]`; if you create a plot, save it there so the local visual-output handler can analyze it.

Inspect the available files and the active Julia project before analysis. Use only data in the provided local paths; do not fetch dataset contents from the network."""

PYTHON_DATA_RULES = """For data analysis, read the supplied local files and inspect their actual schemas before choosing a calculation. Follow the task's requested answer format exactly. Do not copy a reference answer from context; answer only from the provided data. Save requested outputs under `output_dir`. If you create a plot, save it under that directory so the configured local VLM can review it."""


def local_llm_completion(
    llm: Any,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    **kwargs: Any,
) -> str:
    """Adapt llama-cpp-python's chat response to the RLM completion interface."""
    kwargs.pop("timeout", None)
    kwargs.pop("max_completion_tokens", None)
    kwargs.pop("model", None)
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens or 768,
        temperature=0.1,
        **kwargs,
    )
    content = response["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("The local language model returned an empty response")
    return content


def _local_client_class(llm: Any) -> type:
    class LocalLlamaClient:
        def __init__(self, api_key: str | None = None, model: str = "gds-local"):
            self.model = model

        def completion(
            self,
            messages: list[dict[str, str]],
            max_tokens: int | None = None,
            **kwargs: Any,
        ) -> str:
            return local_llm_completion(llm, messages, max_tokens, **kwargs)

    return LocalLlamaClient


def _install_local_client(llm: Any):
    if str(RLM_ROOT) not in sys.path:
        sys.path.insert(0, str(RLM_ROOT))
    from rlm import rlm_repl as rlm_repl_module
    from rlm.utils import llm as llm_module

    original_llm_client = llm_module.OpenAIClient
    original_repl_client = rlm_repl_module.OpenAIClient
    original_api_key = os.environ.get("OPENAI_API_KEY")
    client_class = _local_client_class(llm)
    llm_module.OpenAIClient = client_class
    rlm_repl_module.OpenAIClient = client_class
    if original_api_key is None:
        os.environ["OPENAI_API_KEY"] = "local-only"

    def restore() -> None:
        llm_module.OpenAIClient = original_llm_client
        rlm_repl_module.OpenAIClient = original_repl_client
        if original_api_key is None:
            os.environ.pop("OPENAI_API_KEY", None)

    return restore


def _validate_gpu_offload(n_gpu_layers: int) -> None:
    if n_gpu_layers == 0:
        return
    from llama_cpp import llama_supports_gpu_offload

    if not llama_supports_gpu_offload():
        raise RuntimeError(
            "GPU offload was requested, but llama-cpp-python has no GPU backend. "
            "Build it with Vulkan using "
            "`CMAKE_ARGS='-DGGML_VULKAN=ON' uv sync "
            "--no-binary-package llama-cpp-python "
            "--reinstall-package llama-cpp-python`, or explicitly select CPU "
            "execution with `--n-gpu-layers 0`."
        )


class LlamaVisionAnalyzer:
    """Local Qwen2.5-VL adapter for plot descriptions and improvement suggestions."""

    def __init__(
        self,
        model_path: Path,
        mmproj_path: Path,
        *,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
    ):
        if not model_path.is_file():
            raise FileNotFoundError(f"VLM model not found: {model_path}")
        if not mmproj_path.is_file():
            raise FileNotFoundError(f"VLM mmproj not found: {mmproj_path}")
        from llama_cpp.llama_chat_format import Qwen25VLChatHandler

        self._llm = Llama(
            model_path=str(model_path),
            chat_handler=Qwen25VLChatHandler(
                clip_model_path=str(mmproj_path),
                verbose=False,
            ),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def analyze(self, image: Any, tool_output: str) -> str:
        image_data = base64.b64encode(image.data).decode("ascii")
        response = self._llm.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Describe this plot with concise alt text, including "
                                "chart type, axes, legend, and visible trends. Then "
                                "suggest concrete improvements to readability, "
                                "aesthetics, and information richness. Do not infer "
                                "values that are not legible. Related tool output:\n"
                                f"{tool_output[:4000]}"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": (
                                    f"data:{image.media_type};base64,{image_data}"
                                )
                            },
                        },
                    ],
                }
            ],
            max_tokens=512,
            temperature=0.1,
        )
        content = response["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("The local vision model returned an empty analysis")
        return content

    def close(self) -> None:
        self._llm.close()


def _create_julia_session(
    output_dir: Path,
    julia_project: Path,
    julia_mcp_root: Path,
    env: dict[str, str] | None = None,
):
    if not julia_mcp_root.is_dir():
        raise FileNotFoundError(f"julia-mcp checkout not found: {julia_mcp_root}")
    julia_project.mkdir(parents=True, exist_ok=True)
    if str(RLM_ROOT) not in sys.path:
        sys.path.insert(0, str(RLM_ROOT))
    from rlm.julia_mcp import JuliaMCPSession
    from rlm.repl import REPLResult
    from rlm.tool_output import PlotArtifact

    class JuliaPlotCaptureSession(JuliaMCPSession):
        def __init__(self):
            self._output_dir = output_dir
            self._image_hashes: dict[Path, str] = {}
            for path in self._output_dir.iterdir():
                if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
                    self._image_hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            super().__init__(
                command=shutil.which("uv") or "uv",
                args=("run", "--directory", str(julia_mcp_root), "python", "server.py"),
                cwd=str(julia_mcp_root),
                env=env,
                env_path=str(julia_project),
                timeout=120,
            )

        def evaluate(self, code: str) -> REPLResult:
            result = super().evaluate(code)
            images = []
            for path in sorted(self._output_dir.iterdir()):
                media_type = IMAGE_SUFFIXES.get(path.suffix.lower())
                if media_type is None or path.is_symlink() or not path.is_file():
                    continue
                if path.stat().st_size > 10 * 1024 * 1024:
                    continue
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if self._image_hashes.get(path) == digest:
                    continue
                self._image_hashes[path] = digest
                images.append(
                    PlotArtifact(name=path.name, data=data, media_type=media_type)
                )
            return REPLResult(
                result.stdout,
                result.stderr,
                result.locals,
                result.execution_time,
                tuple(images),
            )

    return JuliaPlotCaptureSession()


def _metalhead_analysis_code(
    image_path: Path,
    tool_output: str,
) -> str:
    image_literal = json.dumps(str(image_path))
    output_literal = json.dumps(tool_output[:4000])
    return f'''
img = FileIO.load({image_literal})
question = "Describe this plot with concise alt text, then suggest concrete improvements to readability, aesthetics, and information richness. Do not infer values that are not legible. Related tool output: " * {output_literal}
chat = "<|im_start|>user\\n<|vision_start|><|image_pad|><|vision_end|>" * question * "<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"
inputs = gds_vlm_processor(; images = img, text = chat)
(; input_ids, pixel_values, image_grid_thw) = inputs
im_end = only(gds_vlm_processor(; text = "<|im_end|>").input_ids)
n = length(input_ids)
for _ in 1:128
    next = argmax(gds_vlm_model(input_ids; pixel_values, image_grid_thw)[:, end])
    next == im_end && break
    push!(input_ids, next)
end
println(decode(gds_vlm_processor, input_ids[(n + 1):end]))
'''


class MetalheadJuliaVisionAnalyzer:
    """Run Metalhead's Qwen3.5 vision-language model in the Julia REPL session."""

    REQUIRED_PACKAGES = (
        "Metalhead",
        "FileIO",
        "ImageIO",
        "ImageCore",
        "HuggingFaceTokenizers",
    )

    def __init__(self, session: Any, output_dir: Path, model_id: str):
        self._session = session
        self._output_dir = output_dir
        package_check = session.evaluate(
            "for name in "
            + json.dumps(list(self.REQUIRED_PACKAGES))
            + '; println(name, ":", Base.find_package(name) === nothing ? '
            '"missing" : "available"); end'
        ).stdout
        missing = [
            package
            for package in self.REQUIRED_PACKAGES
            if f"{package}:missing" in package_check
        ]
        if missing:
            packages = ", ".join(missing)
            raise RuntimeError(
                "The Metalhead Julia VLM needs these packages in the configured "
                f"Julia project: {packages}. Install them explicitly before enabling "
                "the Metalhead VLM backend."
            )
        model_literal = json.dumps(model_id)
        session.evaluate(
            "using Metalhead, FileIO, ImageIO, ImageCore, HuggingFaceTokenizers\n"
            "if !isdefined(Main, :gds_vlm_model)\n"
            f"    global gds_vlm_model = create_model({model_literal})\n"
            f"    global gds_vlm_processor = create_processor({model_literal})\n"
            "end"
        )

    def analyze(self, image: Any, tool_output: str) -> str:
        suffix = Path(image.name).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image type for Metalhead: {suffix}")
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self._output_dir,
                prefix=".gds-vlm-",
                suffix=suffix,
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                output.write(image.data)
            result = self._session.evaluate(
                _metalhead_analysis_code(temporary_path, tool_output)
            )
            analysis = result.stdout.strip()
            if not analysis:
                raise RuntimeError("The Metalhead Julia VLM returned an empty analysis")
            return analysis
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def _create_rlm(
    llm: Any,
    *,
    language: str,
    output_dir: Path,
    max_iterations: int,
    enable_logging: bool,
    vision_analyzer: LlamaVisionAnalyzer | None,
    vision_backend: str,
    metalhead_model_id: str,
    julia_project: Path,
    julia_mcp_root: Path,
    metalhead_cache_dir: Path,
):
    restore_local_client = _install_local_client(llm)
    try:
        if str(RLM_ROOT) not in sys.path:
            sys.path.insert(0, str(RLM_ROOT))
        from rlm.repl import PythonSession
        from rlm.rlm_repl import RLM_REPL
        from rlm.tool_output import ToolOutputHandler

        if language == "python":
            session = PythonSession(
                recursive_model="gds-local",
                dataset_path=str(output_dir),
            )
        elif language == "julia":
            julia_env = None
            if vision_backend == "metalhead":
                metalhead_cache_dir.mkdir(parents=True, exist_ok=True)
                julia_env = os.environ.copy()
                julia_env["HF_HUB_CACHE"] = str(metalhead_cache_dir)
            session = _create_julia_session(
                output_dir,
                julia_project,
                julia_mcp_root,
                env=julia_env,
            )
        else:
            raise ValueError(f"Unsupported RLM language: {language}")

        try:
            active_vision_analyzer = vision_analyzer
            if language == "julia" and vision_backend == "metalhead":
                active_vision_analyzer = MetalheadJuliaVisionAnalyzer(
                    session,
                    output_dir,
                    metalhead_model_id,
                )

            class GDSRLM(RLM_REPL):
                def setup_context(self, context, query=None):
                    messages = super().setup_context(context, query)
                    if language == "julia":
                        messages[0]["content"] = JULIA_GEOSPATIAL_SYSTEM_PROMPT
                    else:
                        messages[0]["content"] += "\n\n" + PYTHON_DATA_RULES
                    return messages

            return GDSRLM(
                model="gds-local",
                recursive_model="gds-local",
                max_iterations=max_iterations,
                enable_logging=enable_logging,
                repl_session=session,
                tool_output_handler=ToolOutputHandler(
                    vision_analyzer=active_vision_analyzer
                ),
            )
        except Exception:
            session.close()
            raise
    finally:
        restore_local_client()


def _cache_download(filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / filename
    if destination.is_file():
        return destination

    request = urllib.request.Request(
        f"{DABSTEP_CONTEXT_URL}/{filename}",
        headers={"User-Agent": "gds-harness-rlm"},
    )
    temporary_path: Path | None = None
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            with tempfile.NamedTemporaryFile(
                dir=cache_dir,
                prefix=f".{filename}.",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        temporary_path.replace(destination)
        return destination
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _load_dabstep_tasks(task_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    requested = set(task_ids)
    dataset = DABstep(split="tasks")
    tasks: dict[str, dict[str, Any]] = {}
    for index in range(len(dataset)):
        row = dataset[index]
        task_id = str(row.get("task_id"))
        if task_id in requested:
            tasks[task_id] = row
    missing = requested - tasks.keys()
    if missing:
        raise ValueError(f"DABStep task IDs not found: {', '.join(sorted(missing))}")
    return tasks


def _is_missing(value: str | None) -> bool:
    return value is None or not value.strip()


def derive_dabstep_references(payments_path: Path) -> dict[str, str]:
    """Compute auditable reference answers for the public DABStep payment questions."""
    with payments_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        if not columns:
            raise ValueError(f"Payments file has no header: {payments_path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Payments file contains no data rows: {payments_path}")

    missing_columns = {
        column
        for column in columns
        if any(_is_missing(row.get(column)) for row in rows)
    }
    missing_cells = sum(
        _is_missing(row.get(column))
        for row in rows
        for column in columns
    )
    missing_percentage = 100 * missing_cells / (len(rows) * len(columns))

    fraud_rates: dict[str, tuple[int, int]] = {}
    for row in rows:
        if row.get("year", "").strip() != "2023":
            continue
        interaction = row.get("shopper_interaction", "").strip()
        if interaction not in {"Ecommerce", "POS"}:
            continue
        fraud_value = row.get("has_fraudulent_dispute", "").strip().lower()
        if fraud_value not in {"true", "false", "1", "0"}:
            raise ValueError(f"Unexpected fraud indicator: {fraud_value!r}")
        fraud_count, transaction_count = fraud_rates.get(interaction, (0, 0))
        fraud_rates[interaction] = (
            fraud_count + (fraud_value in {"true", "1"}),
            transaction_count + 1,
        )
    if not all(name in fraud_rates for name in ("Ecommerce", "POS")):
        raise ValueError("The payments file lacks 2023 Ecommerce or POS transactions")
    ecommerce_rate = fraud_rates["Ecommerce"][0] / fraud_rates["Ecommerce"][1]
    pos_rate = fraud_rates["POS"][0] / fraud_rates["POS"][1]

    if {"ip_address", "email_address"} <= missing_columns:
        missing_columns_answer = "C. both ip_address and email_address"
    elif "ip_address" in missing_columns:
        missing_columns_answer = "A. ip_address"
    elif "email_address" in missing_columns:
        missing_columns_answer = "B. email_address"
    else:
        missing_columns_answer = "D. neither"

    def distinct_count(column: str) -> int:
        if column not in columns:
            raise ValueError(f"Payments file is missing required column {column!r}")
        return len(
            {
                row[column].strip()
                for row in rows
                if not _is_missing(row.get(column))
            }
        )

    return {
        "30": "yes" if ecommerce_rate > pos_rate else "no",
        "31": missing_columns_answer,
        "32": f"{missing_percentage:.3f}",
        "33": str(distinct_count("email_address")),
        "34": str(distinct_count("ip_address")),
    }


def score_dabstep_answer(
    task_id: str,
    answer: str,
    references: dict[str, str],
) -> bool | None:
    expected = references.get(task_id)
    if expected is None:
        return None

    if task_id == "30":
        match = re.match(r"\s*(yes|no)\b", answer, re.IGNORECASE)
        return match is not None and match.group(1).lower() == expected
    if task_id == "31":
        match = re.search(r"\b([A-D])(?:[.)]|\s|$)", answer, re.IGNORECASE)
        return match is not None and match.group(1).upper() == expected[0]

    match = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", answer)
    if match is None:
        return False
    try:
        predicted = float(match.group(0).replace(",", ""))
        expected_number = float(expected)
    except ValueError:
        return False
    if task_id == "32":
        return abs(predicted - expected_number) <= 0.0005
    return predicted == expected_number


def _format_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def write_benchmark_report(
    records: list[dict[str, Any]],
    report_path: Path,
    *,
    model: Path,
    language: str,
    gpu_layers: int = -1,
    benchmark: str = "DABStep",
    scoring_note: str | None = None,
) -> None:
    scored = [record for record in records if record["correct"] is not None]
    correct_count = sum(record["correct"] is True for record in scored)
    accuracy = correct_count / len(scored) if scored else 0.0
    inference_backend = (
        "CPU-only (`--n-gpu-layers 0`)"
        if gpu_layers == 0
        else f"Vulkan GPU offload (`n_gpu_layers={gpu_layers}`)"
    )
    if benchmark == "DABStep":
        score_summary = (
            f"- Derived-reference exact match: {correct_count}/{len(scored)} "
            f"({accuracy:.1%})"
            if scored
            else "- Derived-reference exact match: not available"
        )
        default_scoring_note = (
            "The public DABStep `tasks` rows used here have blank answer fields, and "
            "the public `task_scores` split is unavailable from the dataset endpoint. "
            "References for tasks 30-34 were therefore computed independently from the "
            "public `payments.csv` file: fraud-rate comparison, missing-column labels, "
            "missing cells divided by all cells (percentage rounded to three decimals), "
            "and distinct non-empty email/IP counts. This is a transparent, derived "
            "subset score, not an official DABStep leaderboard score.\n\n"
            "Numeric tasks 33-34 use exact integer matching. Task 32 allows at most "
            "0.0005 percentage points for the requested three-decimal rounding."
        )
        reference_heading = "Derived reference"
    else:
        score_summary = (
            f"- Reference exact match: {correct_count}/{len(scored)} ({accuracy:.1%})"
            if scored
            else "- Reference exact match: not available for this subset"
        )
        default_scoring_note = (
            "Scores are reported only where the source provides a directly comparable "
            "reference annotation. N/A means no reliable answer key was available."
        )
        reference_heading = "Reference"
    lines = [
        f"# GDS Harness: {benchmark} Subset Results",
        "",
        f"- Run time (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Local model: `{model}`",
        f"- REPL language: `{language}`",
        f"- Inference backend: {inference_backend}",
        f"- Tasks completed: {len(records)}",
        f"- Scored tasks: {len(scored)}",
        score_summary,
        "",
        "## Scoring notes",
        "",
        scoring_note or default_scoring_note,
        "",
        "## Per-task results",
        "",
        f"| Task | Question | {reference_heading} | RLM answer | Exact match | Seconds |",
        "|---:|---|---|---|:---:|---:|",
    ]
    for record in records:
        correct = record.get("correct")
        correct_label = "Yes" if correct is True else "No" if correct is False else "N/A"
        lines.append(
            "| "
            + " | ".join(
                (
                    _format_cell(record.get("task_id", "")),
                    _format_cell(record.get("question", "")),
                    _format_cell(record.get("reference", "")),
                    _format_cell(record.get("answer", "")),
                    correct_label,
                    _format_cell(record.get("seconds", "")),
                )
            )
            + " |"
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _task_context(
    task: dict[str, Any],
    payments_path: Path,
    data_dictionary_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "benchmark": "DABStep",
        "task": {
            "task_id": str(task["task_id"]),
            "question": task["question"],
            "guidelines": task["guidelines"],
        },
        "data_files": {"payments_csv": str(payments_path)},
        "file_path": str(payments_path),
        "payments_data_dictionary": data_dictionary_path.read_text(encoding="utf-8"),
        "output_dir": str(output_dir),
    }


def _benchmark_task_context(
    task: dict[str, Any],
    data_files: dict[str, str],
    output_dir: Path,
) -> dict[str, Any]:
    task_context = {
        "task_id": task["task_id"],
        "question": task["question"],
        "guidelines": task["guidelines"],
    }
    if task.get("metadata"):
        task_context["metadata"] = task["metadata"]
    if task.get("choices"):
        task_context["choices"] = {
            chr(ord("A") + index): choice
            for index, choice in enumerate(task["choices"])
        }
    return {
        "benchmark": task["benchmark"],
        "task": task_context,
        "data_files": data_files,
        "output_dir": str(output_dir),
    }


def _build_query(task_id: str, question: str, guidelines: str) -> str:
    return (
        f"Answer DABStep task {task_id}: {question}\n\n"
        f"Output requirements: {guidelines}\n\n"
        "Use the Python or Julia REPL to inspect the supplied local data file and "
        "calculate the answer. Do not guess or fabricate values. Return only the "
        "requested answer and follow the output requirements exactly."
    )


def _build_benchmark_query(task: dict[str, Any]) -> str:
    benchmark = task["benchmark"]
    choices = task.get("choices", [])
    formatted_choices = ""
    if choices:
        formatted_choices = "\n\nChoices:\n" + "\n".join(
            f"{chr(ord('A') + index)}. {choice}"
            for index, choice in enumerate(choices)
        )
    return (
        f"Answer {benchmark} task {task['task_id']}: {task['question']}"
        f"{formatted_choices}\n\n"
        f"Task guidance:\n{task.get('guidelines', '')}\n\n"
        "Use the supplied local data files when provided. Inspect their schemas, "
        "coordinate systems, units, and nodata conventions before analysis. "
        "Do not guess or fabricate results, and do not search for or use benchmark "
        "reference annotations. Save requested outputs under `output_dir`. "
        "Return only the requested answer and follow the task's output format."
    )


def _custom_context(
    question: str,
    data_paths: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    files = [path.expanduser().resolve(strict=True) for path in data_paths]
    if any(not path.is_file() for path in files):
        raise ValueError("Each --data-path must point to a file")
    return {
        "benchmark": "custom",
        "task": {"question": question, "guidelines": ""},
        "data_files": {path.name: str(path) for path in files},
        "output_dir": str(output_dir),
    }


def _reserve_output_dir(requested: Path | None) -> Path:
    if requested is not None:
        requested.mkdir(parents=True, exist_ok=True)
        return requested.resolve()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    destination = Path.home() / ".cache" / "gds-harness" / "runs" / run_id
    destination.mkdir(parents=True, exist_ok=False)
    return destination.resolve()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--n-ctx", type=int, default=8192)
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=-1,
        help="Vulkan layers to offload (-1 for all; 0 explicitly selects CPU)",
    )
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--agent", choices=("rlm", "single-turn"), default="rlm")
    parser.add_argument("--language", choices=("python", "julia"), default="python")
    parser.add_argument(
        "--benchmark",
        choices=(*SUPPORTED_BENCHMARKS, "GeoAgentBench"),
        default="DABStep",
        help="Benchmark to evaluate; defaults to DABStep",
    )
    parser.add_argument(
        "--task-ids",
        nargs="+",
        help="One or more task IDs; defaults to a small sample for the selected benchmark",
    )
    parser.add_argument(
        "--max-data-mb",
        type=int,
        default=512,
        help="Maximum total bytes to download for each task (default: 512 MiB)",
    )
    parser.add_argument("--question", help="Run a custom instruction instead of a benchmark")
    parser.add_argument(
        "--data-path",
        action="append",
        type=Path,
        default=[],
        help="Local input file for a custom question; repeat for multiple files",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--enable-vlm", action="store_true")
    parser.add_argument(
        "--vlm-backend",
        choices=("llama-cpp", "metalhead"),
        default="llama-cpp",
    )
    parser.add_argument("--vlm-model", type=Path, default=DEFAULT_VLM_MODEL)
    parser.add_argument("--vlm-mmproj", type=Path, default=DEFAULT_VLM_MMPROJ)
    parser.add_argument(
        "--metalhead-model-id",
        default="Qwen/Qwen3.5-0.8B",
        help="Metalhead Hugging Face model ID for the optional Julia VLM",
    )
    parser.add_argument("--julia-project", type=Path)
    parser.add_argument("--julia-mcp-root", type=Path, default=JULIA_MCP_ROOT)
    parser.add_argument("--reset-between-tasks", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(f"Local GGUF model not found: {args.model}")
    if args.question and args.task_ids:
        parser.error("--question and --task-ids cannot be combined")
    if args.max_data_mb <= 0:
        parser.error("--max-data-mb must be a positive integer")
    if args.language == "julia" and args.agent != "rlm":
        parser.error("Julia REPL execution requires --agent rlm")
    if args.enable_vlm and args.agent != "rlm":
        parser.error("--enable-vlm requires --agent rlm")
    if args.enable_vlm and args.vlm_backend == "metalhead" and args.language != "julia":
        parser.error("The Metalhead VLM backend requires --language julia")
    if args.report and args.question is not None:
        parser.error("--report is only supported for benchmark tasks")
    _validate_gpu_offload(args.n_gpu_layers)
    report_path = args.report
    benchmark = normalize_benchmark_name(args.benchmark)

    output_dir = _reserve_output_dir(args.output_dir)
    cache_dir = Path(get_base_dir()) / "dabstep-context"
    julia_project = (
        args.julia_project
        or Path.home() / ".cache" / "gds-harness" / "julia-project"
    ).expanduser().resolve()

    task_rows: dict[str, dict[str, Any]] = {}
    payments_path: Path | None = None
    data_dictionary_path: Path | None = None
    run_items: list[tuple[dict[str, Any] | None, dict[str, Any], str]] = []
    scoring_note: str | None = None
    if args.question is None:
        default_ids = (
            ("30",) if benchmark == "DABStep" else DEFAULT_TASK_IDS[benchmark]
        )
        task_ids = tuple(args.task_ids or default_ids)
        if benchmark == "DABStep":
            task_rows = _load_dabstep_tasks(task_ids)
            payments_path = _cache_download("payments.csv", cache_dir)
            data_dictionary_path = _cache_download("payments-readme.md", cache_dir)
            references = derive_dabstep_references(payments_path)
            scoring_note = None
        else:
            references = {}
            for task_id in task_ids:
                task = load_benchmark_task(benchmark, task_id)
                data_files = load_benchmark_data_files(
                    task,
                    max_data_bytes=args.max_data_mb * 1024 * 1024,
                )
                context = _benchmark_task_context(task, data_files, output_dir)
                run_items.append((task, context, _build_benchmark_query(task)))
            scoring_note = {
                "GeoAnalystBench": (
                    "The available GeoAnalystBench task rows describe tasks and "
                    "workflows but do not provide comparable answer annotations."
                ),
                "GeoBenchX": (
                    "GeoBenchX reference steps are tool trajectories rather than "
                    "direct final-answer keys, so this subset is not scored."
                ),
                "KramaBench": (
                    "Numeric-exact KramaBench annotations are compared numerically; "
                    "other answer types remain unscored."
                ),
                "GABench": (
                    "Task 9 is compared with the published "
                    "`dataset/result/deforestation_rate.csv` output. Values are "
                    "normalized between fraction and percentage forms and allow "
                    "0.5 percentage-point rounding tolerance."
                ),
                "Earth-Bench-V2": (
                    "Multiple-choice responses are scored against the pinned "
                    "Earth-Bench-V2 task annotation."
                ),
            }[benchmark]
    else:
        task_ids = ()
        references = {}

    vision_analyzer = None
    llm = Llama(
        model_path=str(args.model),
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )
    rlm = None
    records: list[dict[str, Any]] = []
    try:
        if args.enable_vlm and args.vlm_backend == "llama-cpp":
            vision_analyzer = LlamaVisionAnalyzer(
                args.vlm_model,
                args.vlm_mmproj,
                n_ctx=args.n_ctx,
                n_gpu_layers=args.n_gpu_layers,
            )
        if args.agent == "rlm":
            rlm = _create_rlm(
                llm,
                language=args.language,
                output_dir=output_dir,
                max_iterations=args.max_iterations,
                enable_logging=args.verbose,
                vision_analyzer=vision_analyzer,
                vision_backend=args.vlm_backend,
                metalhead_model_id=args.metalhead_model_id,
                julia_project=julia_project,
                julia_mcp_root=args.julia_mcp_root.resolve(),
                metalhead_cache_dir=DEFAULT_VLM_DIR / "metalhead-hf-cache",
            )

        if args.question is not None:
            context = _custom_context(args.question, args.data_path, output_dir)
            query = args.question
            run_items = [(None, context, query)]
        elif benchmark == "DABStep":
            assert payments_path is not None and data_dictionary_path is not None
            for task_id in task_ids:
                task = task_rows[task_id]
                context = _task_context(
                    task,
                    payments_path,
                    data_dictionary_path,
                    output_dir,
                )
                query = _build_query(
                    task_id,
                    str(task["question"]),
                    str(task["guidelines"]),
                )
                run_items.append((task, context, query))

        for index, (task, context, query) in enumerate(run_items):
            started = time.monotonic()
            if rlm is not None:
                answer = rlm.completion(context=context, query=query)
            else:
                response = llm.create_chat_completion(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Answer the user from the supplied local data. "
                                "Inspect the real files and do not invent results."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Context:\n{json.dumps(context, ensure_ascii=False)}"
                                f"\n\nQuestion:\n{query}"
                            ),
                        },
                    ],
                    max_tokens=args.max_tokens,
                    temperature=0.1,
                )
                answer = response["choices"][0]["message"]["content"] or ""
            elapsed = time.monotonic() - started
            task_id = str(task["task_id"]) if task is not None else "custom"
            reference = (
                references.get(task_id, "")
                if benchmark == "DABStep"
                else task.get("reference_answer")
                if task is not None
                else ""
            )
            if task is None:
                correct = None
            elif benchmark == "DABStep":
                correct = score_dabstep_answer(task_id, answer, references)
            else:
                correct = score_benchmark_answer(task, answer)
            record = {
                "task_id": task_id,
                "question": task["question"] if task is not None else query,
                "reference": "" if reference is None else str(reference),
                "answer": answer,
                "correct": correct,
                "seconds": f"{elapsed:.1f}",
            }
            records.append(record)
            print(f"\nTask {task_id}: {record['question']}")
            print(f"Answer: {answer}")
            if reference:
                print(f"Reference: {reference}")
                print(
                    "Exact match: "
                    + ("yes" if correct is True else "no" if correct is False else "n/a")
                )
            print(f"Elapsed: {elapsed:.1f}s")
            if (
                args.reset_between_tasks
                and rlm is not None
                and index < len(run_items) - 1
            ):
                rlm.reset()

        if report_path is not None:
            write_benchmark_report(
                records,
                report_path,
                model=args.model,
                language=args.language,
                gpu_layers=args.n_gpu_layers,
                benchmark=benchmark,
                scoring_note=scoring_note,
            )
            print(f"\nWrote benchmark report: {report_path}")
    finally:
        try:
            if rlm is not None:
                rlm.close()
        finally:
            try:
                if vision_analyzer is not None:
                    vision_analyzer.close()
            finally:
                llm.close()


if __name__ == "__main__":
    main()
