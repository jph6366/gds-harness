import csv
import hashlib
import json
import os
import re
import tempfile
import urllib.parse
import urllib.request
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from .utils import get_base_dir

AGENCY_ROOT = Path(__file__).resolve().parents[3]
GEOANALYST_TASKS_PATH = (
    AGENCY_ROOT / "GeoAnalystBench" / "dataset" / "GeoAnalystBench.csv"
)
GEOBENCHX_TASKS_PATH = (
    AGENCY_ROOT
    / "GeoBenchX"
    / "benchmark_set"
    / "tasks_and_reference_solutions.json"
)
GABENCH_TASKS_PATH = AGENCY_ROOT / "GABench" / "benchmark" / "benchmark.csv"

GABENCH_REPOSITORY = "zhangdw/GABench"
GABENCH_REVISION = "23c057c30e6474ea1eea2e021b8f24094d7adb36"
KRAMABENCH_REPOSITORY = "eugenie-y/KramaBench"
KRAMABENCH_REVISION = "b4a3f0223164ea37b7e710c03c7b16abfcd9a16b"
EARTH_BENCH_REPOSITORY = "LvZTTTT/Earth-Bench-V2"
EARTH_BENCH_REVISION = "5115836f47f19c15c79c8ee3ca6f10869bd6eaf2"

SUPPORTED_BENCHMARKS = (
    "DABStep",
    "GeoAnalystBench",
    "GeoBenchX",
    "KramaBench",
    "GABench",
    "Earth-Bench-V2",
)
DEFAULT_TASK_IDS = {
    "GeoAnalystBench": ("9",),
    "GeoBenchX": ("TASK_250309_135125_483163",),
    "KramaBench": ("environment-easy-1",),
    "GABench": ("9",),
    "Earth-Bench-V2": ("101",),
}

_MAX_METADATA_BYTES = 16 * 1024 * 1024
_DEFAULT_MAX_DATA_BYTES = 512 * 1024 * 1024
_USER_AGENT = "gds-harness-benchmark-loader/1.0"


class HubDataset:
    """Small pyarrow-backed dataset wrapper with seeded row shuffling."""

    def __init__(self, table, permutation=None):
        self.table = table
        self.permutation = permutation

    def __len__(self):
        return self.table.num_rows

    def shuffle(self, seed):
        permutation = np.random.default_rng(seed).permutation(len(self))
        return HubDataset(self.table, permutation)

    def __getitem__(self, index):
        physical_index = (
            index if self.permutation is None else int(self.permutation[index])
        )
        return {
            column: self.table[column][physical_index].as_py()
            for column in self.table.column_names
        }


def load_hub_dataset(repo_id, subset="default", split="train"):
    """Download and load parquet shards using the project's configured cache."""
    base_dir = get_base_dir()
    slug = repo_id.replace("/", "--")
    shards_dir = os.path.join(base_dir, "task_data", slug, subset, split)
    manifest_path = os.path.join(shards_dir, "manifest.json")

    if not os.path.exists(manifest_path):
        os.makedirs(shards_dir, exist_ok=True)
        with FileLock(manifest_path + ".lock"):
            if not os.path.exists(manifest_path):
                listing_url = (
                    f"https://huggingface.co/api/datasets/{repo_id}/parquet/"
                    f"{subset}/{split}"
                )
                with urllib.request.urlopen(listing_url) as response:
                    shard_urls = json.loads(response.read())
                filenames = []
                for shard_index, shard_url in enumerate(shard_urls):
                    filename = f"{shard_index:05d}.parquet"
                    with urllib.request.urlopen(shard_url) as response:
                        content = response.read()
                    with open(os.path.join(shards_dir, filename), "wb") as output:
                        output.write(content)
                    filenames.append(filename)
                with open(manifest_path, "w", encoding="utf-8") as output:
                    json.dump(filenames, output)

    with open(manifest_path, encoding="utf-8") as manifest:
        filenames = json.load(manifest)
    shard_paths = [os.path.join(shards_dir, filename) for filename in filenames]
    tables = [pq.read_table(path) for path in shard_paths]
    return HubDataset(pa.concat_tables(tables))


class DABstep:
    """DABStep benchmark wrapper for its tasks, submissions, and task_scores splits."""

    def __init__(self, split="tasks"):
        if split not in {"tasks", "submissions", "task_scores"}:
            raise ValueError("DABStep split must be tasks | submissions | task_scores")
        self.ds = load_hub_dataset(
            "adyen/DABstep",
            subset=split,
            split="default",
        ).shuffle(seed=42)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        return self.ds[index]


def normalize_benchmark_name(benchmark: str) -> str:
    aliases = {
        "GeoAgentBench": "GABench",
        "EarthBenchV2": "Earth-Bench-V2",
    }
    normalized = aliases.get(benchmark, benchmark)
    if normalized not in SUPPORTED_BENCHMARKS:
        raise ValueError(
            f"Unsupported benchmark {benchmark!r}. Choose from: "
            + ", ".join(SUPPORTED_BENCHMARKS)
        )
    return normalized


def _safe_relative_path(path: str) -> PurePosixPath:
    relative = PurePosixPath(path)
    if (
        not path
        or relative.is_absolute()
        or "\\" in path
        or ".." in relative.parts
        or "." in relative.parts
    ):
        raise ValueError(f"Invalid benchmark asset path: {path!r}")
    return relative


def _read_url(url: str, max_bytes: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response:
        content = response.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError(f"Download exceeded the {max_bytes}-byte limit: {url}")
    return content


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(
    url: str,
    destination: Path,
    *,
    max_bytes: int,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> Path:
    if expected_size is not None and expected_size > max_bytes:
        raise ValueError(
            f"Benchmark asset requires {expected_size} bytes, exceeding the "
            f"configured limit of {max_bytes} bytes: {url}"
        )
    if expected_sha256 is not None and not re.fullmatch(
        r"[0-9a-f]{64}", expected_sha256
    ):
        raise ValueError(f"Invalid SHA-256 metadata for benchmark asset: {url}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock"):
        if destination.is_file():
            size_matches = (
                expected_size is None or destination.stat().st_size == expected_size
            )
            hash_matches = (
                expected_sha256 is None
                or _sha256_file(destination) == expected_sha256
            )
            if size_matches and hash_matches:
                return destination
            destination.unlink()

        temporary_path: Path | None = None
        digest = hashlib.sha256()
        size = 0
        try:
            request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                with tempfile.NamedTemporaryFile(
                    dir=destination.parent,
                    prefix=f".{destination.name}.",
                    delete=False,
                ) as output:
                    temporary_path = Path(output.name)
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > max_bytes:
                            raise ValueError(
                                f"Download exceeded the {max_bytes}-byte limit: {url}"
                            )
                        if expected_size is not None and size > expected_size:
                            raise ValueError(
                                f"Downloaded asset exceeded its reported size: {url}"
                            )
                        digest.update(chunk)
                        output.write(chunk)

            if expected_size is not None and size != expected_size:
                raise ValueError(
                    f"Downloaded asset size did not match repository metadata: {url}"
                )
            if (
                expected_sha256 is not None
                and digest.hexdigest() != expected_sha256
            ):
                raise ValueError(f"Downloaded asset failed its SHA-256 check: {url}")
            temporary_path.replace(destination)
            return destination
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def _huggingface_file_info(
    repository: str,
    revision: str,
    repository_path: str,
) -> dict[str, Any]:
    relative = _safe_relative_path(repository_path)
    parent = relative.parent
    tree_url = (
        f"https://huggingface.co/api/datasets/{repository}/tree/{revision}"
    )
    if str(parent) != ".":
        tree_url += "/" + urllib.parse.quote(parent.as_posix(), safe="/")
    tree_url += "?recursive=false&limit=1000"
    listing = json.loads(_read_url(tree_url, _MAX_METADATA_BYTES))
    if not isinstance(listing, list):
        raise ValueError(f"Unexpected Hugging Face file listing: {tree_url}")
    if len(listing) >= 1000:
        raise ValueError(f"Hugging Face file listing requires pagination: {tree_url}")
    for entry in listing:
        if entry.get("type") == "file" and entry.get("path") == relative.as_posix():
            return entry
    raise FileNotFoundError(
        f"Benchmark file {repository_path!r} is not present in {repository}@{revision}"
    )


def _download_huggingface_file(
    repository: str,
    revision: str,
    repository_path: str,
    *,
    max_bytes: int,
) -> Path:
    relative = _safe_relative_path(repository_path)
    entry = _huggingface_file_info(repository, revision, repository_path)
    size = entry.get("size")
    if not isinstance(size, int) or size < 0:
        raise ValueError(f"Invalid file size in Hugging Face metadata: {repository_path}")
    lfs = entry.get("lfs") or {}
    expected_sha256 = lfs.get("oid")
    cache_path = (
        Path(get_base_dir())
        / "task_data"
        / repository.replace("/", "--")
        / revision
        / Path(*relative.parts)
    )
    url_path = urllib.parse.quote(relative.as_posix(), safe="/")
    url = f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{url_path}"
    return _download_file(
        url,
        cache_path,
        max_bytes=max_bytes,
        expected_size=size,
        expected_sha256=expected_sha256,
    )


def _is_git_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(80).startswith(
            b"version https://git-lfs.github.com/spec/v1"
        )


def _read_task_json(path: Path, url: str) -> dict[str, Any]:
    if path.is_file() and not _is_git_lfs_pointer(path):
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    else:
        cached = (
            Path(get_base_dir())
            / "task_data"
            / "github"
            / f"{hashlib.sha256(url.encode()).hexdigest()}.json"
        )
        cached = _download_file(url, cached, max_bytes=_MAX_METADATA_BYTES)
        with cached.open(encoding="utf-8") as stream:
            value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in benchmark task file: {path}")
    return value


def _read_task_csv(path: Path, url: str) -> list[dict[str, str]]:
    if path.is_file() and not _is_git_lfs_pointer(path):
        source = path
    else:
        source = _download_file(
            url,
            Path(get_base_dir())
            / "task_data"
            / "github"
            / f"{hashlib.sha256(url.encode()).hexdigest()}.csv",
            max_bytes=_MAX_METADATA_BYTES,
        )
    with source.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _make_task(
    benchmark: str,
    task_id: str,
    question: str,
    *,
    reference_answer: Any = None,
    answer_type: str | None = None,
    data_sources: list[str] | None = None,
    guidelines: str = "",
    metadata: dict[str, Any] | None = None,
    choices: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "task_id": task_id,
        "question": question,
        "reference_answer": reference_answer,
        "answer_type": answer_type,
        "data_sources": data_sources or [],
        "guidelines": guidelines,
        "metadata": metadata or {},
        "choices": choices or [],
    }


def _source_paths(description: str) -> list[str]:
    paths = re.findall(r"dataset/[A-Za-z0-9._/-]+", description)
    safe_paths = []
    for path in paths:
        relative = _safe_relative_path(path)
        if relative.parts[0] != "dataset":
            raise ValueError(f"Invalid benchmark dataset path: {path!r}")
        safe_paths.append(relative.as_posix())
    return list(dict.fromkeys(safe_paths))


def _load_krama_row(task_id: str) -> dict[str, Any]:
    match = re.match(r"^([a-z]+)-", task_id)
    if match is None:
        raise ValueError(f"Invalid KramaBench task ID: {task_id!r}")
    domain = match.group(1)
    local_workload = AGENCY_ROOT / "Kramabench" / "workload"
    candidates = (
        (local_workload / f"{domain}.json", f"workload/{domain}.json"),
        (local_workload / f"{domain}-tiny.json", f"workload/{domain}-tiny.json"),
        (
            local_workload / "quick-start-questions.json",
            "workload/quick-start-questions.json",
        ),
    )
    for local_path, repository_path in candidates:
        if local_path.is_file():
            with local_path.open(encoding="utf-8") as stream:
                rows = json.load(stream)
        else:
            path = _download_huggingface_file(
                KRAMABENCH_REPOSITORY,
                KRAMABENCH_REVISION,
                repository_path,
                max_bytes=_MAX_METADATA_BYTES,
            )
            with path.open(encoding="utf-8") as stream:
                rows = json.load(stream)
        if not isinstance(rows, list):
            raise ValueError(f"Expected a list in KramaBench workload: {local_path}")
        for row in rows:
            if str(row.get("id")) == task_id:
                return row
    raise ValueError(f"KramaBench task {task_id!r} was not found")


def _load_earth_bench_row(task_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9]{1,3}", task_id) or not 1 <= int(task_id) <= 248:
        raise ValueError("Earth-Bench-V2 task ID must be an integer from 1 to 248")
    path = _download_huggingface_file(
        EARTH_BENCH_REPOSITORY,
        EARTH_BENCH_REVISION,
        "task_index.jsonl",
        max_bytes=_MAX_METADATA_BYTES,
    )
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("question_id")) == str(int(task_id)):
                choices = row.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError(f"Earth-Bench-V2 task {task_id} has no choices")
                if len(choices) > 26:
                    raise ValueError(
                        f"Earth-Bench-V2 task {task_id} has too many choices"
                    )
                reference = row.get("reference_answer")
                if (
                    not isinstance(reference, str)
                    or reference not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(choices)]
                ):
                    raise ValueError(
                        f"Earth-Bench-V2 task {task_id} has an invalid reference"
                    )
                return row
    raise ValueError(f"Earth-Bench-V2 task {task_id!r} was not found")


def load_benchmark_task(benchmark: str, task_id: str) -> dict[str, Any]:
    """Load one task and its reference annotation without exposing the answer in context."""
    benchmark = normalize_benchmark_name(benchmark)
    task_id = str(task_id)

    if benchmark == "GeoAnalystBench":
        url = (
            "https://raw.githubusercontent.com/jph6366/GeoAnalystBench/"
            "b5d8c40a8d23639ec77e9acb11f79fd033c07338/"
            "dataset/GeoAnalystBench.csv"
        )
        for row in _read_task_csv(GEOANALYST_TASKS_PATH, url):
            if row.get("id") == task_id:
                description = row.get("Dataset Description", "")
                return _make_task(
                    benchmark,
                    task_id,
                    row.get("Instruction") or row.get("Task", ""),
                    data_sources=_source_paths(description),
                    guidelines=(
                        f"Domain knowledge:\n{row.get('Domain Knowledge', '')}\n\n"
                        f"Dataset description:\n{description}\n\n"
                        f"Suggested workflow:\n{row.get('Human Designed Workflow', '')}"
                    ),
                    metadata={"title": row.get("Task", "")},
                )
        raise ValueError(f"GeoAnalystBench task {task_id!r} was not found")

    if benchmark == "GeoBenchX":
        url = (
            "https://raw.githubusercontent.com/jph6366/GeoBenchX/"
            "0edf6109ea5dca3e70fdfe081d39c9ccd0f832fb/"
            "benchmark_set/tasks_and_reference_solutions.json"
        )
        payload = _read_task_json(GEOBENCHX_TASKS_PATH, url)
        tasks = payload.get("tasks")
        if not isinstance(tasks, list):
            raise ValueError("GeoBenchX task file has no task list")
        for row in tasks:
            if row.get("task_ID") == task_id:
                return _make_task(
                    benchmark,
                    task_id,
                    row.get("task_text", ""),
                    guidelines="Task labels: " + ", ".join(row.get("task_labels", [])),
                    metadata={"task_labels": row.get("task_labels", [])},
                )
        raise ValueError(f"GeoBenchX task {task_id!r} was not found")

    if benchmark == "KramaBench":
        row = _load_krama_row(task_id)
        if not isinstance(row.get("data_sources"), list):
            raise ValueError(f"KramaBench task {task_id} has invalid data sources")
        return _make_task(
            benchmark,
            task_id,
            str(row.get("query", "")),
            reference_answer=row.get("answer"),
            answer_type=row.get("answer_type"),
            data_sources=[str(path) for path in row["data_sources"]],
            metadata={"domain": task_id.split("-", 1)[0]},
        )

    if benchmark == "GABench":
        url = (
            f"https://huggingface.co/datasets/{GABENCH_REPOSITORY}/resolve/"
            f"{GABENCH_REVISION}/benchmark/benchmark.csv"
        )
        rows = _read_task_csv(GABENCH_TASKS_PATH, url)
        for row in rows:
            if row.get("ID") == task_id:
                description = row.get("Data Description", "")
                reference_answer = None
                answer_type = None
                if task_id == "9":
                    reference_path = _download_huggingface_file(
                        GABENCH_REPOSITORY,
                        GABENCH_REVISION,
                        "dataset/result/deforestation_rate.csv",
                        max_bytes=_MAX_METADATA_BYTES,
                    )
                    with reference_path.open(
                        encoding="utf-8-sig", newline=""
                    ) as stream:
                        reference_rows = list(csv.DictReader(stream))
                    if (
                        len(reference_rows) != 1
                        or "percentage_deforestation" not in reference_rows[0]
                    ):
                        raise ValueError(
                            "GABench task 9 reference output has an unexpected schema"
                        )
                    reference_answer = reference_rows[0]["percentage_deforestation"]
                    answer_type = "numeric_fraction_or_percent"
                return _make_task(
                    benchmark,
                    task_id,
                    row.get("Task Description", ""),
                    reference_answer=reference_answer,
                    answer_type=answer_type,
                    data_sources=_source_paths(description),
                    guidelines=(
                        f"Domain: {row.get('Domain', '')}\n"
                        f"Dataset description:\n{description}"
                    ),
                    metadata={"title": row.get("Task Description", "")},
                )
        raise ValueError(f"GABench task {task_id!r} was not found")

    row = _load_earth_bench_row(task_id)
    return _make_task(
        benchmark,
        str(int(task_id)),
        row["question"],
        reference_answer=row.get("reference_answer"),
        answer_type="multiple_choice",
        metadata={"modality": row.get("modality", "")},
        choices=row["choices"],
    )


def _load_earth_bench_data_files(
    task_id: str,
    max_data_bytes: int,
) -> dict[str, str]:
    task_id = str(int(task_id))
    tree_url = (
        f"https://huggingface.co/api/datasets/{EARTH_BENCH_REPOSITORY}/tree/"
        f"{EARTH_BENCH_REVISION}/data/question{task_id}"
        "?recursive=true&limit=1000"
    )
    listing = json.loads(_read_url(tree_url, _MAX_METADATA_BYTES))
    if not isinstance(listing, list):
        raise ValueError("Unexpected Earth-Bench-V2 file listing")
    files = [entry for entry in listing if entry.get("type") == "file"]
    if len(files) >= 1000:
        raise ValueError(
            f"Earth-Bench-V2 task {task_id} requires a paginated asset listing"
        )
    if not files:
        raise FileNotFoundError(
            f"No data assets were listed for Earth-Bench-V2 task {task_id}"
        )

    task_root = f"data/question{task_id}"
    validated: list[tuple[PurePosixPath, dict[str, Any], int]] = []
    total_size = 0
    for entry in files:
        relative = _safe_relative_path(str(entry.get("path", "")))
        if relative.parts[:2] != ("data", f"question{task_id}"):
            raise ValueError(
                f"Earth-Bench-V2 asset is outside {task_root}: {relative.as_posix()}"
            )
        size = entry.get("size")
        if not isinstance(size, int) or size < 0:
            raise ValueError(
                f"Invalid Earth-Bench-V2 asset size: {relative.as_posix()}"
            )
        total_size += size
        validated.append((relative, entry, size))
    if total_size > max_data_bytes:
        raise ValueError(
            f"Earth-Bench-V2 task {task_id} requires "
            f"{total_size / (1024 * 1024):.1f} MiB, exceeding the configured "
            f"download limit of {max_data_bytes / (1024 * 1024):.0f} MiB"
        )

    data_files: dict[str, str] = {}
    for relative, entry, size in sorted(
        validated, key=lambda item: item[0].as_posix()
    ):
        filename = relative.name
        if filename in data_files:
            raise ValueError(
                f"Duplicate Earth-Bench-V2 asset filename: {filename}"
            )
        lfs = entry.get("lfs") or {}
        destination = (
            Path(get_base_dir())
            / "task_data"
            / EARTH_BENCH_REPOSITORY.replace("/", "--")
            / EARTH_BENCH_REVISION
            / Path(*relative.parts)
        )
        url_path = urllib.parse.quote(relative.as_posix(), safe="/")
        url = (
            f"https://huggingface.co/datasets/{EARTH_BENCH_REPOSITORY}/resolve/"
            f"{EARTH_BENCH_REVISION}/{url_path}"
        )
        downloaded = _download_file(
            url,
            destination,
            max_bytes=size,
            expected_size=size,
            expected_sha256=(lfs.get("oid") if lfs else None),
        )
        data_files[filename] = str(downloaded)
    return data_files


def load_benchmark_data_files(
    task: dict[str, Any],
    *,
    max_data_bytes: int = _DEFAULT_MAX_DATA_BYTES,
) -> dict[str, str]:
    """Download only the selected task's assets into the configured cache."""
    if max_data_bytes <= 0:
        raise ValueError("max_data_bytes must be a positive integer")
    benchmark = normalize_benchmark_name(str(task["benchmark"]))
    task_id = str(task["task_id"])
    if benchmark == "GeoBenchX":
        return {}
    if benchmark == "Earth-Bench-V2":
        return _load_earth_bench_data_files(task_id, max_data_bytes)

    data_sources = task.get("data_sources", [])
    if not isinstance(data_sources, list):
        raise ValueError(f"{benchmark} task {task_id} has invalid data sources")

    data_files: dict[str, str] = {}
    remaining = max_data_bytes
    for source in data_sources:
        relative = _safe_relative_path(str(source))
        if benchmark == "KramaBench":
            if len(relative.parts) != 1:
                raise ValueError(f"Invalid KramaBench data source: {source!r}")
            domain = task.get("metadata", {}).get("domain")
            if not isinstance(domain, str) or not re.fullmatch(r"[a-z]+", domain):
                raise ValueError(f"Invalid KramaBench domain for task {task_id}")
            local_path = (
                AGENCY_ROOT
                / "Kramabench"
                / "data"
                / domain
                / "input"
                / relative.name
            )
            if local_path.is_file() and not _is_git_lfs_pointer(local_path):
                asset = local_path
            else:
                repository_path = (
                    f"data/{domain}/input/{relative.as_posix()}"
                )
                asset = _download_huggingface_file(
                    KRAMABENCH_REPOSITORY,
                    KRAMABENCH_REVISION,
                    repository_path,
                    max_bytes=remaining,
                )
        elif benchmark in {"GeoAnalystBench", "GABench"}:
            if relative.parts[0] != "dataset":
                raise ValueError(f"Invalid {benchmark} data source: {source!r}")
            asset = _download_huggingface_file(
                GABENCH_REPOSITORY,
                GABENCH_REVISION,
                relative.as_posix(),
                max_bytes=remaining,
            )
        else:
            raise ValueError(f"No data loader is available for {benchmark}")

        remaining -= asset.stat().st_size
        if remaining < 0:
            raise ValueError(
                f"{benchmark} task {task_id} exceeds the configured data limit "
                f"of {max_data_bytes / (1024 * 1024):.0f} MiB"
            )
        if relative.name in data_files:
            raise ValueError(
                f"Duplicate data filename in {benchmark} task {task_id}: "
                f"{relative.name}"
            )
        data_files[relative.name] = str(asset)
    return data_files


def _parse_number(answer: str):
    final_answer = re.findall(
        r"(?is)FINAL(?:_VAR)?\((.*?)\)", answer
    )
    candidate = final_answer[-1] if final_answer else answer
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", candidate)
    if not matches:
        return None
    return Decimal(matches[-1].replace(",", ""))


def _parse_choice(answer: str, choices: list[str]) -> str | None:
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(choices)]
    final_answer = re.findall(
        r"(?is)FINAL(?:_VAR)?\((.*?)\)", answer
    )
    candidate = final_answer[-1].strip() if final_answer else answer.strip()
    explicit = re.findall(
        r"(?i)\b(?:answer|option)\s*(?:is|:)\s*([A-Z])\b",
        candidate,
    )
    if explicit and explicit[-1].upper() in labels:
        return explicit[-1].upper()
    match = re.match(
        r"(?i)^\s*(?:option\s*)?([A-Z])(?:[.)\s:,-]|$)",
        candidate,
    )
    if match is not None and match.group(1).upper() in labels:
        return match.group(1).upper()
    normalized = candidate.casefold()
    matches = [
        labels[index]
        for index, choice in enumerate(choices)
        if normalized == choice.strip().casefold()
    ]
    return matches[0] if len(matches) == 1 else None


def score_benchmark_answer(
    task: dict[str, Any],
    answer: str,
) -> bool | None:
    """Score only benchmark tasks with a directly comparable reference annotation."""
    reference = task.get("reference_answer")
    if reference is None:
        return None
    answer_type = task.get("answer_type")
    if answer_type == "multiple_choice":
        selected = _parse_choice(answer, task.get("choices", []))
        return selected is not None and selected == str(reference).upper()
    predicted = _parse_number(answer)
    if predicted is None:
        return False
    expected = Decimal(str(reference))
    if answer_type == "numeric_exact":
        return predicted == expected
    if answer_type == "numeric_fraction_or_percent":
        if predicted > 1:
            predicted /= Decimal(100)
        return abs(predicted - expected) <= Decimal("0.005")
    return None
