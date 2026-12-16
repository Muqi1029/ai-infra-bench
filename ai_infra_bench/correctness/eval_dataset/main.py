import json
import logging
import os
from argparse import ArgumentParser
from pathlib import Path

from ai_infra_bench.utils.req import add_common_args

logger = logging.getLogger(__name__)

DATASET_CHOICES = ["gsm8k", "aime25", "gpqa", "hle", "constrained_decoding"]
DEEPSWE_EVAL = "deepswe"
AGENT_DATASET_CHOICES = [DEEPSWE_EVAL]


def parse_args(argv=None):
    parser = ArgumentParser()
    add_common_args(parser)

    parser.add_argument(
        "--max-concurrency",
        type=int,
        help="Concurrent requests or trials (default: 32; DeepSWE: 1)",
    )
    parser.add_argument(
        "--repeat", type=int, help="Evaluation rounds or attempts per task (default: 1)"
    )

    parser.add_argument(
        "--evals",
        nargs="+",
        choices=["all", *DATASET_CHOICES, *AGENT_DATASET_CHOICES],
        required=True,
        help="Evaluations to run; all covers the HTTP datasets, not DeepSWE",
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Dataset YAML, or a Pier job config when running DeepSWE",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        help="Dataset path, DeepSWE repository, tasks directory, or single task",
    )
    parser.add_argument(
        "--num-shots", type=int, default=5, help="Few-shot count for HTTP datasets"
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        help="Maximum questions, or sampled tasks for DeepSWE",
    )
    parser.add_argument(
        "--metric-path",
        type=str,
        help="Optional path to save evaluation summary (.json or .yaml)",
    )
    parser.add_argument(
        "--result-path",
        type=str,
        default=None,
        help="Optional path to append unified machine-readable JSONL result records",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Optional label describing this evaluation run",
    )
    parser.add_argument(
        "--service-version",
        type=str,
        default=None,
        help="Optional tested inference service version recorded in result metadata",
    )
    parser.add_argument(
        "--report-to",
        default=os.environ.get("AIB_REPORT_URL"),
        help="Optional AIB platform URL to upload evaluation results ($AIB_REPORT_URL)",
    )

    deepswe_group = parser.add_argument_group("DeepSWE")
    deepswe_group.add_argument(
        "--deepswe-agent",
        help="Pier agent (default: mini-swe-agent unless --config defines agents)",
    )
    deepswe_group.add_argument(
        "--deepswe-environment",
        choices=["docker", "modal"],
        help="Pier sandbox environment (default: docker)",
    )
    deepswe_group.add_argument(
        "--deepswe-jobs-dir", help="Directory where Pier writes job results"
    )
    deepswe_group.add_argument(
        "--deepswe-sample-seed",
        type=int,
        help="Deterministic task sampling seed (default: 0 with --num-questions)",
    )
    deepswe_group.add_argument(
        "--deepswe-env-file", help="Environment file passed to Pier"
    )
    deepswe_group.add_argument(
        "--deepswe-yes",
        action="store_true",
        help="Auto-confirm Pier host environment access prompts",
    )

    args = parser.parse_args(argv)
    if args.config and len(args.evals) != 1:
        parser.error("--config can only be used with exactly one --evals value")
    if args.num_shots < 0:
        parser.error("--num-shots must be non-negative")
    if args.max_concurrency is not None and args.max_concurrency < 1:
        parser.error("--max-concurrency must be positive")
    if args.repeat is not None and args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.num_questions is not None and args.num_questions < 1:
        parser.error("--num-questions must be positive")
    if args.result_path and not args.result_path.lower().endswith(".jsonl"):
        parser.error("--result-path must end with .jsonl")

    if DEEPSWE_EVAL in args.evals:
        if len(args.evals) != 1:
            parser.error("deepswe must be run separately from HTTP dataset evaluations")
        if not args.model and not args.config:
            parser.error("deepswe requires --model or a Pier --config")
        if args.override_payload:
            parser.error("--override-payload is not supported by deepswe")
        if args.max_concurrency is None and not args.config:
            args.max_concurrency = 1
        if args.repeat is None and not args.config:
            args.repeat = 1
        return args

    if "all" in args.evals:
        logger.info(f"--evals has all, means eval all datasets: {DATASET_CHOICES}")
        args.evals = DATASET_CHOICES

    args.base_url = args.base_url or "http://localhost:9090"
    args.max_concurrency = args.max_concurrency or 32
    args.repeat = args.repeat or 1
    if not args.base_url.startswith(("http://", "https://")):
        args.base_url = f"http://{args.base_url}"
    return args


def main(argv=None):
    runtime_args = parse_args(argv)

    if runtime_args.evals == [DEEPSWE_EVAL]:
        from ai_infra_bench.correctness.eval_dataset.deepswe import DeepSWERuntime

        try:
            return DeepSWERuntime(runtime_args).run()
        except (RuntimeError, ValueError) as error:
            logger.error("DeepSWE evaluation failed: %s", error)
            return 1

    import asyncio

    from ai_infra_bench.correctness.eval_dataset.base import EvalRuntime

    eval_runtime = EvalRuntime(runtime_args)
    rc = asyncio.run(eval_runtime.run())
    records = getattr(eval_runtime, "recorded_runs", [])
    if runtime_args.metric_path and records:
        out_path = Path(runtime_args.metric_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_records = [
            {
                k: v
                for k, v in r.items()
                if k not in {"cases", "round_details", "eval_meta"}
            }
            for r in records
        ]
        if out_path.suffix.lower() in {".yaml", ".yml"}:
            import yaml

            out_path.write_text(
                yaml.safe_dump(export_records, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        else:
            out_path.write_text(
                json.dumps(export_records, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    if getattr(runtime_args, "result_path", None) and records:
        from ai_infra_bench.result import (
            append_result_record,
            build_eval_dataset_result_records,
        )

        for rec in build_eval_dataset_result_records(records, runtime_args):
            append_result_record(runtime_args.result_path, rec)
    if runtime_args.report_to and records:
        from ai_infra_bench.monitor.telemetry import report_to_platform
        from ai_infra_bench.result import (
            compute_file_digest,
            compute_override_payload_digest,
            compute_prompt_template_digest,
        )
        from ai_infra_bench.utils.req import sanitize_sampling_params

        override_sampling, override_digest = compute_override_payload_digest(
            getattr(runtime_args, "override_payload", None)
        )
        ds_digest = compute_file_digest(getattr(runtime_args, "dataset_path", None))
        report_runs = []
        for r in records:
            eval_meta = r.get("eval_meta") or {}
            default_sampling = sanitize_sampling_params(
                eval_meta.get("default_payload")
            )
            merged_sampling = {**default_sampling, **override_sampling}
            merged_sampling.pop("model", None)
            clean_r = {
                k: v for k, v in r.items() if k not in {"round_details", "eval_meta"}
            }
            clean_r["dataset_version"] = ds_digest
            clean_r["config_snapshot"] = {
                "model": runtime_args.model,
                "suite_name": r.get("suite_name"),
                "dataset": str(
                    eval_meta.get("dataset")
                    or str(r.get("suite_name") or "dataset").lower().replace(" ", "_")
                ),
                "dataset_version": ds_digest,
                "num_shots": (
                    int(eval_meta["num_shots"])
                    if eval_meta.get("num_shots") is not None
                    else getattr(runtime_args, "num_shots", None)
                ),
                "num_questions": (
                    int(eval_meta["num_questions"])
                    if eval_meta.get("num_questions") is not None
                    else getattr(runtime_args, "num_questions", None)
                ),
                "prompt_template_digest": compute_prompt_template_digest(
                    eval_meta.get("prompt_template")
                ),
                "sampling": merged_sampling,
                "override_payload_digest": override_digest,
                "seed": getattr(runtime_args, "seed", None),
                "max_concurrency": runtime_args.max_concurrency,
                "repeat": runtime_args.repeat,
            }
            report_runs.append(clean_r)
        report_to_platform(
            runtime_args.report_to,
            {
                "kind": "correctness",
                "base_url": runtime_args.base_url,
                "model": runtime_args.model,
                "runs": report_runs,
            },
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
