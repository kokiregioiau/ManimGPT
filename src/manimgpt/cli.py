import argparse
import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from time import perf_counter
from pathlib import Path

from manimgpt.config import ManimGPTError, load_config, write_json, write_text
from manimgpt.evaluation.benchmark import benchmark, run_directory
from manimgpt.evaluation.suite import DEFAULT_SUITE, read_suite
from manimgpt.hardware.detect import diagnose
from manimgpt.hardware.monitor import MemoryPolicy
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.models.inference import complete
from manimgpt.models.loader import GENERATION_BUDGETS, Settings, load_backend
from manimgpt.models.registry import registry


def _print(data: dict) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="manimgpt", description="Offline Manim CE source generation and evaluation")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="project root containing configs/")
    core = parser.add_subparsers(dest="command", required=True)
    doctor = core.add_parser("doctor", help="write Windows hardware and runtime diagnostics")
    doctor.add_argument("--output", type=Path)
    models = core.add_parser("models", help="inspect or test model artifacts")
    model_sub = models.add_subparsers(dest="action", required=True)
    model_sub.add_parser("list", help="show supported GGUF artifacts and research candidates")
    smoke = model_sub.add_parser("benchmark", help="run a short text inference and measure the backend")
    smoke.add_argument("--model")
    smoke.add_argument("--prompt", default="Reply with exactly one word: ready")
    generate = core.add_parser("generate", help="generate Python source for review")
    generate.add_argument("prompt")
    generate.add_argument("--model")
    generate.add_argument("--budget", choices=GENERATION_BUDGETS, default="standard",
                          help="use the Long context and output budget for complex scenes")
    generate.add_argument("--output", type=Path, help="copy a statically valid scene to a custom path")
    generate.add_argument("--variant", choices=("baseline", "improved", "grounded", "verified", "composed"),
                          default="improved")
    generate.add_argument("--storyboard-approach", choices=("head_to_tail", "parallelogram", "two_routes"),
                          help="override the vector storyboard presentation in Composed mode")
    plan = core.add_parser("plan", help="show matching Manim techniques and checked scene facts without loading a model")
    plan.add_argument("prompt")
    recode = core.add_parser("recode", help="repair, rewrite or check a Python scene for review")
    recode.add_argument("source", type=Path)
    recode.add_argument("--method", choices=("fix", "rewrite", "check"), default="fix")
    recode.add_argument("--instruction", default="")
    recode.add_argument("--lines", type=int, nargs=2, metavar=("START", "END"))
    recode.add_argument("--model")
    recode.add_argument("--budget", choices=GENERATION_BUDGETS, default="standard",
                        help="use the Long budget for a selected rewrite")
    approved = core.add_parser("render", help="render a saved scene whose class and source hash you approved")
    approved.add_argument("run", type=Path)
    approved.add_argument("--scene", required=True)
    approved.add_argument("--approve-sha256", required=True)
    approved.add_argument("--quality", choices=("preview", "layout", "720p"), default="preview")
    approved.add_argument("--vision-review", action="store_true",
                          help="send sampled frames, prompt and saved feedback to the configured vision service")
    audit_video = core.add_parser("audit-video", help="measure nearly black intervals in a saved video locally")
    audit_video.add_argument("video", type=Path)
    assembly = core.add_parser("assemble", help="assemble reviewed 720p Studio clips and save join frames")
    assembly.add_argument("renders", nargs="+", metavar="RENDER_ID")
    check = core.add_parser("check", help="compile and inspect source without executing it")
    check.add_argument("source", type=Path)
    dataset = core.add_parser("dataset", help="validate and materialize the original scene corpus")
    dataset_sub = dataset.add_subparsers(dest="action", required=True)
    dataset_sub.add_parser("validate", help="validate schema, splits, syntax and math without rendering")
    dataset_sub.add_parser("build", help="render trusted fixtures and write validated split manifests")
    trusted = dataset_sub.add_parser("render", help="render one built-in trusted fixture by ID")
    trusted.add_argument("fixture_id")
    training = core.add_parser("train", help="fit local CPU research models")
    training_sub = training.add_subparsers(dest="action", required=True)
    train_router = training_sub.add_parser("router", help="train and evaluate the prompt router")
    train_router.add_argument("--output", type=Path, help="override the published prompt router artifact path")
    gate = training_sub.add_parser("adapter", help="run and reload a one-step CPU LoRA feasibility checkpoint")
    gate.add_argument("--dry-run", action="store_true", required=True,
                      help="run the smallest training experiment: one optimizer step, save, and a fresh reload")
    gate.add_argument("--precision", choices=("float32", "bfloat16"),
                      help="admit only this precision (default: FP32, then a BF16 probe and admission if FP32 is blocked)")
    gate.add_argument("--offload-frozen", action="store_true",
                      help="experimental: map the frozen prefix blocks from the verified BF16 snapshot on disk")
    gate.add_argument("--streamed", action="store_true",
                      help="exact layer-streamed fit: read frozen blocks one at a time; keep target blocks and head")
    gate.add_argument("--pipeline-check", action="store_true",
                      help="exercise the same workers on a random tiny Qwen2 with the pinned tokenizer (not pretrained)")
    domain = training_sub.add_parser("domain", help="train and reload one Phase 5 domain adapter (layer-streamed)")
    domain.add_argument("--precision", choices=("float32", "bfloat16"), help="compute precision (default FP32)")
    domain.add_argument("--pipeline-check", action="store_true",
                        help="train on a random tiny Qwen2 and replay every step on the full PEFT model")
    domain.add_argument("--expert", help="override domain_expert from configs/training.yaml")
    domain.add_argument("--epochs", type=int, help="override domain_epochs")
    domain.add_argument("--lr", type=float, help="override domain_learning_rate")
    domain.add_argument("--rank", type=int, help="override the LoRA rank")
    domain.add_argument("--alpha", type=int, help="override the LoRA alpha")
    domain.add_argument("--layer", type=int, help="override the single LoRA target layer")
    domain.add_argument("--profile", help="apply a named profile from configs/training-profiles.yaml first")
    compare = training_sub.add_parser("compare", help="compare trained domain adapters and prompt routing on held-out rows")
    compare.add_argument("--adapters", type=Path, nargs="+", required=True, metavar="RUN",
                         help="passed `train domain` run directories under runs/")
    compare.add_argument("--precision", choices=("float32", "bfloat16"), help="default: the adapters' precision")
    compare.add_argument("--control", type=Path, metavar="RUN",
                         help="a passed `train domain --expert mixed-control` run, evaluated as a baseline only")
    compare.add_argument("--profile", help="the training profile the adapters were trained with")
    contrast = training_sub.add_parser("contrast", help="paired held-out comparison of two trained adapters")
    contrast.add_argument("--runs", type=Path, nargs=2, required=True, metavar="RUN",
                          help="two passed `train domain` runs; the difference is first minus second")
    contrast.add_argument("--split", choices=("validation", "test"), default="test",
                          help="held-out split (use test when an adapter selected its epoch on validation)")
    reference = training_sub.add_parser("reference",
                                        help="fit and evaluate the tiny synthetic transformer and sparse adapters")
    reference.add_argument("--router-steps", type=int,
                           help="override reference_router_steps for a router-budget sensitivity run")
    adapters = core.add_parser("adapters", help="deployment checks for trained LoRA adapters")
    adapters_sub = adapters.add_subparsers(dest="action", required=True)
    gguf = adapters_sub.add_parser("gguf", help="convert adapters to GGUF and verify llama.cpp scaling against PyTorch")
    gguf.add_argument("--adapters", type=Path, nargs="+", required=True, metavar="RUN",
                      help="passed `train domain` run directories, in the order of the configured scale vectors")
    gguf.add_argument("--base", choices=("registry", "converted", "quantized"),
                      help="serve the pinned deployment GGUF, a GGUF converted from the training snapshot, "
                           "or that conversion quantized with llama-quantize")
    gguf.add_argument("--base-outtype", choices=("bf16", "f16"), help="output type for --base converted")
    gguf.add_argument("--profile", help="the training profile the adapters were trained with")
    generate_adapters = adapters_sub.add_parser(
        "generate", help="greedy generation with adapters and prompt routing on held-out prompts (static scoring)")
    generate_adapters.add_argument("--adapters", type=Path, nargs="+", metavar="RUN",
                                   help="passed `train domain` run directories (routable domain adapters)")
    generate_adapters.add_argument("--control", type=Path, metavar="RUN",
                                   help="the passed `train domain --expert mixed-control` run")
    generate_adapters.add_argument("--single", type=Path, nargs="+", metavar="RUN",
                                   help="evaluate these adapters alone, plus the backbone with and without the "
                                        "improved system prompt (instead of --adapters/--control)")
    generate_adapters.add_argument("--profile", help="the training profile the adapters were trained with")
    generate_adapters.add_argument("--context-tokens", type=int,
                                   help="with --single: override the inference context window for this run only")
    generate_adapters.add_argument("--max-tokens", type=int,
                                   help="with --single: override the new-token budget for this run only")
    generate_adapters.add_argument("--reuse", type=Path, metavar="RUN",
                                   help="copy generations from an interrupted adapter-gen run with an identical manifest")
    experts = core.add_parser("experts", help="inspect proposed experts or route a prompt")
    experts_sub = experts.add_subparsers(dest="action", required=True)
    experts_sub.add_parser("list", help="list the proposed expert targets")
    route = experts_sub.add_parser("route", help="rank expert candidates with a trained prompt classifier")
    route.add_argument("prompt")
    route.add_argument("--top-k", choices=(1, 2), type=int, default=1)
    route.add_argument("--router", type=Path, help="override the prompt router artifact path")
    ui = core.add_parser("ui", help="open the local Studio and Control Room in a browser (127.0.0.1 only)")
    ui.add_argument("--port", type=int, default=0, help="local port (default: any free port)")
    ui.add_argument("--no-browser", action="store_true", help="print the URL without opening a browser")
    bench = core.add_parser("benchmark", help="run the local static benchmark")
    bench_sub = bench.add_subparsers(dest="action", required=True)
    inspect = bench_sub.add_parser("inspect", help="verify the frozen benchmark without inference")
    inspect.add_argument("--cases", type=Path)
    score = bench_sub.add_parser("score-verified", help="score a Verified Scenes Challenge benchmark")
    score.add_argument("run", type=Path)
    bench_sub.add_parser("render-verified-fixtures", help="render the built-in Verified emitter fixtures")
    bench_sub.add_parser("render-visual-fixtures", help="render local visual controls and deliberate regressions")
    bench_sub.add_parser("measure-layout-learning", help="test a confirmed rule on held-out convolution inputs")
    visual_cost = bench_sub.add_parser("compare-visual-generation", help="compare checked and freeform generation costs")
    visual_cost.add_argument("--model")
    composed_pilot = bench_sub.add_parser("compare-composed", help="run the frozen 30-task composed-scene pilot")
    composed_pilot.add_argument("--resume", type=Path, metavar="RUN", help="resume or collect approved layout renders")
    composed_pilot.add_argument("--reviews", type=Path, help="record hash-bound reviews of rendered direct-Python drafts")
    run = bench_sub.add_parser("run", help="run the frozen ManimBench-Lite suite")
    run.add_argument("--model", action="append", help="repeat to compare models sequentially")
    run.add_argument("--variant", choices=("baseline", "improved", "verified", "verified-model"),
                     action="append", help="repeat to compare methods")
    run.add_argument("--cases", type=Path, help="optional path to a compatible JSON suite")
    run.add_argument("--resume", type=Path, metavar="RUN", help="resume with the original suite, models and settings")
    run.add_argument("--context-tokens", type=int, help="override context size for this benchmark")
    run.add_argument("--max-tokens", type=int, help="override the completion cap for this benchmark")
    return parser


def _passed(check: dict) -> bool:
    return check["syntax_valid"] and bool(check["scene_classes"])


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "audit-video":
        try:
            import av
        except ImportError as exc:
            raise ManimGPTError("Video audit requires the Manim dependencies (uv sync --extra manim).") from exc
        from manimgpt.manim.frame_evidence import audit_video

        try:
            _print(audit_video(args.video))
        except (av.FFmpegError, OSError, ValueError) as exc:
            raise ManimGPTError(f"Could not audit {args.video}: {exc}") from exc
        return 0
    if args.command == "assemble":
        from manimgpt.manim.sequence import assemble

        _print(assemble(args.project.resolve(), args.renders))
        return 0
    if args.command == "plan":
        from manimgpt.manim.knowledge import techniques_for
        from manimgpt.manim.verified import verify_request

        _print({"decision": verify_request(args.prompt), "techniques": techniques_for(args.prompt)})
        return 0
    if args.command == "check":
        data = inspect_source(args.source.read_text(encoding="utf-8-sig"), str(args.source))
        _print(data)
        return 0 if _passed(data) else 1

    project = args.project.resolve()
    if args.command == "recode":
        from manimgpt.manim.recode import recode_scene

        start, end = args.lines or (None, None)
        result = recode_scene(project, args.source.read_text(encoding="utf-8-sig"), args.method,
                              args.instruction, start, end, args.model, budget=args.budget)
        _print(result)
        return 0 if result["passed"] else 1
    if args.command == "render":
        from manimgpt.studio import render_approved
        from manimgpt.ui.data import _run_path

        run = _run_path(project, args.run.name)
        if not run.name.startswith("generate-") or (args.run.parent != Path(".") and args.run.resolve() != run):
            raise ManimGPTError("Provide a generation directory in this project's runs directory.")
        result = render_approved(project, run, args.approve_sha256, args.scene, quality=args.quality,
                                 vision_review_requested=args.vision_review)
        _print(result)
        return 0 if result["passed"] else 1
    if args.command == "ui":
        from manimgpt.ui.server import serve

        return serve(project, args.port, not args.no_browser)
    if args.command == "train":
        if args.action == "router":
            from manimgpt.training.train_router import train_router

            _print(train_router(project, args.output))
            return 0
        if args.action == "contrast":
            from manimgpt.training.contrast import run_contrast

            result, code = run_contrast(project, args.runs[0], args.runs[1], args.split)
            _print(result)
            return code
        from manimgpt.training.supervise import run_experiment

        if args.action == "adapter":
            if args.offload_frozen and (args.pipeline_check or args.streamed):
                raise ManimGPTError("--offload-frozen cannot be combined with --pipeline-check or --streamed")
            kind = "adapter-smoke" if args.pipeline_check else "adapter-gate"
        elif args.action == "domain":
            kind = "domain-smoke" if args.pipeline_check else "domain"
        elif args.action == "compare":
            kind = "compare"
        else:
            kind = "reference"
        # Exit codes: 0 passed, 1 failed, 2 blocked at memory admission.
        overrides = {"reference_router_steps": args.router_steps} if getattr(args, "router_steps", None) else {}
        if getattr(args, "profile", None):
            from manimgpt.training.settings import load_profile

            overrides.update(load_profile(project, args.profile))
        for name, key in (("expert", "domain_expert"), ("epochs", "domain_epochs"), ("lr", "domain_learning_rate"),
                          ("rank", "rank"), ("alpha", "alpha")):
            if getattr(args, name, None) is not None:
                overrides[key] = getattr(args, name)
        if getattr(args, "layer", None) is not None:
            overrides["target_layers"] = [args.layer]
        result, code = run_experiment(project, kind, getattr(args, "precision", None),
                                      getattr(args, "offload_frozen", False), overrides,
                                      getattr(args, "streamed", False), getattr(args, "adapters", None),
                                      getattr(args, "control", None))
        _print(result)
        return code
    if args.command == "adapters" and args.action == "generate":
        if args.single:
            if args.adapters or args.control:
                raise ManimGPTError("--single replaces --adapters and --control")
            from manimgpt.evaluation.single_generation import run_single_generation
            from manimgpt.training.settings import load_profile

            overrides = load_profile(project, args.profile) if args.profile else {}
            budget = {key: value for key, value in (("context_tokens", args.context_tokens),
                                                    ("max_tokens", args.max_tokens)) if value is not None}
            result, code = run_single_generation(project, args.single, overrides, args.reuse, budget)
            _print(result)
            return code
        if not (args.adapters and args.control) or args.profile or args.context_tokens or args.max_tokens:
            raise ManimGPTError("Routing comparison needs --adapters and --control, without --profile or budget "
                                "overrides; use --single for those")
        from manimgpt.evaluation.adapter_generation import run_generation_comparison

        result, code = run_generation_comparison(project, args.adapters, args.control, args.reuse)
        _print(result)
        return code
    if args.command == "adapters":
        from manimgpt.training.gguf import run_gguf_check

        overrides = {key: value for key, value in (("server_base", args.base), ("base_outtype", args.base_outtype))
                     if value}
        from manimgpt.training.settings import load_profile

        training = load_profile(project, args.profile) if args.profile else {}
        result, code = run_gguf_check(project, args.adapters, overrides, training)
        _print(result)
        return code
    if args.command == "experts":
        from manimgpt.experts.registry import EXPERTS
        from manimgpt.routing.prompt_router import ARTIFACT_PATH, PromptRouter

        artifact = project / ARTIFACT_PATH
        if args.action == "list":
            _print({"experts": [{"id": key, "description": value, "adapter_status": "proposed"}
                                for key, value in EXPERTS.items()],
                    "prompt_router": {"artifact": str(artifact), "file_exists": artifact.is_file()}})
        else:
            artifact = (args.router or artifact).resolve()
            data = PromptRouter.load(artifact).route(args.prompt, args.top_k)
            _print({"router": str(artifact), **data})
        return 0
    if args.command == "dataset":
        from manimgpt.dataset.validate import run_dataset

        result, passed = run_dataset(project, args.action, getattr(args, "fixture_id", None))
        _print(result)
        return 0 if passed else 1
    if args.command == "benchmark" and args.action == "inspect":
        cases = args.cases or project / "benchmarks" / DEFAULT_SUITE
        suite, digest = read_suite(cases)
        _print({"name": suite["name"], "sha256": digest, "cases": len(suite["cases"]),
                "families": dict(Counter(case["family"] for case in suite["cases"]))})
        return 0
    if args.command == "models" and args.action == "list":
        default, models = registry(project)
        _print({"default": default, "models": [model.metadata(project) for model in models.values()]})
        return 0

    settings = Settings(**load_config(project, "inference"))
    policy = MemoryPolicy(**load_config(project, "memory"))
    if args.command == "doctor":
        report = diagnose(project, project / settings.backend, policy)
        output = args.output or project / "runs" / "hardware.json"
        write_json(output, report)
        _print(report)
        return 0 if report["sanity_allocation"]["passed"] and report["backend"]["available"] else 1

    default, models = registry(project)
    if args.command == "benchmark":
        if args.action == "compare-composed":
            from manimgpt.evaluation.composed_pilot import compare_composed

            run, summary = compare_composed(project, args.resume, args.reviews)
            _print({"report": str(run / "report.json"), "summary": summary})
            return 0
        if args.action == "compare-visual-generation":
            from manimgpt.evaluation.visual_efficiency import compare_visual_generation

            run = compare_visual_generation(project, args.model or default)
            _print({"report": str(run / "report.json")})
            return 0
        if args.action in {"render-visual-fixtures", "measure-layout-learning"}:
            from manimgpt.evaluation.visual_fixtures import measure_layout_learning, render_visual_fixtures

            test = measure_layout_learning if args.action == "measure-layout-learning" else render_visual_fixtures
            run, passed = test(project)
            _print({"report": str(run / "report.json"), "passed": passed})
            return 0 if passed else 1
        if args.action == "score-verified":
            from manimgpt.evaluation.verified_score import score_verified_run

            run = args.run.resolve()
            score = score_verified_run(run, project / "benchmarks" / "verified-scenes-v1.json")
            path = run / "verified-score.json"
            write_json(path, score)
            _print({"score": str(path), "paired": score["paired"],
                    "results": {name: {key: value for key, value in row.items() if key != "groups"}
                                                    for name, row in score["results"].items()}})
            return 0
        if args.action == "render-verified-fixtures":
            from manimgpt.evaluation.verified_fixtures import render_verified_fixtures

            run, passed = render_verified_fixtures(project)
            _print({"report": str(run / "report.json"), "passed": passed})
            return 0 if passed else 1
        names = list(dict.fromkeys(args.model or [default]))
        variants = list(dict.fromkeys(args.variant or ["improved"]))
        cases = args.cases or project / "benchmarks" / DEFAULT_SUITE
        overrides = {name: getattr(args, name) for name in ("context_tokens", "max_tokens")
                     if getattr(args, name) is not None}
        path, failed = benchmark(project, [models[name] for name in names], replace(settings, **overrides),
                                 policy, cases, variants, args.resume)
        artifact = path / "benchmark.json"
        result = {"benchmark": str(artifact), "completed": not failed}
        if failed:
            report = json.loads(artifact.read_bytes())
            result["errors"] = {entry["model"]: entry["error"] for entry in report["runs"] if "error" in entry}
        _print(result)
        return 1 if failed else 0

    if args.command == "generate":
        from manimgpt.studio import generate_scene

        if args.storyboard_approach and args.variant != "composed":
            raise ManimGPTError("Choose the Composed variant to override a storyboard approach.")
        data = generate_scene(project, args.prompt, args.model, args.variant, budget=args.budget,
                              storyboard_approach=args.storyboard_approach)
        data.pop("reply")
        passed = data["passed"]
        if args.output and passed:
            write_text(args.output, Path(data["checks"]["source_file"]).read_text(encoding="utf-8"))
        data["requested_output"] = str(args.output.resolve()) if args.output and passed else None
        _print(data)
        return 0 if passed else 1

    model = models[args.model or default]
    run = run_directory(project, "inference")
    messages = [{"role": "user", "content": args.prompt}]
    started = perf_counter()
    try:
        with load_backend(project, model, settings, policy, run) as backend:
            backend.report["messages"] = messages
            reply, timing = complete(backend, messages, "completion")
    except ManimGPTError as exc:
        raise ManimGPTError(f"{exc}\nRun directory: {run}") from exc
    data = {"session": str(run / "session.json"), "inference": timing, "wall_seconds": perf_counter() - started}
    write_text(run / "response.txt", reply)
    _print({**data, "response": reply})
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _dispatch(args)
    except (ManimGPTError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        message = f"Unknown model or missing configuration field: {exc}" if isinstance(exc, KeyError) else str(exc)
        print(f"manimgpt: {message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("manimgpt: interrupted", file=sys.stderr)
        return 130
