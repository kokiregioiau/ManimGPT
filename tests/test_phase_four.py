import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.dataset.schema import load_corpus
from manimgpt.dataset.split import audit_splits
from manimgpt.hardware.monitor import MIB, MemoryPolicy
from manimgpt.training.assets import safetensors_header, tensor_inventory
from manimgpt.training.settings import TrainingSettings
from manimgpt.training.supervise import (StageWatch, assess, domain_rows, frozen_prefix_budget,
                                         minimum_training_bytes, stage_budget, streamed_budget, target_shapes)

PROJECT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None
SNAPSHOT = PROJECT / "models" / "coder-0.5b-training-ea3f2471cf1b"


def settings(**changes) -> TrainingSettings:
    return replace(TrainingSettings(**load_config(PROJECT, "training")), **changes)


def policy() -> MemoryPolicy:
    return MemoryPolicy(**load_config(PROJECT, "memory"))


class FeasibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset_project = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        corpus = load_corpus()
        dataset = cls.dataset_project / "datasets" / corpus.version
        dataset.mkdir(parents=True)
        files = {}
        for split, examples in audit_splits(corpus.examples).items():
            rows = [{"id": example.id, "construction": example.construction,
                     "instruction": example.instruction, "source": example.source} for example in examples]
            payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
            filename = f"{split}.jsonl"
            (dataset / filename).write_bytes(payload)
            files[split] = {"filename": filename, "sha256": sha256(payload).hexdigest(), "count": len(rows)}
        cls.manifest = dataset / "manifest.json"
        write_json(cls.manifest, {"dataset_version": corpus.version, "files": files})

    def write_header(self, folder, layout):
        path = Path(folder) / "inventory.safetensors"
        header = json.dumps(layout).encode("utf-8")
        size = max(entry["data_offsets"][1] for entry in layout.values())
        path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(size))
        return path

    def test_inventory_uses_tensor_shapes_and_separates_layers(self):
        layout = {
            "model.embed_tokens.weight": {"dtype": "BF16", "shape": [8, 4], "data_offsets": [0, 64]},
            "model.layers.0.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [64, 96]},
            "model.layers.1.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [96, 128]},
        }
        with tempfile.TemporaryDirectory() as folder:
            actual = tensor_inventory(self.write_header(folder, layout))
        self.assertEqual(actual["parameters"], 64)
        self.assertEqual(actual["stored_dtypes"], ["BF16"])
        self.assertEqual(actual["layer_parameters"], {0: 16, 1: 16})
        self.assertEqual(minimum_training_bytes(actual, "float32", 512, 512), 256 + 1024 * MIB)

    def test_frozen_prefix_budget_keeps_later_layers_for_backward(self):
        inventory = {"parameters": 100, "layer_parameters": {0: 17, 1: 20, 2: 25, 3: 23}}
        self.assertEqual(frozen_prefix_budget(inventory, [2]), (83, [0, 1]))
        with self.assertRaisesRegex(ManimGPTError, "Frozen-prefix"):
            frozen_prefix_budget(inventory, [0])

    def test_stage_budget_derives_weights_lora_and_reserve_from_header(self):
        layout = {
            "model.layers.1.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 128]},
            "model.layers.1.self_attn.v_proj.weight": {"dtype": "BF16", "shape": [2, 8], "data_offsets": [128, 160]},
        }
        config = {"vocab_size": 10, "hidden_size": 8, "intermediate_size": 16}
        chosen = settings(target_layers=[1], max_sequence_length=4, rank=2, runtime_headroom_mib=1)
        guard = policy()
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_header(folder, layout)
            inventory, header = tensor_inventory(path), safetensors_header(path)
        fp32 = stage_budget(inventory, header, config, "float32", chosen, guard)
        bf16 = stage_budget(inventory, header, config, "bfloat16", chosen, guard)
        self.assertEqual(fp32["weight_bytes"], 80 * 4)
        self.assertEqual(bf16["weight_bytes"], 80 * 2)
        self.assertEqual(fp32["lora_parameters"], 2 * (8 + 8) + 2 * (2 + 8))
        self.assertEqual(fp32["activation_estimate_bytes"], 3 * 4 * 10 * 4 + 4 * (16 * 8 + 3 * 16) * 4)
        load = fp32["stages"]["load_frozen_backbone"]
        self.assertEqual(load["process_bytes"], MIB + 320)
        self.assertEqual(load["required_available_bytes"], MIB + 320 + guard.minimum_available_mib * MIB)
        self.assertEqual(fp32["peak_required_available_bytes"],
                         fp32["stages"]["optimizer_step"]["required_available_bytes"])
        admission = assess(fp32)
        self.assertTrue(admission["admitted"] or admission["shortfall_bytes"] > 0)
        with self.assertRaisesRegex(ManimGPTError, "LoRA target"):
            target_shapes(header, settings(target_layers=[5]))

    def test_streamed_budget_keeps_only_target_blocks_and_stored_head_resident(self):
        def entry(shape, start):
            size = shape[0] * (shape[1] if len(shape) > 1 else 1) * 2
            return {"dtype": "BF16", "shape": shape, "data_offsets": [start, start + size]}, start + size

        layout, offset = {}, 0
        layout["model.embed_tokens.weight"], offset = entry([10, 8], offset)
        for layer in range(3):
            for module, shape in (("q_proj", [8, 8]), ("v_proj", [2, 8]), ("o_proj", [8, 8])):
                layout[f"model.layers.{layer}.self_attn.{module}.weight"], offset = entry(shape, offset)
        config = {"vocab_size": 10, "hidden_size": 8, "intermediate_size": 16}
        chosen = settings(target_layers=[2], max_sequence_length=4, rank=2, runtime_headroom_mib=1)
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_header(folder, layout)
            inventory, header = tensor_inventory(path), safetensors_header(path)
        fp32 = streamed_budget(inventory, header, config, "float32", chosen, policy())
        self.assertEqual(fp32["streamed_prefix_blocks"], [0, 1])
        self.assertEqual(fp32["resident_blocks"], [2])
        self.assertEqual(fp32["head_stored_bytes"], 10 * 8 * 2)
        self.assertEqual(fp32["resident_block_parameters"], 144)
        self.assertEqual(fp32["stages"]["stream_frozen_prefix"]["process_bytes"], MIB + 144 * (4 + 2) + 2 * 4 * 8 * 4)
        self.assertEqual(fp32["weight_bytes"], 160 + 144 * 4)
        self.assertEqual(fp32["peak_required_available_bytes"],
                         fp32["stages"]["fit_resident_tail"]["required_available_bytes"])
        with self.assertRaisesRegex(ManimGPTError, "frozen blocks"):
            streamed_budget(inventory, header, config, "float32", settings(target_layers=[0]), policy())

    def test_domain_rows_are_checksummed_construction_disjoint_and_expert_scoped(self):
        rows, provenance = domain_rows(self.dataset_project, "calculus")
        self.assertEqual({split: len(values) for split, values in rows.items()},
                         {"train": 8, "validation": 32, "test": 32})
        self.assertEqual({row["expert"] for row in rows["train"]}, {"calculus"})
        self.assertEqual(provenance["domain_validation_constructions"], ["secant-quadratic"])
        self.assertEqual(provenance["domain_test_constructions"], ["stationary-quartic"])
        seen = [{row["construction"] for row in values} for values in rows.values()]
        self.assertFalse(seen[0] & (seen[1] | seen[2]))
        manifest = json.loads(self.manifest.read_bytes())
        self.assertEqual(provenance["split_sha256"], {split: entry["sha256"]
                                                      for split, entry in manifest["files"].items()})
        with self.assertRaisesRegex(ManimGPTError, "domain_expert"):
            settings(domain_expert="topology")

    def test_mixed_control_draws_one_seeded_training_row_per_expert(self):
        from manimgpt.experts.registry import EXPERTS
        from manimgpt.training.settings import CONTROL_EXPERT

        rows, provenance = domain_rows(self.dataset_project, CONTROL_EXPERT, 42)
        again, _ = domain_rows(self.dataset_project, CONTROL_EXPERT, 42)
        other, _ = domain_rows(self.dataset_project, CONTROL_EXPERT, 7)
        self.assertEqual(sorted(row["expert"] for row in rows["train"]), sorted(EXPERTS))
        self.assertEqual([row["id"] for row in rows["train"]], [row["id"] for row in again["train"]])
        self.assertNotEqual([row["id"] for row in rows["train"]], [row["id"] for row in other["train"]])
        self.assertEqual(provenance["train_selection"], "one seeded training row per expert")
        self.assertEqual((len(rows["validation"]), len(rows["test"])), (32, 32))
        self.assertEqual(settings(domain_expert=CONTROL_EXPERT).domain_expert, CONTROL_EXPERT)

    def test_streamed_budget_counts_the_cached_prefix(self):
        layout = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [10, 8], "data_offsets": [0, 160]},
                  "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [8, 8],
                                                              "data_offsets": [160, 288]},
                  "model.layers.1.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [8, 8],
                                                              "data_offsets": [288, 416]},
                  "model.layers.1.self_attn.v_proj.weight": {"dtype": "BF16", "shape": [2, 8],
                                                              "data_offsets": [416, 448]}}
        config = {"vocab_size": 10, "hidden_size": 8, "intermediate_size": 16}
        chosen = settings(target_layers=[1], runtime_headroom_mib=1)
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_header(folder, layout)
            inventory, header = tensor_inventory(path), safetensors_header(path)
        plain = streamed_budget(inventory, header, config, "float32", chosen, policy(), 6)
        cached = streamed_budget(inventory, header, config, "float32", chosen, policy(), 6, 5)
        self.assertEqual(cached["cache_bound_bytes"], 5 * (6 * 8 * 4 + 6 * 6 * 4))
        self.assertEqual(cached["peak_required_available_bytes"] - plain["peak_required_available_bytes"],
                         cached["cache_bound_bytes"])

    def test_shared_rows_profile_and_epoch_selection_setting(self):
        from manimgpt.training.settings import SHARED_EXPERT, load_profile

        rows, provenance = domain_rows(self.dataset_project, SHARED_EXPERT, 42)
        self.assertEqual(len(rows["train"]), 64)
        self.assertEqual(len(provenance["train_constructions"]), 16)
        shared = settings(**load_profile(PROJECT, "shared"))
        self.assertEqual((shared.domain_expert, shared.domain_select_epoch, shared.domain_epochs), ("shared", True, 5))
        self.assertFalse(settings().domain_select_epoch)
        with self.assertRaisesRegex(ManimGPTError, "domain_select_epoch"):
            settings(domain_select_epoch="yes")

    def test_contrast_pairs_runs_and_refuses_unpaired_backbones(self):
        from manimgpt.training.contrast import contrast

        rows, data = domain_rows(self.dataset_project, "calculus", 42)
        held_out = rows["validation"] + rows["test"]

        def make_run(folder, name, expert, adapter_loss, backbone_shift=0.0):
            run = Path(folder) / name
            checkpoint = run / "adapter"
            checkpoint.mkdir(parents=True)
            per_row = {"backbone": {row["id"]: {"loss": 2.0 + backbone_shift, "correct": 5, "tokens": 10}
                                    for row in held_out},
                       "adapter": {row["id"]: {"loss": adapter_loss, "correct": 6, "tokens": 10} for row in held_out}}
            (checkpoint / "held-out-rows.json").write_text(json.dumps(per_row), encoding="utf-8")
            (run / "report.json").write_text(json.dumps(
                {"experiment": "domain", "status": "passed", "expert": expert,
                 "provenance": {"snapshot_hashes": {"model.safetensors": "abc"}},
                 "data": {"split_sha256": data["split_sha256"]},
                 "workers": [{"operation": "domain_fit",
                              "result": {"checkpoint": str(checkpoint / "adapter_model.safetensors")}}]}),
                encoding="utf-8")
            return run

        with tempfile.TemporaryDirectory() as folder:
            first = make_run(folder, "a", "shared", 1.0)
            second = make_run(folder, "b", "mixed-control", 1.5)
            result = contrast(self.dataset_project, first, second, "test", 42)
            self.assertEqual((result["rows"], result["constructions"]), (32, 8))
            self.assertAlmostEqual(result["paired_bootstrap"]["shared - mixed-control"]["mean_difference"], -0.5)
            self.assertAlmostEqual(result["summary"]["shared"]["loss"], 1.0)
            shifted = make_run(folder, "c", "mixed-control", 1.5, backbone_shift=0.01)
            with self.assertRaisesRegex(ManimGPTError, "not paired"):
                contrast(self.dataset_project, first, shifted, "test", 42)

    def test_module_paths_cover_attention_and_mlp_and_refuse_others(self):
        from manimgpt.training.settings import local_module, module_path, target_paths

        self.assertEqual(local_module("v_proj"), "self_attn.v_proj")
        self.assertEqual(module_path(23, "down_proj"), "model.layers.23.mlp.down_proj")
        self.assertEqual(target_paths(settings()), ["model.layers.23.self_attn.q_proj",
                                                    "model.layers.23.self_attn.v_proj"])
        with self.assertRaisesRegex(ManimGPTError, "Unsupported LoRA target"):
            settings(target_modules=["q_proj", "lm_head"])

    def test_wide_profile_loads_and_unknown_profiles_or_fields_are_refused(self):
        from manimgpt.training.settings import load_profile

        wide = load_profile(PROJECT, "wide")
        chosen = settings(**wide)
        self.assertEqual((chosen.rank, chosen.alpha, chosen.domain_epochs), (8, 16, 12))
        self.assertEqual(len(chosen.target_modules), 7)
        with self.assertRaisesRegex(ManimGPTError, "Unknown training profile"):
            load_profile(PROJECT, "enormous")
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "configs").mkdir()
            (Path(folder) / "configs" / "training-profiles.yaml").write_text("bad:\n  ranks: 3\n", encoding="utf-8")
            with self.assertRaisesRegex(ManimGPTError, "unknown fields"):
                load_profile(Path(folder), "bad")

    def test_budget_reads_mlp_target_shapes_from_the_header(self):
        layout = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [10, 8], "data_offsets": [0, 160]},
                  "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [8, 8],
                                                              "data_offsets": [160, 288]},
                  "model.layers.1.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [8, 8],
                                                              "data_offsets": [288, 416]},
                  "model.layers.1.mlp.down_proj.weight": {"dtype": "BF16", "shape": [8, 16],
                                                           "data_offsets": [416, 672]}}
        config = {"vocab_size": 10, "hidden_size": 8, "intermediate_size": 16}
        chosen = settings(target_layers=[1], target_modules=["q_proj", "down_proj"], rank=2, runtime_headroom_mib=1)
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_header(folder, layout)
            inventory, header = tensor_inventory(path), safetensors_header(path)
        budget = streamed_budget(inventory, header, config, "float32", chosen, policy(), 6)
        self.assertEqual(budget["lora_target_shapes"], {"model.layers.1.self_attn.q_proj": [8, 8],
                                                        "model.layers.1.mlp.down_proj": [8, 16]})
        self.assertEqual(budget["lora_parameters"], 2 * (8 + 8) + 2 * (8 + 16))

    def test_assess_reports_the_first_blocked_stage_and_shortfall(self):
        budget = {"peak_required_available_bytes": 2**60,
                  "stages": {"import_dependencies": {"required_available_bytes": 1},
                             "load_frozen_backbone": {"required_available_bytes": 2**60}}}
        admission = assess(budget)
        self.assertFalse(admission["admitted"])
        self.assertEqual(admission["first_blocked_stage"], "load_frozen_backbone")
        self.assertEqual(admission["stage_shortfall_bytes"]["import_dependencies"], 0)
        self.assertEqual(admission["shortfall_bytes"], 2**60 - admission["available_physical_bytes"])

    def test_stage_watch_attributes_samples_and_completed_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            events = Path(folder) / "stages.jsonl"
            events.write_text(json.dumps({"stage": "load", "event": "start"}) + "\n" +
                              json.dumps({"stage": "load", "event": "end"}) + "\n" +
                              json.dumps({"stage": "step", "event": "start"}) + "\n" +
                              json.dumps({"stage": "step", "event": "failed", "error": "boom"}) + "\n",
                              encoding="utf-8")
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"])
            watch = StageWatch(child, policy(), events)
            try:
                watch.begin(30)
                watch.end()
            finally:
                watch.close()
                child.kill()
                child.wait()
        self.assertEqual(watch.completed, ["load"])
        self.assertEqual(watch.failure, {"stage": "step", "error": "boom"})
        self.assertIn("step", watch.by_stage)
        self.assertGreater(watch.by_stage["step"]["peak_child_working_set_bytes"], 0)


class AdapterComparisonTests(unittest.TestCase):
    class Router:
        def predict(self, prompt):
            scores = {"algebra": 0.5, "geometry": 0.3, "calculus": 0.2}
            return scores, 1

    def test_routing_policies_restrict_or_abstain(self):
        from manimgpt.training.adapter_routing import condition_names, route

        available = ["calculus", "geometry"]
        router = self.Router()
        prompt = "Plot the secant line of a quadratic"
        self.assertEqual(route("backbone", prompt, "calculus", router, available), {})
        self.assertEqual(route("prompt-learned-top1", prompt, "calculus", router, available), {"geometry": 1.0})
        top2 = route("prompt-learned-top2", prompt, "calculus", router, available)
        self.assertAlmostEqual(top2["geometry"], 0.6)
        self.assertAlmostEqual(top2["calculus"], 0.4)
        self.assertEqual(route("prompt-learned-top1-abstain", prompt, "calculus", router, available), {})
        self.assertEqual(route("prompt-rules-top1", prompt, "calculus", router, available), {"calculus": 1.0})
        self.assertEqual(route("prompt-rules-top2", prompt, "calculus", router, available),
                         {"calculus": 0.5, "geometry": 0.5})
        self.assertEqual(route("oracle-top1-abstain", prompt, "algebra", router, available), {})
        self.assertEqual(route("fixed-equal-mix", prompt, "algebra", router, available),
                         {"calculus": 0.5, "geometry": 0.5})
        self.assertIn("only-geometry", condition_names(available))

    def test_paired_bootstrap_resamples_constructions_deterministically(self):
        from manimgpt.training.adapter_routing import paired_bootstrap

        constructions = {"a1": "a", "a2": "a", "b1": "b", "c1": "c"}
        reference = {row: {"loss": 2.0, "tokens": 10} for row in constructions}
        candidate = {"a1": {"loss": 1.0, "tokens": 10}, "a2": {"loss": 1.0, "tokens": 30},
                     "b1": {"loss": 1.5, "tokens": 10}, "c1": {"loss": 2.5, "tokens": 10}}
        first = paired_bootstrap(candidate, reference, constructions, 42, 500)
        self.assertEqual(first, paired_bootstrap(candidate, reference, constructions, 42, 500))
        self.assertEqual(first["constructions"], 3)
        self.assertAlmostEqual(first["mean_difference"], (-1.0 - 0.5 + 0.5) / 3)
        self.assertEqual(first["constructions_lower"], 2)
        self.assertEqual(first["per_construction"], {"a": -1.0, "b": -0.5, "c": 0.5})
        self.assertLessEqual(first["interval_95"][0], first["mean_difference"])
        self.assertGreaterEqual(first["interval_95"][1], first["mean_difference"])

    def test_adapter_provenance_refuses_mismatched_backbones_and_shared_training_rows(self):
        from hashlib import sha256

        from manimgpt.models.registry import registry
        from manimgpt.training.supervise import adapter_provenance

        model = registry(PROJECT)[1]["coder-0.5b-training"]
        chosen = settings()
        targets = [f"model.layers.23.self_attn.{module}" for module in ("q_proj", "v_proj")]

        def make_run(folder, name, expert, constructions, revision=model.revision):
            run = Path(folder) / name
            checkpoint = run / "adapter-float32"
            checkpoint.mkdir(parents=True)
            weights = checkpoint / "adapter_model.safetensors"
            weights.write_bytes(name.encode())
            (checkpoint / "adapter_config.json").write_text(json.dumps(
                {"base_model_name_or_path": model.repo, "revision": revision, "r": chosen.rank,
                 "lora_alpha": chosen.alpha, "target_modules": targets}), encoding="utf-8")
            (run / "report.json").write_text(json.dumps(
                {"experiment": "domain", "status": "passed", "expert": expert, "precision": "float32",
                 "provenance": {"snapshot_hashes": {"model.safetensors": "abc"}},
                 "data": {"split_sha256": {"train": "t"}, "train_constructions": constructions},
                 "workers": [{"operation": "domain_fit", "result": {
                     "checkpoint": str(weights), "checkpoint_sha256": sha256(name.encode()).hexdigest()}}]}),
                encoding="utf-8")
            return run

        hashes = {"model.safetensors": "abc"}
        with tempfile.TemporaryDirectory() as folder:
            first = make_run(folder, "one", "calculus", ["derivative-cubic"])
            second = make_run(folder, "two", "geometry", ["trapezoid-area"])
            accepted = adapter_provenance([first, second], model, hashes, chosen)
            self.assertEqual([adapter["expert"] for adapter in accepted], ["calculus", "geometry"])
            other = make_run(folder, "three", "algebra", ["place-value"], revision="0" * 40)
            with self.assertRaisesRegex(ManimGPTError, "different backbone"):
                adapter_provenance([first, other], model, hashes, chosen)
            overlap = make_run(folder, "four", "latex", ["derivative-cubic"])
            with self.assertRaisesRegex(ManimGPTError, "disjoint"):
                adapter_provenance([first, overlap], model, hashes, chosen)
            with self.assertRaisesRegex(ManimGPTError, "different backbone files"):
                adapter_provenance([first], model, {"model.safetensors": "changed"}, chosen)


class GGUFCheckTests(unittest.TestCase):
    def test_converter_pinning_detects_hash_tree_and_planted_module_changes(self):
        import zipfile
        from dataclasses import replace as replace_settings
        from hashlib import sha256

        from manimgpt.models.loader import Settings
        from manimgpt.training.gguf import verify_converter

        server = Settings(**load_config(PROJECT, "inference"))
        server = replace_settings(server, backend=str((PROJECT / server.backend).resolve()))
        if not Path(server.backend).is_file():
            self.skipTest("llama-server is not installed")
        commit = load_config(PROJECT, "gguf")["converter_commit"]
        files = {"convert_hf_to_gguf.py": b"print('hf')\n", "convert_lora_to_gguf.py": b"print('lora')\n",
                 "conversion/base.py": b"X = 1\n", "gguf-py/gguf/__init__.py": b"Y = 2\n"}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                for name, data in files.items():
                    bundle.writestr(f"llama.cpp-test/{name}", data)
                bundle.comment = commit.encode()
            for name, data in files.items():
                (root / "tree" / name).parent.mkdir(parents=True, exist_ok=True)
                (root / "tree" / name).write_bytes(data)
            config = {"converter_archive": "source.zip", "converter_root": "tree", "converter_commit": commit,
                      "converter_archive_sha256": sha256(archive.read_bytes()).hexdigest()}
            self.assertEqual(verify_converter(root, config, server)["files_compared"], 4)
            with self.assertRaisesRegex(ManimGPTError, "pinned SHA-256"):
                verify_converter(root, config | {"converter_archive_sha256": "0" * 64}, server)
            (root / "tree" / "conversion" / "planted.py").write_text("import os\n", encoding="utf-8")
            with self.assertRaisesRegex(ManimGPTError, "Unexpected Python file"):
                verify_converter(root, config, server)
            (root / "tree" / "conversion" / "planted.py").unlink()
            (root / "tree" / "conversion" / "base.py").write_bytes(b"X = 2\n")
            with self.assertRaisesRegex(ManimGPTError, "differs from the archive"):
                verify_converter(root, config, server)

    def test_converted_gguf_is_rechecked_before_serving(self):
        from hashlib import sha256

        from manimgpt.training.gguf import ConvertedGGUF

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.gguf"
            path.write_bytes(b"GGUF data")
            model = ConvertedGGUF("test", path, sha256(b"GGUF data").hexdigest(), 9)
            self.assertEqual(model.verify(PROJECT), path)
            path.write_bytes(b"GGUF dat4")
            with self.assertRaisesRegex(ManimGPTError, "changed after conversion"):
                model.verify(PROJECT)

    def test_logprob_comparison_requires_matching_adapter_deltas(self):
        from manimgpt.training.gguf import compare_logprobs

        config = load_config(PROJECT, "gguf")
        reference = {"row": {"positions": [3, 7], "conditions": {
            "0,0": {"top_ids": [[1, 2, 3], [4, 5, 6]], "top_logprobs": [[-0.1, -2.0, -3.0], [-0.2, -1.5, -4.0]]},
            "1,0": {"top_ids": [[1, 2, 3], [4, 5, 6]], "top_logprobs": [[-0.3, -1.6, -3.4], [-0.5, -1.0, -4.2]]}}}}

        def served(scale):
            base = [[(1, -0.1), (2, -2.0), (3, -3.0)], [(4, -0.2), (5, -1.5), (6, -4.0)]]
            moved = [[(token, value + scale * (dict(zip(ids, new))[token] - dict(zip(ids, old))[token]))
                      for token, value in row]
                     for row, ids, new, old in zip(base, reference["row"]["conditions"]["1,0"]["top_ids"],
                                                   reference["row"]["conditions"]["1,0"]["top_logprobs"],
                                                   reference["row"]["conditions"]["0,0"]["top_logprobs"])]
            return {"row": {"0,0": base, "1,0": moved}}

        good = compare_logprobs(reference["row"] and reference, served(1.0), ["0,0", "1,0"], config)
        self.assertTrue(good["passed"])
        self.assertAlmostEqual(good["conditions"]["1,0"]["delta_vs_zero_scale"]["slope_through_origin"], 1.0)
        unapplied = compare_logprobs(reference, served(0.0), ["0,0", "1,0"], config)
        self.assertFalse(unapplied["passed"])
        self.assertFalse(unapplied["checks"]["1,0 slope"])


class GenerationScoringTests(unittest.TestCase):
    REFERENCE = ("from manim import *\n\n\nclass Fixture(Scene):\n    def construct(self):\n"
                 "        dot = Dot()\n        self.play(FadeIn(dot))\n")

    def score(self, source, finish="eos"):
        from manimgpt.evaluation.adapter_generation import static_metrics
        from manimgpt.manim.syntax_check import inspect_source

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "generated.py"
            path.write_text(source, encoding="utf-8")
            checks = {**inspect_source(source), "source_file": str(path)}
            return static_metrics(checks, self.REFERENCE, {"finish_reason": finish, "context_truncated": False})

    def test_identical_source_scores_perfectly(self):
        result = self.score(self.REFERENCE)
        self.assertTrue(result["static_pass"] and result["manim_import"] and result["scene_class"])
        self.assertEqual((result["similarity"], result["api_jaccard"]), (1.0, 1.0))
        self.assertFalse(result["token_limit"])

    def test_broken_or_truncated_source_is_scored_without_execution(self):
        broken = self.score("from manim import *\nclass Fixture(Scene:\n", finish="limit")
        self.assertFalse(broken["static_pass"] or broken["syntax_valid"])
        self.assertTrue(broken["token_limit"])
        self.assertEqual(broken["api_jaccard"], 0.0)
        partial = self.score(self.REFERENCE.replace("FadeIn", "Create"))
        self.assertTrue(partial["static_pass"])
        self.assertAlmostEqual(partial["api_jaccard"], 2 / 4)
        self.assertLess(partial["similarity"], 1.0)

    def test_interrupted_generations_are_reused_only_under_the_same_manifest(self):
        from hashlib import sha256

        from manimgpt.evaluation.adapter_generation import _generate

        row = {"id": "row-1", "prompt": "Draw a dot"}
        with tempfile.TemporaryDirectory() as folder:
            previous, current = Path(folder) / "old", Path(folder) / "new"
            (previous / "generations").mkdir(parents=True)
            current.mkdir()
            reply = ("```python\n" + self.REFERENCE + "```\n").replace("\n", "\r\n")
            raw = previous / "generations" / "row-1--1_0.raw.txt"
            raw.write_bytes(reply.encode("utf-8"))
            (previous / "generations" / "row-1--1_0.json").write_text(json.dumps({
                "manifest_sha256": "m1", "reply_sha256": sha256(reply.encode()).hexdigest(),
                "timing": {"finish_reason": "eos", "context_truncated": False}}), encoding="utf-8")
            reused = _generate(None, row, (1.0, 0.0), current, "row-1--1_0", "m1", previous)
            self.assertEqual(reused["reply"], reply)
            self.assertTrue(reused["checks"]["syntax_valid"])
            self.assertEqual(reused["reused_from"], str(previous))
            self.assertTrue((current / "row-1--1_0.json").is_file())
            with self.assertRaisesRegex(ManimGPTError, "manifest"):
                _generate(None, row, (1.0, 0.0), current, "row-1--1_0", "m2", previous)
            raw.write_bytes((reply + "#").encode("utf-8"))
            with self.assertRaisesRegex(ManimGPTError, "manifest"):
                _generate(None, row, (1.0, 0.0), current, "row-1--1_0", "m1", previous)

    def test_keep_awake_is_released(self):
        from manimgpt.hardware.power import keep_awake

        with keep_awake() as granted:
            self.assertIn(granted, (True, False))


GGUF_SOURCE = PROJECT / ".runtime" / "llama-source-b12436" / "llama.cpp-b12436"


@unittest.skipUnless(HAS_TORCH and (GGUF_SOURCE / "gguf-py").is_dir(), "requires PyTorch and the pinned gguf-py")
class DeploymentProvenanceTests(unittest.TestCase):
    def test_rescaled_norms_make_a_base_incompatible_with_the_adapters(self):
        import torch
        from safetensors.torch import save_file

        from manimgpt.training.gguf_worker import _deployment_provenance, _gguf

        gguf = _gguf(GGUF_SOURCE)
        norm = torch.tensor([1.0, 2.0, 0.5, 3.0], dtype=torch.bfloat16)
        bias = torch.tensor([0.25, -1.0], dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "snapshot"
            snapshot.mkdir()
            save_file({"model.layers.0.input_layernorm.weight": norm,
                       "model.layers.0.self_attn.q_proj.bias": bias}, snapshot / "model.safetensors")
            names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2, 1)

            def write(name, scale):
                path = Path(folder) / name
                writer = gguf.GGUFWriter(str(path), "qwen2")
                writer.add_tensor("blk.0.attn_norm.weight", (norm.float() * scale).numpy())
                writer.add_tensor("blk.0.attn_q.bias", bias.float().numpy())
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                return str(path)

            same = _deployment_provenance(gguf, names, {"deployment_gguf": write("same.gguf", 1.0),
                                                        "snapshot": str(snapshot)})
            awq = _deployment_provenance(gguf, names, {"deployment_gguf": write("awq.gguf", 2.0),
                                                       "snapshot": str(snapshot)})
        self.assertTrue(same["matches_training_checkpoint"])
        self.assertEqual((same["identical"], same["different"]), (2, 0))
        self.assertFalse(awq["matches_training_checkpoint"])
        self.assertEqual((awq["identical"], awq["different"]), (1, 1))
        self.assertAlmostEqual(awq["examples"][0]["median_ratio"], 2.0)

    def test_converted_f16_base_must_be_the_converter_rounding_of_the_training_weights(self):
        import contextlib

        import torch
        from safetensors.torch import save_file

        from manimgpt.training.gguf_worker import _verify_base, _gguf

        gguf = _gguf(GGUF_SOURCE)
        weight = torch.tensor([[1e-6, 0.125, -3.5], [2.0, -1e-5, 7.25]], dtype=torch.bfloat16)
        norm = torch.tensor([1.0, 0.5, 2.0], dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "snapshot"
            snapshot.mkdir()
            save_file({"model.layers.0.self_attn.q_proj.weight": weight,
                       "model.layers.0.input_layernorm.weight": norm}, snapshot / "model.safetensors")
            names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2, 1)

            def write(name, tamper):
                path = Path(folder) / name
                values = weight.float().numpy().astype("float16")
                if tamper:
                    values[1, 2] = values[1, 2] + 1
                writer = gguf.GGUFWriter(str(path), "qwen2")
                writer.add_block_count(1)
                writer.add_tensor("blk.0.attn_q.weight", values)
                writer.add_tensor("blk.0.attn_norm.weight", norm.float().numpy())
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                return {"base_gguf": str(path), "snapshot": str(snapshot)}

            def stage(*_args):
                return contextlib.nullcontext()

            result = _verify_base(gguf, names, 1, write("good.gguf", False), stage)
            self.assertEqual((result["matched"], result["exact_bf16_to_f32_upcasts"]), (2, 1))
            self.assertEqual(result["exact_converter_f16_roundings"]["tensors"], 1)
            self.assertGreater(result["exact_converter_f16_roundings"]["changed_values"], 0)
            with self.assertRaisesRegex(ManimGPTError, "F16 rounding"):
                _verify_base(gguf, names, 1, write("bad.gguf", True), stage)


@unittest.skipUnless(HAS_TORCH, "requires the experiments/cpu PyTorch environment")
class SparseRoutingTests(unittest.TestCase):
    def setUp(self):
        import torch

        from manimgpt.routing.sparse_router import LowRankDelta

        torch.manual_seed(0)
        self.torch = torch
        self.experts = [LowRankDelta(6, 2, 4, 0.0) for _ in range(3)]
        for expert in self.experts:
            torch.nn.init.normal_(expert.b.weight, std=0.3)
            expert.requires_grad_(False)
        self.hidden = torch.randn(7, 6)

    def test_top1_forward_weight_is_one_and_router_gets_log_probability_gradient(self):
        from manimgpt.routing.sparse_router import dispatch, topk_routes

        torch = self.torch
        router = torch.nn.Linear(6, 3, bias=False)
        indices, weights, probabilities = topk_routes(router(self.hidden), 1)
        self.assertTrue(torch.equal(weights.detach(), torch.ones(7, 1)))
        dispatch(self.hidden, self.experts, indices, weights).square().sum().backward()
        self.assertTrue(torch.isfinite(router.weight.grad).all())
        self.assertGreater(float(router.weight.grad.norm()), 0.0)

    def test_top2_weights_renormalize_and_match_dense_masked_reference(self):
        from manimgpt.routing.sparse_router import dense_masked_reference, dispatch, topk_routes

        torch = self.torch
        scores = torch.randn(7, 3, requires_grad=True)
        indices, weights, _ = topk_routes(scores, 2)
        torch.testing.assert_close(weights.sum(-1), torch.ones(7))
        trace = {}
        sparse = dispatch(self.hidden, self.experts, indices, weights, trace)
        dense = dense_masked_reference(self.hidden, self.experts, indices, weights)
        torch.testing.assert_close(sparse, dense, atol=1e-6, rtol=1e-6)
        self.assertEqual(sum(entry["rows"] for entry in trace.values()), 7 * 2)
        sparse.square().mean().backward()
        self.assertGreater(float(scores.grad.norm()), 0.0)

    def test_unselected_experts_are_not_called(self):
        from manimgpt.routing.sparse_router import dispatch

        torch = self.torch
        calls = [0, 0, 0]
        handles = [expert.register_forward_hook(lambda *_args, i=i: calls.__setitem__(i, calls[i] + 1))
                   for i, expert in enumerate(self.experts)]
        try:
            indices = torch.tensor([[2]] * 7)
            dispatch(self.hidden, self.experts, indices, torch.ones(7, 1))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, [0, 0, 1])

    def test_load_balance_is_one_for_uniform_routing(self):
        from manimgpt.routing.sparse_router import load_balance

        torch = self.torch
        probabilities = torch.full((6, 3), 1 / 3)
        indices = torch.tensor([[0], [1], [2], [0], [1], [2]])
        self.assertAlmostEqual(float(load_balance(probabilities, indices)), 1.0, places=6)

    def test_synthetic_splits_are_seeded_disjoint_and_mixed(self):
        from manimgpt.training.reference import SPLIT_SIZES, make_dataset

        first, digest = make_dataset(42)
        _, again = make_dataset(42)
        self.assertEqual(digest, again)
        rows = {name: {tuple(row) for row in split[0].tolist()} for name, split in first.items()}
        self.assertEqual(sum(map(len, rows.values())), sum(SPLIT_SIZES.values()))
        self.assertEqual(len(set().union(*rows.values())), sum(SPLIT_SIZES.values()))
        domains = first["test"][3]
        self.assertTrue(bool((domains != domains[:, :1]).any(1).any()))


@unittest.skipUnless(HAS_TORCH, "requires the experiments/cpu PyTorch environment")
class StreamedFitTests(unittest.TestCase):
    def test_chunked_cross_entropy_matches_full_logits(self):
        import torch
        from torch.nn import functional as F

        from manimgpt.training.streamed import ChunkedTiedCrossEntropy, chunked_logit_stats

        torch.manual_seed(1)
        weight = torch.randn(1003, 16).to(torch.bfloat16)
        hidden = torch.randn(7, 16, requires_grad=True)
        targets = torch.randint(0, 1003, (7,))
        loss = ChunkedTiedCrossEntropy.apply(hidden, weight, targets, torch.float32, 128)
        loss.backward()
        streamed_grad = hidden.grad.clone()
        hidden.grad = None
        logits = hidden @ weight.float().T
        reference = F.cross_entropy(logits, targets)
        reference.backward()
        self.assertAlmostEqual(float(loss.detach()), float(reference.detach()), places=5)
        torch.testing.assert_close(streamed_grad, hidden.grad, atol=1e-5, rtol=1e-5)
        planted = logits.detach().argmax(1)
        value, correct, last = chunked_logit_stats(hidden.detach(), weight, planted, torch.float32, 128)
        self.assertEqual(correct, 7)
        torch.testing.assert_close(last, logits.detach()[-1])

    def test_budget_and_worker_use_the_same_vocabulary_chunk(self):
        from manimgpt.training import streamed, supervise

        self.assertEqual(streamed.VOCAB_CHUNK, supervise.VOCAB_CHUNK)

    def test_offset_reader_matches_safetensors(self):
        import torch
        from safetensors.torch import save_file

        from manimgpt.training.streamed import SafetensorsReader

        tensors = {"model.embed_tokens.weight": torch.randn(6, 4).to(torch.bfloat16),
                   "model.layers.0.mlp.weight": torch.randn(3, 4)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            save_file(tensors, path)
            reader = SafetensorsReader(path)
            self.assertTrue(torch.equal(reader.tensor("model.layers.0.mlp.weight"), tensors["model.layers.0.mlp.weight"]))
            self.assertTrue(torch.equal(reader.rows("model.embed_tokens.weight", [4, 1]),
                                        tensors["model.embed_tokens.weight"][[4, 1]]))
            self.assertEqual(set(reader.block(0)), {"mlp.weight"})

    def test_streamed_forward_matches_full_qwen2_loss(self):
        import contextlib

        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from manimgpt.training.streamed import ChunkedTiedCrossEntropy, StreamedQwen2

        torch.manual_seed(3)
        config = Qwen2Config(vocab_size=97, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                             tie_word_embeddings=True)
        full = Qwen2ForCausalLM(config).eval()
        ids = torch.randint(0, 97, (1, 11))
        positions = torch.arange(4, 10)
        with tempfile.TemporaryDirectory() as folder:
            full.save_pretrained(folder, safe_serialization=True)
            reference = Qwen2ForCausalLM.from_pretrained(folder, attn_implementation="eager").eval()
            with torch.no_grad():
                logits = reference(input_ids=ids, logits_to_keep=positions, use_cache=False).logits.float()
            expected = torch.nn.functional.cross_entropy(logits[0], ids[0, positions + 1])
            streamed = StreamedQwen2(Path(folder), "float32", settings(target_layers=[2]))
            hidden, info = streamed.stream_prefix({"x": ids}, lambda *_args: contextlib.nullcontext())
            layers, norm, head = streamed.build_tail()
            with torch.no_grad():
                final = streamed.tail_hidden(layers, norm, hidden["x"])
                loss = ChunkedTiedCrossEntropy.apply(final[0, positions], head, ids[0, positions + 1],
                                                     torch.float32, 32)
        self.assertEqual(info["streamed_blocks"], 2)
        self.assertAlmostEqual(float(loss), float(expected), places=5)


@unittest.skipUnless(HAS_TORCH and (SNAPSHOT / "tokenizer.json").is_file(), "requires the pinned tokenizer")
class FixtureEncodingTests(unittest.TestCase):
    def test_prompt_is_prefix_and_only_assistant_tokens_are_supervised(self):
        import yaml
        from transformers import AutoTokenizer

        from manimgpt.training.cpu_feasibility import encode_fixture

        tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
        fixtures = yaml.safe_load((PROJECT / "src/manimgpt/training/gate_fixtures.yaml").read_text(encoding="utf-8"))
        for key in ("train", "validation"):
            ids, positions, targets = encode_fixture(tokenizer, fixtures[key], 128)
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": fixtures[key]["prompt"]}],
                                                   tokenize=True, add_generation_prompt=True)
            self.assertEqual(ids[0, :len(prompt)].tolist(), prompt)
            self.assertEqual(int(positions[0]), len(prompt) - 1)
            self.assertGreater(targets.numel(), 0)
            self.assertEqual(targets[0].tolist(), ids[0, len(prompt):].tolist())
        with self.assertRaisesRegex(ManimGPTError, "limit"):
            encode_fixture(tokenizer, fixtures["train"], 16)


if __name__ == "__main__":
    unittest.main()
