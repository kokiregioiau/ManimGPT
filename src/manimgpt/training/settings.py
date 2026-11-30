import math
from dataclasses import dataclass

from manimgpt.config import ManimGPTError

# Style control: one seeded training row from every expert, trained with the domain adapters' exact budget.
CONTROL_EXPERT = "mixed-control"
# Shared adapter: every training row from every expert.
SHARED_EXPERT = "shared"
# Row sets that span all experts; their held-out measurements cover every validation and test row.
ALL_EXPERT_ROW_SETS = (CONTROL_EXPERT, SHARED_EXPERT)

# Qwen2 linear projections that LoRA may target, by parent module.
ATTENTION_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")


def local_module(module: str) -> str:
    """Path of a target projection inside one decoder layer, e.g. ``self_attn.q_proj`` or ``mlp.down_proj``."""
    if module in ATTENTION_MODULES:
        return f"self_attn.{module}"
    if module in MLP_MODULES:
        return f"mlp.{module}"
    raise ManimGPTError(f"Unsupported LoRA target module {module}")


def module_path(layer: int, module: str) -> str:
    return f"model.layers.{layer}.{local_module(module)}"


def target_paths(settings) -> list[str]:
    return [module_path(layer, module) for layer in settings.target_layers for module in settings.target_modules]


def load_profile(project, name: str) -> dict:
    """Named overrides of configs/training.yaml, recorded in each report's configuration_overrides."""
    from manimgpt.config import load_config

    profiles = load_config(project, "training-profiles")
    if name not in profiles or not isinstance(profiles[name], dict):
        raise ManimGPTError(f"Unknown training profile {name}; choose from {sorted(profiles)}")
    known = set(TrainingSettings.__dataclass_fields__)
    unknown = set(profiles[name]) - known
    if unknown:
        raise ManimGPTError(f"Training profile {name} sets unknown fields {sorted(unknown)}")
    return dict(profiles[name])


@dataclass(frozen=True)
class TrainingSettings:
    backbone: str
    seed: int
    threads: int
    max_sequence_length: int
    rank: int
    alpha: int
    dropout: float
    target_layers: list[int]
    target_modules: list[str]
    learning_rate: float
    weight_decay: float
    wall_seconds_per_worker: int
    runtime_headroom_mib: int
    process_commit_limit_mib: int
    reference_width: int
    reference_pretrain_steps: int
    reference_expert_steps: int
    reference_router_steps: int
    reference_learning_rate: float
    reference_balance_weight: float
    domain_expert: str
    domain_max_sequence_length: int
    domain_epochs: int
    domain_learning_rate: float
    # Keep the epoch with the lowest validation loss instead of the last one. Validation then stops being held out.
    domain_select_epoch: bool = False

    def __post_init__(self):
        from manimgpt.experts.registry import EXPERTS

        if self.domain_expert not in EXPERTS and self.domain_expert not in ALL_EXPERT_ROW_SETS:
            raise ManimGPTError(f"domain_expert must be one of {sorted(EXPERTS)} or {list(ALL_EXPERT_ROW_SETS)}")
        if type(self.domain_select_epoch) is not bool:
            raise ManimGPTError("domain_select_epoch must be true or false")
        if (any(type(value) is not int or value <= 0 for value in (self.domain_max_sequence_length, self.domain_epochs))
                or not math.isfinite(self.domain_learning_rate) or self.domain_learning_rate <= 0):
            raise ManimGPTError("Domain sequence cap and epochs must be positive integers and its learning rate positive")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ManimGPTError("Training seed must be an unsigned 32-bit integer")
        integers = (self.threads, self.max_sequence_length, self.rank, self.alpha,
                    self.wall_seconds_per_worker, self.runtime_headroom_mib, self.process_commit_limit_mib, self.reference_width,
                    self.reference_pretrain_steps, self.reference_expert_steps, self.reference_router_steps)
        if any(type(value) is not int or value <= 0 for value in integers):
            raise ManimGPTError("Training budgets and dimensions must be positive integers")
        if self.max_sequence_length < 2 or self.reference_width % 4 or self.rank > self.reference_width:
            raise ManimGPTError("Invalid sequence budget, reference width, or adapter rank")
        if not 0 <= self.dropout < 1:
            raise ManimGPTError("Adapter dropout must fall in [0, 1)")
        if any(not math.isfinite(value) or value <= 0 for value in (self.learning_rate, self.reference_learning_rate)):
            raise ManimGPTError("Training learning rates must be positive and finite")
        if any(not math.isfinite(value) or value < 0 for value in (self.weight_decay, self.reference_balance_weight)):
            raise ManimGPTError("Weight decay and reference balance weight must be nonnegative and finite")
        if (not self.target_layers or len(set(self.target_layers)) != len(self.target_layers)
                or any(type(layer) is not int or layer < 0 for layer in self.target_layers)
                or not self.target_modules or len(set(self.target_modules)) != len(self.target_modules)
                or any(not name.isidentifier() for name in self.target_modules)):
            raise ManimGPTError("Specify distinct target layers and module names")
        for module in self.target_modules:
            local_module(module)
