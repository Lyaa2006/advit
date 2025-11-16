from dataclasses import dataclass
from typing import List, Literal, Optional
import yaml
from ...util.hparams import HyperParams


@dataclass
class MMAdvEditHyperParams(HyperParams):
    # Method - 必须参数（无默认值）
    alg_name: str
    
    # Model - 必须参数（无默认值）
    model_name: str
    device: int
    
    # LoRA Configuration - 必须参数（无默认值）
    lf_rank: int
    le_rank: int
    alpha: float
    
    # Layer Selection - 必须参数（无默认值）
    layers: List[int]
    rewrite_module_tmp: str
    layer_module_tmp: str
    
    # HyperNetwork Configuration - 必须参数（无默认值）
    ctx_dim: int
    
    # Training Configuration - 必须参数（无默认值）
    lr_lf: float
    lr_le: float
    lambda_loc: float
    lambda_kl: float
    lambda_spec: float
    lambda_orth: float
    
    # Training Loop - 必须参数（无默认值）
    epochs: int
    bs_forget: int
    bs_edit: int
    edit_per_forget: int
    
    # Other Parameters - 必须参数（无默认值）
    mom2_dataset: str
    mom2_n_samples: int
    mom2_dtype: str
    
    # ========== 有默认值的参数必须放在后面 ==========
    
    # HyperNetwork Configuration - 可选参数
    hidden_dim: int = 256
    
    # Default values for other parameters
    max_length: int = 40
    batch_size: int = 1
    model_parallel: bool = False
    lora_dropout: float = 0.0
    layer_selection: Literal["all", "random", "targeted"] = "targeted"
    fact_token: Literal["last", "subject_first", "subject_last", "subject_first_after_last"] = "last"
    v_num_grad_steps: int = 50
    v_lr: float = 5e-3
    v_loss_layer: int = -1
    v_weight_decay: float = 0.0
    clamp_norm_factor: float = 1.0
    kl_factor: float = 1.0
    mom2_adjustment: bool = False
    mom2_update_weight: float = 0.5
    nullspace_threshold: float = 1e-3
    L2: float = 1e-4
    
    # Module templates (with defaults)
    mlp_module_tmp: str = "transformer.h.{}.mlp"
    attn_module_tmp: str = "transformer.h.{}.attn"
    ln_f_module: str = "transformer.ln_f"
    lm_head_module: str = "lm_head"
    
    # Directories
    stats_dir: str = "stats"
    P_loc: str = "downloads/pca"

    @classmethod
    def from_hparams(cls, hparams_name_or_path: str):
        if '.yaml' not in hparams_name_or_path:
            hparams_name_or_path = hparams_name_or_path + '.yaml'

        with open(hparams_name_or_path, "r") as stream:
            config = yaml.safe_load(stream)
            config = super().construct_float_from_scientific_notation(config)

        assert (config and config['alg_name'] == 'MMADVEDIT') or print(
            f'MMAdvEditHyperParams can not load from {hparams_name_or_path}, '
            f'alg_name is {config["alg_name"]} ')
        return cls(**config)