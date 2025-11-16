import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ...util import nethook
from ...util.globals import *
from .mm_advedit_hparams import MMAdvEditHyperParams
from .mm_advedit_demo import AdvEditor, MEMITLocator, AdvEditConfig, BatchItem


def apply_MMAdvEdit_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MMAdvEditHyperParams,
    copy=False,
    return_orig_weights=False,
    keep_original_weight=False,
    **kwargs
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    """
    Applies MM-AdvEdit method to the model.
    Returns a model with the desired changes.
    """
    
    # Create weights copy if needed
    weights_copy = {}
    if copy:
        model = deepcopy(model)
    
    # Convert requests to BatchItem format
    batch_items = convert_requests_to_batch_items(requests)
    
    # Initialize editor
    editor = initialize_editor(model, tok, hparams)
    
    # Execute editing
    edited_model = execute_MMAdvEdit(
        editor, 
        model, 
        batch_items, 
        hparams
    )
    
    # Store original weights if requested
    if return_orig_weights:
        # Store relevant weights that were changed
        for layer in hparams.layers:
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            weights_copy[weight_name] = nethook.get_parameter(model, weight_name).detach().clone()
    
    print("MM-AdvEdit successfully applied to model")
    
    return edited_model, weights_copy


def execute_MMAdvEdit(
    editor: AdvEditor,
    model: AutoModelForCausalLM,
    batch_items: List[BatchItem],
    hparams: MMAdvEditHyperParams,
) -> AutoModelForCausalLM:
    """
    Executes the MM-AdvEdit training procedure
    """
    
    # Train using the multi-edit procedure
    editor.train_multiedit(
        items=batch_items,
        epochs=hparams.epochs,
        bs_forget=hparams.bs_forget,
        bs_edit=hparams.bs_edit,
        edit_per_forget=hparams.edit_per_forget,
        shuffle=True
    )
    
    return model


def initialize_editor(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    hparams: MMAdvEditHyperParams,
) -> AdvEditor:
    """
    Initialize the AdvEditor with given hyperparameters
    """
    
    # Create locator
    locator = MEMITLocator.from_layer_ids(
        hparams.layers,
        hparams.rewrite_module_tmp
    )
    
    # Create AdvEdit config
    adv_config = AdvEditConfig(
        lf_rank=hparams.lf_rank,
        le_rank=hparams.le_rank,
        alpha=hparams.alpha,
        ctx_dim=hparams.ctx_dim,
        lr_lf=hparams.lr_lf,
        lr_le=hparams.lr_le,
        lambda_loc=hparams.lambda_loc,
        lambda_kl=hparams.lambda_kl,
        lambda_spec=hparams.lambda_spec,
        lambda_orth=hparams.lambda_orth,
        device=f"cuda:{hparams.device}" if hparams.device >= 0 else "cpu"
    )
    
    # Initialize editor
    editor = AdvEditor(model, tok, locator, adv_config)
    
    return editor


def convert_requests_to_batch_items(requests: List[Dict]) -> List[BatchItem]:
    """
    Convert the standard request format to BatchItem format
    """
    batch_items = []
    
    for request in requests:
        # Handle subject replacement in prompt
        prompt = request["prompt"]
        if "{}" in prompt:
            # If prompt already has placeholder, use as-is
            pass
        elif "subject" in request:
            # Replace subject with placeholder
            prompt = prompt.replace(request["subject"], "{}")
        
        # Create BatchItem
        batch_item = BatchItem(
            prompt=prompt,
            target_true=request.get("target_true", request.get("target", "")),
            target_new=request["target_new"],
            locality_prompts=request.get("locality_prompts", []),
            neighbor_prompts=request.get("neighbor_prompts", [])
        )
        batch_items.append(batch_item)
    
    return batch_items


def test_single_edit(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: MMAdvEditHyperParams,
) -> Dict[str, Any]:
    """
    Test a single edit and return generation results
    """
    
    editor = initialize_editor(model, tok, hparams)
    batch_item = convert_requests_to_batch_items([request])[0]
    
    # Generate previews
    test_prompts = [
        request["prompt"],
        request["prompt"].replace(request.get("subject", ""), "").strip() + " is",
        f"What is {request.get('subject', 'it')}?"
    ]
    
    results = {}
    for prompt in test_prompts:
        # Generate with different adapter configurations
        editor._deactivate_all()
        baseline = editor._generate_text(prompt, max_new_tokens=15)
        
        with editor._adapters(["LE"]):
            edited = editor._generate_text(prompt, max_new_tokens=15)
        
        results[prompt] = {
            "baseline": baseline,
            "edited": edited
        }
    
    return results