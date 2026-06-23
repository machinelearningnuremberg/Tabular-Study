import functools
import re
from typing import Optional, List
import logging
import torch.nn as nn
from omegaconf import OmegaConf, DictConfig

from categorical_transformer import CategoricalTransformer
from lib.constants import AUTOMM, FUSION_TRANSFORMER, NUMERICAL_TRANSFORMER, CATEGORICAL_TRANSFORMER
from numerical_transformer import NumericalTransformer
from fusion import MultimodalFusionTransformer
from adaptation_layers import IA3Linear, LoRALinear

logger = logging.getLogger(AUTOMM)


def create_fusion_model(
        config: DictConfig,
        num_classes: Optional[int] = None,
        classes: Optional[list] = None,
        num_numerical_columns: Optional[int] = None,
        num_categories: Optional[List[int]] = None,
        pretrained: Optional[bool] = True,
):
    """
    Create models. It supports the auto models of huggingface text and timm image.
    Multimodal models, e.g., CLIP, should be added case-by-case since their configs and usages
    may be different. It uses MLP for the numerical features, categorical features, and late-fusion.

    Parameters
    ----------
    config
        A DictConfig object. The model config should be accessible by "config.model".
    num_classes
        The class number for a classification task. It should be 1 for a regression task.
    classes
        All classes in this dataset.
    num_numerical_columns
        The number of numerical columns in the training dataframe.
    num_categories
        The category number for each categorical column in the training dataframe.
    pretrained
        Whether using the pretrained timm models. If pretrained=True, download the pretrained model.

    Returns
    -------
    A Pytorch model.
    """
    names = config.model.names
    if isinstance(names, str):
        names = [names]
    # make sure no duplicate model names
    assert len(names) == len(set(names))
    logger.debug(f"output_shape: {num_classes}")
    names = sorted(names)
    config.model.names = names
    single_models = []
    fusion_model = None

    for model_name in names:
        if model_name == "categorical_transformer" and num_categories is None:
            continue
        elif model_name == "numerical_transformer" and num_numerical_columns is None:
            continue
        model_config = getattr(config.model, model_name)
        model = create_model(
            model_name=model_name,
            model_config=model_config,
            num_classes=num_classes,
            classes=classes,
            num_numerical_columns=num_numerical_columns,
            num_categories=num_categories,
            pretrained=pretrained,
        )

        if isinstance(model, functools.partial):  # fusion model
            if fusion_model is None:
                fusion_model = model
            else:
                raise ValueError(
                    f"More than one fusion models are detected in {names}. Only one fusion model is allowed."
                )
        else:  # single model
            if OmegaConf.select(config, "optimization.efficient_finetune"):
                model = apply_model_adaptation(model, config)
            single_models.append(model)

    if len(single_models) > 1:
        # must have one fusion model if there are multiple independent models
        return fusion_model(models=single_models)
    elif len(single_models) == 1:
        if isinstance(single_models[0], NumericalTransformer) or isinstance(single_models[0], CategoricalTransformer):
            # TODO: Support using categorical_transformer or numerical_transformer alone without a fusion model.
            return fusion_model(models=single_models)
        else:
            return single_models[0]
    else:
        raise ValueError(f"No available models for {names}")


def apply_model_adaptation(model: nn.Module, config: DictConfig) -> nn.Module:
    """
    Apply an adaptation to the model for efficient fine-tuning.

    Parameters
    ----------
    model
        A PyTorch model.
    config:
        A DictConfig object. The optimization config should be accessible by "config.optimization".
    """
    if "lora" in OmegaConf.select(config, "optimization.efficient_finetune"):
        model = inject_lora_to_linear_layer(
            model=model,
            lora_r=config.optimization.lora.r,
            lora_alpha=config.optimization.lora.alpha,
            module_filter=config.optimization.lora.module_filter,
            filter=config.optimization.lora.filter,
        )
    elif "ia3" in OmegaConf.select(config, "optimization.efficient_finetune"):
        model = inject_ia3_to_linear_layer(
            model=model,
            module_filter=config.optimization.lora.module_filter,
            filter=config.optimization.lora.filter,
        )

    model.name_to_id = model.get_layer_ids()  # Need to update name to id dictionary.

    return model


def inject_ia3_to_linear_layer(
        model: nn.Module,
        filter: Optional[List[str]] = None,
        module_filter: Optional[List[str]] = None,
) -> nn.Module:
    """
    Injects trainable adapters that inihibit and amplify activations, called (IA)^3.
    Used for efficient fine-tuning of large pre-trained models.

    Parameters
    ----------
    model
        A PyTorch model.
    filter
        Apply (IA)^3 only to linear layers filtered by name.
        If None, (IA)^3 is applied to all linear Layers in module.
    module_filter
        Apply (IA)^3 only to modules filtered by name (e.g. ".*EncDecAttention|.*DenseReluDense")
        If None, (IA)^3 is considered for all modules

    Returns
    -------
    Model with injected (IA)3 modules.
    """
    for m_name, module in dict(model.named_modules()).items():
        if not module_filter or any(re.match(filter_module, m_name) for filter_module in module_filter):
            for c_name, layer in dict(module.named_children()).items():
                if not filter or any(re.match(filter_layer, c_name) for filter_layer in filter):
                    assert isinstance(
                        layer, nn.Linear
                    ), f"(IA)3 can only be applied to torch.nn.Linear, but {layer} is {type(layer)}."
                    lora_layer = IA3Linear(layer.in_features, layer.out_features)
                    lora_layer.weight = layer.weight
                    lora_layer.bias = layer.bias
                    setattr(module, c_name, lora_layer)

    return model  # return model to enable method chaining


def inject_lora_to_linear_layer(
        model: nn.Module,
        lora_r: int,
        lora_alpha: int,
        filter: Optional[List[str]] = None,
        module_filter: Optional[List[str]] = None,
) -> nn.Module:
    """
    Injects trainable Low-Rank decomposition matrices (LoRA) into linear
    layers of a PyTorch model. Used for efficient fine-tuning of large
    pre-trained models.

    Parameters
    ----------
    model
        A PyTorch model.
    lora_r
        The rank r of the low-rank decomposition.
    lora_alpha
        The scaling factor. Can be set to same value as r in
        most cases, as initialization is scaled already.
    filter
        Apply loRA only to linear layers filtered by name (e.g. "query.").
        If None, loRA is applied to all linear Layers in module.
    module_filter
        Apply loRA only to modules filtered by name (e.g. ".*EncDecAttention|.*DenseReluDense")
        If None, loRA is considered for all modules

    Returns
    -------
    Model with injected LoRA modules.
    """
    for m_name, module in dict(model.named_modules()).items():
        if not module_filter or any(re.match(filter_module, m_name) for filter_module in module_filter):
            for c_name, layer in dict(module.named_children()).items():
                if not filter or any(re.match(filter_layer, c_name) for filter_layer in filter):
                    assert isinstance(
                        layer, nn.Linear
                    ), f"LoRA can only be applied to torch.nn.Linear, but {layer} is {type(layer)}."
                    lora_layer = LoRALinear(
                        layer.in_features, layer.out_features, r=lora_r, lora_alpha=lora_alpha, merge_weights=False
                    )
                    lora_layer.weight = layer.weight
                    lora_layer.bias = layer.bias
                    setattr(module, c_name, lora_layer)

    return model  # return model to enable method chaining


def create_model(
        model_name: str,
        model_config: DictConfig,
        num_classes: Optional[int] = 0,
        classes: Optional[list] = None,
        num_numerical_columns: Optional[int] = None,
        num_categories: Optional[List[int]] = None,
        pretrained: Optional[bool] = True,
):
    """
    Create a single model.

    Parameters
    ----------
    model_name
        Name of the model.
    model_config
        Config of the model.
    num_classes
        The class number for a classification task. It should be 1 for a regression task.
    classes
        All classes in this dataset.
    num_numerical_columns
        The number of numerical columns in the training dataframe.
    num_categories
        The category number for each categorical column in the training dataframe.
    pretrained
        Whether using the pretrained timm models. If pretrained=True, download the pretrained model.

    Returns
    -------
    A model.
    """
    if model_name.lower().startswith(NUMERICAL_TRANSFORMER):
        model = NumericalTransformer(
            prefix=model_name,
            in_features=num_numerical_columns,
            out_features=model_config.out_features,
            d_token=model_config.d_token,
            n_blocks=model_config.num_trans_blocks,
            attention_n_heads=model_config.num_attn_heads,
            attention_dropout=model_config.attention_dropout,
            residual_dropout=model_config.residual_dropout,
            ffn_dropout=model_config.ffn_dropout,
            attention_normalization=model_config.normalization,
            ffn_normalization=model_config.normalization,
            head_normalization=model_config.normalization,
            ffn_activation=model_config.ffn_activation,
            head_activation=model_config.head_activation,
            cls_token=False,
            embedding_arch=model_config.embedding_arch,
            num_classes=num_classes,
            ffn_d_hidden=OmegaConf.select(model_config, "ffn_d_hidden", default=192),
            additive_attention=OmegaConf.select(model_config, "additive_attention", default=False),
            share_qv_weights=OmegaConf.select(model_config, "share_qv_weights", default=False),
            row_attention=OmegaConf.select(model_config, "row_attention", default=False),
            row_attention_layer=OmegaConf.select(model_config, "row_attention_layer", default=None),
            global_token=OmegaConf.select(model_config, "global_token", default=False),
        )
    elif model_name.lower().startswith(CATEGORICAL_TRANSFORMER):
        model = CategoricalTransformer(
            prefix=model_name,
            num_categories=num_categories,
            out_features=model_config.out_features,
            d_token=model_config.d_token,
            n_blocks=model_config.num_trans_blocks,
            attention_n_heads=model_config.num_attn_heads,
            attention_dropout=model_config.attention_dropout,
            residual_dropout=model_config.residual_dropout,
            ffn_dropout=model_config.ffn_dropout,
            attention_normalization=model_config.normalization,
            ffn_normalization=model_config.normalization,
            head_normalization=model_config.normalization,
            ffn_activation=model_config.ffn_activation,
            head_activation=model_config.head_activation,
            ffn_d_hidden=OmegaConf.select(model_config, "ffn_d_hidden", default=192),
            num_classes=num_classes,
            cls_token=False,
            additive_attention=OmegaConf.select(model_config, "additive_attention", default=False),
            share_qv_weights=OmegaConf.select(model_config, "share_qv_weights", default=False),
            row_attention=OmegaConf.select(model_config, "row_attention", default=False),
            row_attention_layer=OmegaConf.select(model_config, "row_attention_layer", default=None),
            global_token=OmegaConf.select(model_config, "global_token", default=False),
        )
    elif model_name.lower().startswith(FUSION_TRANSFORMER):
        model = functools.partial(
            MultimodalFusionTransformer,
            prefix=model_name,
            hidden_features=model_config.hidden_size,
            num_classes=num_classes,
            n_blocks=model_config.n_blocks,
            attention_n_heads=model_config.attention_n_heads,
            ffn_d_hidden=model_config.ffn_d_hidden,
            attention_dropout=model_config.attention_dropout,
            residual_dropout=model_config.residual_dropout,
            ffn_dropout=model_config.ffn_dropout,
            attention_normalization=model_config.normalization,
            ffn_normalization=model_config.normalization,
            head_normalization=model_config.normalization,
            ffn_activation=model_config.ffn_activation,
            head_activation=model_config.head_activation,
            adapt_in_features=model_config.adapt_in_features,
            loss_weight=model_config.weight if hasattr(model_config, "weight") else None,
            additive_attention=OmegaConf.select(model_config, "additive_attention", default=False),
            share_qv_weights=OmegaConf.select(model_config, "share_qv_weights", default=False),
            row_attention=OmegaConf.select(model_config, "row_attention", default=False),
            row_attention_layer=OmegaConf.select(model_config, "row_attention_layer", default=None),
            num_categories=num_categories,
            num_numerical_columns=num_numerical_columns,
            pretrain_objective=OmegaConf.select(model_config, "pretrain_objective", default=None),
            global_token=OmegaConf.select(model_config, "global_token", default=False),
        )
    else:
        raise ValueError(f"unknown model name: {model_name}")

    return model

