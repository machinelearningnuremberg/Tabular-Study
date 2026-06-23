import logging
from typing import List, Optional

import torch
from torch import nn

from categorical_transformer import CategoricalTransformer
from lib.constants import AUTOMM, FEATURES, LABEL, LOGITS, WEIGHT
from ft_transformer import CLSToken, FT_Transformer, init_weights
from numerical_transformer import NumericalTransformer

logger = logging.getLogger(AUTOMM)


class MultimodalFusionTransformer(nn.Module):
    """
    Use Transformer to fuse different models' features (single-modal and multimodal).
    Specifically, it adapts the features of each model to specified dimensions,
    concatenates the adapted features, and fuses the features through Transformer.
    """

    def __init__(
            self,
            prefix: str,
            models: list,
            hidden_features: int,
            num_classes: int,
            n_blocks: Optional[int] = 0,
            attention_n_heads: Optional[int] = 8,
            attention_initialization: Optional[str] = "kaiming",
            attention_normalization: Optional[str] = "layer_norm",
            attention_dropout: Optional[str] = 0.2,
            residual_dropout: Optional[str] = 0.0,
            ffn_activation: Optional[str] = "reglu",
            ffn_normalization: Optional[str] = "layer_norm",
            ffn_d_hidden: Optional[str] = 192,
            ffn_dropout: Optional[str] = 0.0,
            prenormalization: Optional[bool] = True,
            first_prenormalization: Optional[bool] = False,
            kv_compression_ratio: Optional[float] = None,
            kv_compression_sharing: Optional[str] = None,
            head_activation: Optional[str] = "relu",
            head_normalization: Optional[str] = "layer_norm",
            adapt_in_features: Optional[str] = None,
            loss_weight: Optional[float] = None,
            additive_attention: Optional[bool] = False,
            share_qv_weights: Optional[bool] = False,
            row_attention: Optional[bool] = False,
            row_attention_layer: Optional[str] = None,
            global_token: Optional[bool] = False,
            num_numerical_columns: Optional[int] = None,
            num_categories: Optional[List[int]] = None,
            pretrain_objective: Optional[str] = "both",
    ):
        """
        Parameters
        ----------
        prefix
            The fusion model's prefix
        models
            The individual models whose output features will be fused.
        hidden_features
            A list of integers representing the hidden feature dimensions. For example,
            [512, 128, 64] indicates three hidden MLP layers with their corresponding output
            feature dimensions.
        num_classes
            The number of classes.
        n_blocks
            Number of the `FT_Transformer` blocks, which should be non-negative.
        attention_n_heads
            Number of attention heads in each `FT_Transformer` block, which should be positive.
        attention_dropout
            Dropout ratio for the Multi Headed Attention module.
        attention_initialization
            Weights initialization scheme for Multi Headed Attention module.
        attention_normalization
            Normalization policy for attention layers. "layer_norm" is a good default.
        residual_dropout
            Dropout ratio for the linear layers in FT_Transformer block.
        ffn_d_hidden
            Number of the hidden nodes of the linear layers in the Feed-Forward Network module.
        ffn_dropout
            Dropout ratio of the hidden nodes of the linear layers in the Feed-Forward Network module.
        ffn_activation
            Activation function type for the Feed-Forward Network module.
        ffn_normalization
            Normalization scheme of the Feed-Forward Network module.
        prenormalization, first_prenormalization
            Prenormalization to stabilize the training.
        kv_compression_ratio
            The compression ration to reduce the input sequence length.
        kv_compression_sharing
            If `true` the projections will share weights.
        head_activation
            Activation function type of the MLP layer.
        head_normalization
            Normalization scheme of the MLP layer.
        adapt_in_features
            Choice of how to adapt the features of each model. We now support
            - min
                Adapt all features to the minimum dimension. For example, if three models have
                feature dimensions [512, 768, 64], it will linearly map all the features to
                dimension 64.
            - max
                Adapt all features to the maximum dimension. For example, if three models have
                feature dimensions are [512, 768, 64], it will linearly map all the features to
                dimension 768.
        loss_weight
            The weight of individual models. For example, if we fuse the features of ViT, CLIP, and BERT,
            The loss will be computed as "loss = fusion_loss + loss_weight(vit_loss + clip_loss + bert_loss)".
            Basically, it supports adding an auxiliary loss for each individual model.
        additive_attention
            If 'true' the transformer will use additive attention with linear complexity to sequence length.
        share_qv_weights
            if 'true', then value and query transformation parameters are shared in additive attention.
        """
        super().__init__()
        logger.debug("initializing MultimodalFusionTransformer")
        if loss_weight is not None:
            assert loss_weight > 0

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.loss_weight = loss_weight
        self.model = nn.ModuleList(models)
        self.row_attention = row_attention
        if share_qv_weights:
            self.pretrain_cls = True
            share_qv_weights = False
        else:
            self.pretrain_cls = False

        raw_in_features = [per_model.out_features for per_model in models]

        if adapt_in_features == "min":
            base_in_feat = min(raw_in_features)
        elif adapt_in_features == "max":
            base_in_feat = max(raw_in_features)
        else:
            raise ValueError(f"unknown adapt_in_features: {adapt_in_features}")

        self.adapter = nn.ModuleList([nn.Linear(in_feat, base_in_feat) for in_feat in raw_in_features])

        in_features = base_in_feat

        assert len(self.adapter) == len(self.model)

        self.fusion_transformer = FT_Transformer(
            d_token=in_features,
            n_blocks=n_blocks,
            attention_n_heads=attention_n_heads,
            attention_dropout=attention_dropout,
            attention_initialization=attention_initialization,
            attention_normalization=attention_normalization,
            ffn_d_hidden=ffn_d_hidden,
            ffn_dropout=ffn_dropout,
            ffn_activation=ffn_activation,
            ffn_normalization=ffn_normalization,
            residual_dropout=residual_dropout,
            prenormalization=prenormalization,
            first_prenormalization=first_prenormalization,
            last_layer_query_idx=None,
            n_tokens=None,
            kv_compression_ratio=kv_compression_ratio,
            kv_compression_sharing=kv_compression_sharing,
            head_activation=head_activation,
            head_normalization=head_normalization,
            d_out=hidden_features,
            projection=False,
            additive_attention=additive_attention,
            share_qv_weights=share_qv_weights,
            row_attention=row_attention,
            row_attention_layer=row_attention_layer,
            global_token=global_token,
        ).to(self.device)

        self.remainder_transformer = FT_Transformer(
            d_token=in_features,
            n_blocks=3 - n_blocks,
            attention_n_heads=attention_n_heads,
            attention_dropout=attention_dropout,
            attention_initialization=attention_initialization,
            attention_normalization=attention_normalization,
            ffn_d_hidden=ffn_d_hidden,
            ffn_dropout=ffn_dropout,
            ffn_activation=ffn_activation,
            ffn_normalization=ffn_normalization,
            residual_dropout=residual_dropout,
            prenormalization=prenormalization,
            first_prenormalization=first_prenormalization,
            last_layer_query_idx=None,
            n_tokens=None,
            kv_compression_ratio=kv_compression_ratio,
            kv_compression_sharing=kv_compression_sharing,
            head_activation=head_activation,
            head_normalization=head_normalization,
            d_out=hidden_features,
            projection=False,
            additive_attention=additive_attention,
            share_qv_weights=share_qv_weights,
            row_attention=row_attention,
            row_attention_layer=row_attention_layer,
            global_token=global_token,
        )

        self.heads = nn.ModuleDict(
            {
                "target": FT_Transformer.Head(
                    d_in=in_features,
                    d_out=num_classes if num_classes > 2 else 1,
                    bias=True,
                    activation=head_activation,
                    normalization=head_normalization,
                ),
                "contrastive": FT_Transformer.ContrastiveHead(
                    d_in=in_features,
                    d_out=in_features,
                    bias=True,
                    activation=head_activation,
                    normalization=head_normalization,
                )
                if pretrain_objective in ["contrastive", "both"]
                else None,
                "reconstruction": FT_Transformer.ReconstructionHead(
                    d_in=in_features,
                    bias=True,
                    activation=head_activation,
                    normalization=head_normalization,
                    n_num_features=num_numerical_columns,
                    category_sizes=num_categories,
                )
                if pretrain_objective in ["reconstruction", "both"]
                else None,
            }
        ).to(self.device)

        self.cls_token = CLSToken(
            d_token=in_features,
            initialization="uniform",
        ).to(self.device)

        if self.pretrain_cls:
            self.fusion_transformer = nn.ModuleDict(
                {
                    "fusion_transformer": self.fusion_transformer,
                    "cls_token": self.cls_token,
                }
            )

        self.out_features = in_features

        # init weights
        self.adapter.apply(init_weights)
        self.heads.apply(init_weights)

        self.prefix = prefix

        self.name_to_id = self.get_layer_ids()
        self.head_layer_names = [n for n, layer_id in self.name_to_id.items() if layer_id == 0]

    @property
    def label_key(self):
        return f"{self.prefix}_{LABEL}"

    def forward(
            self,
            x_num,
            x_cat,
            head: Optional[str] = "target",
    ):
        multimodal_features = []
        output = {}
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        for per_model, per_adapter in zip(self.model, self.adapter):
            per_output = None
            if isinstance(per_model, CategoricalTransformer):
                if x_cat is not None:
                    per_model = per_model.to(device)
                    per_output = per_model(x_cat)
            elif isinstance(per_model, NumericalTransformer):
                if x_num is not None:
                    per_model = per_model.to(device)
                    per_output = per_model(x_num)
            if per_output is not None:
                per_adapter = per_adapter.to(device)
                multimodal_feature = per_adapter(per_output[per_model.prefix][FEATURES])
                if multimodal_feature.ndim == 2:
                    multimodal_feature = torch.unsqueeze(multimodal_feature, dim=1)
                multimodal_features.append(multimodal_feature)

                if self.loss_weight is not None:
                    per_output[per_model.prefix].update({WEIGHT: self.loss_weight})
                    output.update(per_output)

        multimodal_features = torch.cat(multimodal_features, dim=1)
        multimodal_features = self.fusion_transformer["cls_token"](
            multimodal_features) if self.pretrain_cls else self.cls_token(multimodal_features)
        features = self.fusion_transformer["fusion_transformer"](
            multimodal_features) if self.pretrain_cls else self.fusion_transformer(multimodal_features)
        features = self.remainder_transformer(features)

        logits = self.heads[head](features)
        fusion_output = {
            self.prefix: {
                LOGITS: logits,
                FEATURES: features,
            }
        }
        if self.loss_weight is not None:
            fusion_output[self.prefix].update({WEIGHT: 1})
            output.update(fusion_output)
            return output
        else:
            return fusion_output

    def get_layer_ids(
            self,
    ):
        """
        Assign an id to each layer. Layer ids will be used in layer-wise lr decay.
        Basically, id gradually increases when going from the output end to
        the input end.

        It assumes that each individual model has the "name_to_id" attribute storing
        the already computed model's layer ids. This function only collects those layer ids.
        It also add prefixes for each model's parameter names since the fusion model wraps
        those individual models, making the name scope changed. Configuring the optimizer
        requires a full name of each parameter.

        The layers defined in this class, e.g., head, adapter,
        and, fusion_mlp, have id 0.

        Returns
        -------
        A dictionary mapping the layer names (keys) to their ids (values).
        """
        model_prefix = "model"
        names = [n for n, _ in self.named_parameters()]

        outer_layer_names = [n for n in names if not n.startswith(model_prefix)]
        name_to_id = {}
        logger.debug(f"outer layers are treated as head: {outer_layer_names}")
        for n in outer_layer_names:
            name_to_id[n] = 0

        for i, per_model in enumerate(self.model):
            per_model_prefix = f"{model_prefix}.{i}"
            if not hasattr(per_model, "name_to_id"):
                raise ValueError(f"name_to_id attribute is missing in model: {per_model.__class__.__name__}")
            for n, layer_id in per_model.name_to_id.items():
                full_n = f"{per_model_prefix}.{n}"
                name_to_id[full_n] = layer_id

        # double check each parameter has been assigned an id
        for n in names:
            assert n in name_to_id

        return name_to_id