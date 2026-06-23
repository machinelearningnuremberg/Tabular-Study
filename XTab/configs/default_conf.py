from omegaconf import OmegaConf

# Creating individual DictConfigs for the transformers
categorical_transformer = OmegaConf.create({
    "out_features": 192,
    "d_token": 192,
    "ffn_d_hidden": 192,
    "num_trans_blocks": 0,
    "num_attn_heads": 8,
    "residual_dropout": 0.0,
    "attention_dropout": 0.2,
    "ffn_dropout": 0.1,
    "normalization": "layer_norm",
    "ffn_activation": "reglu",
    "head_activation": "relu",
    "data_types": ["categorical"],
    "additive_attention": False,
    "share_qv_weights": False,
    "row_attention": False,
    "row_attention_layer": "last",
    "global_token": False
})

numerical_transformer = OmegaConf.create({
    "out_features": 192,
    "d_token": 192,
    "ffn_d_hidden": 192,
    "num_trans_blocks": 0,
    "num_attn_heads": 8,
    "residual_dropout": 0.0,
    "attention_dropout": 0.2,
    "ffn_dropout": 0.1,
    "normalization": "layer_norm",
    "ffn_activation": "reglu",
    "head_activation": "relu",
    "data_types": ["numerical"],
    "embedding_arch": ["linear"],
    "merge": "concat",
    "additive_attention": False,
    "share_qv_weights": False,
    "row_attention": False,
    "row_attention_layer": "last",
    "global_token": False
})

fusion_transformer = OmegaConf.create({
    "hidden_size": 192,
    "n_blocks": 3,
    "attention_n_heads": 8,
    "adapt_in_features": "max",
    "attention_dropout": 0.2,
    "residual_dropout": 0.0,
    "ffn_dropout": 0.1,
    "ffn_d_hidden": 192,
    "normalization": "layer_norm",
    "ffn_activation": "geglu",
    "head_activation": "relu",
    "data_types": None,
    "additive_attention": False,
    "share_qv_weights": False,
    "row_attention": False,
    "row_attention_layer": "last",
    "global_token": False
})

# Create a ListConfig for model names
model_names = OmegaConf.create(["categorical_transformer", "numerical_transformer", "fusion_transformer"])

# Create the final model DictConfig containing the transformer DictConfigs and the names ListConfig
model = OmegaConf.create({
    "names": model_names,
    "categorical_transformer": categorical_transformer,
    "numerical_transformer": numerical_transformer,
    "fusion_transformer": fusion_transformer
})

# Create the top-level config DictConfig
config = OmegaConf.create({
    "model": model
})
