# %%
import math
import typing as ty

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter
from typing import List

import lib


# %%
class MLP(nn.Module):
    def __init__(
        self,
        *,
        d_in: int,
        d_out: int,
        d_layers: ty.List[int],
        dropout: float,
        categories: ty.Optional[ty.List[int]],
        d_embedding: int,
        d_numerical: int,
        d_num_embedding: int,
        num_embedding_arch: ty.List[str],
        periodic_options: ty.Optional["lib.PeriodicOptions"],
    ) -> None:
        super().__init__()
        if categories is not None:
            d_in += len(categories) * d_embedding
            category_offsets = torch.tensor([0] + categories[:-1]).cumsum(0)
            self.register_buffer('category_offsets', category_offsets)
            self.unknown_value = np.iinfo('int64').max - 3
            self.categories = torch.tensor(np.subtract(categories, 1).tolist())
            self.category_embeddings = nn.Embedding(sum(categories), d_embedding)
            nn.init.kaiming_uniform_(self.category_embeddings.weight, a=math.sqrt(5))

        self.d_num_embeddings = d_num_embedding
        self.d_num_in = d_numerical * d_num_embedding
        self.num_embeddings = NumEmbeddings(
            d_numerical,
            d_num_embedding,
            num_embedding_arch,
            periodic_options,
            False,
        )
        d_in += self.d_num_in
        self.layers = nn.ModuleList()
        in_dim = d_in
        self.layers = nn.ModuleList(
            [
                nn.Linear(d_layers[i - 1] if i else d_in, x)
                for i, x in enumerate(d_layers)
            ]
        )

        self.head = nn.Linear(d_layers[-1] if d_layers else d_in, d_out)
        self.dropout = dropout

    def _encode_input(self, x_num: Tensor) -> Tensor:
        if self.num_embeddings is not None:
            x_num = self.num_embeddings(x_num)
        return x_num

    def forward(self, x_num: ty.Optional[Tensor], x_cat: ty.Optional[Tensor]) -> Tensor:
        to_concat = []
        if x_num is not None:
            x_num = self._encode_input(x_num)
            if x_num.ndim == 3:
                x_num = x_num.view(x_num.size(0), -1)
            to_concat.append(x_num)
        if x_cat is not None and self.category_embeddings is not None:
            x_cat = torch.where(x_cat == self.unknown_value, self.categories.to(x_cat.device), x_cat)
            x_cat_emb = self.category_embeddings(x_cat + self.category_offsets[None])
            x_cat_emb = x_cat_emb.view(x_cat.size(0), -1)
            to_concat.append(x_cat_emb)
        if len(to_concat) > 1:
            x = torch.cat(to_concat, dim=-1)
        else:
            x = to_concat[0]
        for layer in self.layers:
            x = layer(x)
            x = F.relu(x)
            if self.dropout:
                x = F.dropout(x, self.dropout, self.training)
        x = self.head(x)
        x = x.squeeze(-1)
        return x



class NLinearMemoryEfficient(nn.Module):
    def __init__(self, n: int, d_in: int, d_out: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d_in, d_out) for _ in range(n)])

    def forward(self, x):
        return torch.stack([l(x[:, i]) for i, l in enumerate(self.layers)], 1)

class NLinear(nn.Module):
    def __init__(self, n: int, d_in: int, d_out: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = Parameter(Tensor(n, d_in, d_out))
        self.bias = Parameter(Tensor(n, d_out)) if bias else None
        with torch.no_grad():
            for i in range(n):
                layer = nn.Linear(d_in, d_out)
                self.weight[i] = layer.weight.T
                if self.bias is not None:
                    self.bias[i] = layer.bias

    def forward(self, x):
        assert x.ndim == 3
        x = x[..., None] * self.weight[None]
        x = x.sum(-2)
        if self.bias is not None:
            x = x + self.bias[None]
        return x

class NumEmbeddings(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_embedding: ty.Optional[int],
        embedding_arch: List[str],
        periodic_options: ty.Optional[lib.PeriodicOptions],
        memory_efficient: bool,
    ) -> None:
        super().__init__()
        assert embedding_arch
        assert set(embedding_arch) <= {
            'linear',
            'positional',
            'relu',
            'shared_linear',
            'layernorm',
            'autodis',
        }
        if any(x in embedding_arch for x in ['linear', 'shared_linear', 'autodis']):
            assert d_embedding is not None
        else:
            assert d_embedding is None
        assert embedding_arch.count('positional') <= 1

        NLinear_ = NLinearMemoryEfficient if memory_efficient else NLinear
        layers: List[nn.Module] = []

        if embedding_arch[0] == 'positional':
            assert periodic_options is not None
            layers.append(lib.Periodic(n_features, periodic_options))
            d_current = periodic_options.n * 2
        else:
            assert False

        for x in embedding_arch[1:]:
            layers.append(
                nn.ReLU()
                if x == 'relu'
                else NLinear_(n_features, d_current, d_embedding)  # type: ignore[code]
                if x == 'linear'
                else nn.Linear(d_current, d_embedding)  # type: ignore[code]
                if x == 'shared_linear'
                else NLayerNorm(n_features, d_current)  # type: ignore[code]
                if x == 'layernorm'
                else nn.Identity()
            )
            if x in ['linear', 'shared_linear']:
                d_current = d_embedding
            assert not isinstance(layers[-1], nn.Identity)
        self.d_embedding = d_current
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
