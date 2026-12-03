import math
from typing import Literal, Optional, Tuple, Union
import torch
from torch import Tensor, nn
from jaxtyping import Float
from nerfstudio.field_components.base_field_component import FieldComponent
from nerfstudio.field_components.encodings import HashEncoding
from nerfstudio.utils.external import TCNN_EXISTS, tcnn
from nerfstudio.utils.printing import print_tcnn_speed_warning
from nerfstudio.utils.rich_utils import CONSOLE


def activation_to_tcnn_string(activation: Union[nn.Module, None]) -> str:
    for kind, label in ((nn.ReLU, 'ReLU'), (nn.LeakyReLU, 'Leaky ReLU'), (nn.Sigmoid, 'Sigmoid'),
                        (nn.Softplus, 'Softplus'), (nn.Tanh, 'Tanh'), (type(None), 'None')):
        if isinstance(activation, kind):
            return label
    raise ValueError(f'TCNN activation {activation} not supported for now.\nSee https://github.com/NVlabs/tiny-cuda-nn/blob/master/DOCUMENTATION.md#activation-functions for TCNN documentation.')


class MLP(FieldComponent):
    def __init__(self, in_dim: int, num_layers: int, layer_width: int, out_dim: Optional[int] = None,
                 skip_connections: Optional[Tuple[int]] = None, activation: Optional[nn.Module] = nn.ReLU(),
                 out_activation: Optional[nn.Module] = None, implementation: Literal['tcnn', 'torch'] = 'torch') -> None:
        super().__init__(in_dim, layer_width if out_dim is None else out_dim)
        assert in_dim > 0
        self.num_layers, self.layer_width = num_layers, layer_width
        self.skip_connections, self._skip_connections = skip_connections, set(skip_connections or ())
        self.activation, self.out_activation = activation, out_activation
        self.net, self.tcnn_encoding = None, None
        if implementation == 'tcnn' and TCNN_EXISTS:
            self.tcnn_encoding = tcnn.Network(n_input_dims=in_dim, n_output_dims=self.out_dim,
                network_config=self.get_tcnn_network_config(activation, out_activation, layer_width, num_layers))
        elif implementation in ('torch', 'tcnn'):
            if implementation == 'tcnn':
                print_tcnn_speed_warning('MLP')
            self.build_nn_modules()

    @classmethod
    def get_tcnn_network_config(cls, activation, out_activation, layer_width, num_layers) -> dict:
        hidden = activation_to_tcnn_string(activation)
        final = activation_to_tcnn_string(out_activation)
        fused = layer_width in (16, 32, 64, 128)
        if not fused:
            CONSOLE.line()
            CONSOLE.print('[bold yellow]WARNING: Using slower TCNN CutlassMLP instead of TCNN FullyFusedMLP')
            CONSOLE.print('[bold yellow]Use layer width of 16, 32, 64, or 128 to use the faster TCNN FullyFusedMLP.')
            CONSOLE.line()
        return dict(otype='FullyFusedMLP' if fused else 'CutlassMLP', activation=hidden,
                    output_activation=final, n_neurons=layer_width, n_hidden_layers=num_layers - 1)

    def build_nn_modules(self) -> None:
        if self.num_layers > 1:
            assert 0 not in self._skip_connections, "Skip connection at layer 0 doesn't make sense."
        self.layers = nn.ModuleList()
        if self.num_layers < 1:
            self.layers.append(nn.Linear(self.layer_width, self.out_dim))
            return
        for index in range(max(1, self.num_layers)):
            last = index == max(1, self.num_layers) - 1
            inputs = self.in_dim if index == 0 else self.layer_width
            if index and not last and index in self._skip_connections:
                inputs += self.in_dim
            self.layers.append(nn.Linear(inputs, self.out_dim if last else self.layer_width))

    def pytorch_fwd(self, in_tensor: Float[Tensor, '*bs in_dim']) -> Float[Tensor, '*bs out_dim']:
        value = in_tensor
        for index, transform in enumerate(self.layers):
            value = transform(torch.cat((in_tensor, value), -1) if index in self._skip_connections else value)
            if index + 1 < len(self.layers) and self.activation is not None:
                value = self.activation(value)
        return value if self.out_activation is None else self.out_activation(value)

    def forward(self, in_tensor: Float[Tensor, '*bs in_dim']) -> Float[Tensor, '*bs out_dim']:
        return self.pytorch_fwd(in_tensor) if self.tcnn_encoding is None else self.tcnn_encoding(in_tensor)


class MLPWithHashEncoding(FieldComponent):
    def __init__(self, num_levels: int = 16, min_res: int = 16, max_res: int = 1024,
                 log2_hashmap_size: int = 19, features_per_level: int = 2, hash_init_scale: float = .001,
                 interpolation: Optional[Literal['Nearest', 'Linear', 'Smoothstep']] = None,
                 num_layers: int = 2, layer_width: int = 64, out_dim: Optional[int] = None,
                 skip_connections: Optional[Tuple[int]] = None, activation: Optional[nn.Module] = nn.ReLU(),
                 out_activation: Optional[nn.Module] = None, implementation: Literal['tcnn', 'torch'] = 'torch') -> None:
        super().__init__(3, layer_width if out_dim is None else out_dim)
        self.num_levels, self.min_res, self.max_res = num_levels, min_res, max_res
        self.log2_hashmap_size, self.hash_table_size = log2_hashmap_size, 1 << log2_hashmap_size
        self.features_per_level, self.hash_init_scale = features_per_level, hash_init_scale
        self.growth_factor = math.exp((math.log(max_res) - math.log(min_res)) / (num_levels - 1)) if num_levels > 1 else 1
        self.num_layers, self.layer_width = num_layers, layer_width
        self.skip_connections, self._skip_connections = skip_connections, set(skip_connections or ())
        self.activation, self.out_activation = activation, out_activation
        self.net, self.tcnn_encoding = None, None
        if implementation == 'tcnn' and TCNN_EXISTS:
            self.model = tcnn.NetworkWithInputEncoding(n_input_dims=3, n_output_dims=self.out_dim,
                encoding_config=HashEncoding.get_tcnn_encoding_config(num_levels, features_per_level,
                    log2_hashmap_size, min_res, self.growth_factor, interpolation),
                network_config=MLP.get_tcnn_network_config(activation, out_activation, layer_width, num_layers))
        elif implementation in ('torch', 'tcnn'):
            if implementation == 'tcnn':
                print_tcnn_speed_warning('MLPWithHashEncoding')
            self.build_nn_modules()

    def build_nn_modules(self) -> None:
        features = HashEncoding(self.num_levels, self.min_res, self.max_res, self.log2_hashmap_size,
                                self.features_per_level, self.hash_init_scale, 'torch')
        self.model = nn.Sequential(features, MLP(features.get_out_dim(), self.num_layers, self.layer_width,
                    self.out_dim, self.skip_connections, self.activation, self.out_activation, 'torch'))

    def forward(self, in_tensor: Float[Tensor, '*bs in_dim']) -> Float[Tensor, '*bs out_dim']:
        return self.model.forward(in_tensor)
