from jaxtyping import Shaped
from torch import Tensor, nn
from nerfstudio.field_components.base_field_component import FieldComponent


class Embedding(FieldComponent):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__(in_dim, out_dim)
        self.build_nn_modules()

    def build_nn_modules(self) -> None:
        self.embedding = nn.Embedding(num_embeddings=self.in_dim, embedding_dim=self.out_dim)

    def mean(self, dim=0):
        return self.embedding.weight.mean(dim=dim)

    def forward(self, in_tensor: Shaped[Tensor, '*batch input_dim']) -> Shaped[Tensor, '*batch output_dim']:
        return self.embedding.forward(in_tensor)
