from typing import Union
from typing_extensions import Literal
import torch
from torch import Tensor
from jaxtyping import Float
from nerfstudio.generative.deepfloyd import DeepFloyd
from nerfstudio.generative.stable_diffusion import StableDiffusion


class PositionalTextEmbeddings:
    def __init__(self, base_prompt: str, top_prompt: str, side_prompt: str, back_prompt: str, front_prompt: str,
                 diffusion_model: Union[StableDiffusion, DeepFloyd], positional_prompting: Literal['discrete', 'interpolated', 'off'] = 'discrete'):
        self.positional_prompting = positional_prompting
        self.diffusion_device, self.diffusion = diffusion_model.device, diffusion_model
        self.update_prompt(base_prompt, top_prompt, side_prompt, back_prompt, front_prompt)

    def update_prompt(self, base_prompt: str, top_prompt: str, side_prompt: str, back_prompt: str, front_prompt: str):
        for name, text in (('base', base_prompt), ('top', top_prompt), ('side', side_prompt), ('back', back_prompt), ('front', front_prompt)):
            setattr(self, name + '_embed', self.diffusion.get_text_embeds(text, ''))
        if isinstance(self.diffusion, DeepFloyd):
            self.diffusion.delete_text_encoder()

    def get_text_embedding(self, vertical_angle: Float[Tensor, '1'], horizontal_angle: Float[Tensor, '1']) -> Float[Tensor, '2 max_length embed_dim']:
        angle = torch.fmod(horizontal_angle, 360)
        angle = torch.where(angle < 0, angle + 360, angle)
        if self.positional_prompting == 'discrete':
            if vertical_angle < 40:
                return self.top_embed
            if angle > 315 or angle <= 45:
                return self.front_embed
            return self.back_embed if 135 < angle <= 225 else self.side_embed
        if self.positional_prompting != 'interpolated':
            return self.base_embed
        horizontal = angle.detach().numpy()[0]
        vertical = max(vertical_angle.detach().numpy()[0], 0)
        if 0 < angle <= 90:
            left, right, amount = self.front_embed, self.side_embed, horizontal
        elif 90 < angle <= 180:
            left, right, amount = self.side_embed, self.back_embed, horizontal - 90
        elif 180 < angle <= 270:
            left, right, amount = self.back_embed, self.side_embed, horizontal - 180
        else:
            left, right, amount = self.side_embed, self.front_embed, horizontal - 270
        around = (amount * right + (90 - amount) * left) / 90
        return (vertical * around + (90 - vertical) * self.top_embed) / 90
