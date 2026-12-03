import sys
from pathlib import Path
from typing import Annotated, List, Optional, Union
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.cuda.amp.grad_scaler import GradScaler
from jaxtyping import Float
import tyro
from nerfstudio.utils.rich_utils import CONSOLE

IMG_DIM = 512
CONST_SCALE = .18215
SD_IDENTIFIERS = {'1-5': 'runwayml/stable-diffusion-v1-5', '2-0': 'stabilityai/stable-diffusion-2-base',
                  '2-1': 'stabilityai/stable-diffusion-2-1-base'}


def _missing_packages(console):
    console.print('[bold red]Missing Stable Diffusion packages.')
    console.print('Install using [yellow]pip install nerfstudio\\[gen][/yellow]')
    console.print('or [yellow]pip install -e .\\[gen][/yellow] if installing from source.')
    sys.exit(1)


def _guided(prediction, scale):
    unconditional, conditional = prediction.chunk(2)
    return conditional + scale * (conditional - unconditional)


def _score_loss(model, values, embeddings, step, guidance_scale, variance_channels=False):
    with torch.no_grad():
        noise = torch.randn_like(values)
        noisy = model.scheduler.add_noise(values, noise, step)
        prediction = model.unet(torch.cat((noisy, noisy)), step, encoder_hidden_states=embeddings).sample
    if variance_channels:
        unconditional, conditional = prediction.chunk(2)
        conditional, _ = conditional.split(3, dim=1)
        unconditional, _ = unconditional.split(3, dim=1)
        guided = conditional + guidance_scale * (conditional - unconditional)
    else:
        guided = _guided(prediction, guidance_scale)
    gradient = ((1 - model.alphas[step]) * (guided - noise)).nan_to_num()
    target = (values - gradient).detach()
    return F.mse_loss(values, target, reduction='sum') * (.5 / values.shape[0])


class StableDiffusion(nn.Module):
    def __init__(self, device: Union[torch.device, str], num_train_timesteps: int = 1000, version='1-5') -> None:
        super().__init__()
        try:
            from diffusers import DiffusionPipeline, PNDMScheduler, StableDiffusionPipeline
        except ImportError:
            _missing_packages(CONSOLE)
        self.device, self.num_train_timesteps = device, num_train_timesteps
        self.min_step, self.max_step = int(num_train_timesteps * .02), int(num_train_timesteps * .98)
        self.scheduler = PNDMScheduler(num_train_timesteps=num_train_timesteps, beta_start=.00085, beta_end=.012, beta_schedule='scaled_linear')
        self.alphas = self.scheduler.alphas_cumprod.to(device)
        pipeline = StableDiffusionPipeline.from_pretrained(SD_IDENTIFIERS[version], torch_dtype=torch.float16)
        assert isinstance(pipeline, DiffusionPipeline)
        pipeline = pipeline.to(device)
        pipeline.enable_attention_slicing()
        self.unet = pipeline.unet
        self.unet.to(memory_format=torch.channels_last)
        self.tokenizer, self.text_encoder, self.auto_encoder = pipeline.tokenizer, pipeline.text_encoder, pipeline.vae
        CONSOLE.print('Stable Diffusion loaded!')

    def get_text_embeds(self, prompt: Union[str, List[str]], negative_prompt: Union[str, List[str]]) -> Float[Tensor, '2 max_length embed_dim']:
        encoded = []
        for text, positive in ((prompt, True), (negative_prompt, False)):
            options = {'truncation': True} if positive else {}
            tokens = self.tokenizer(text, padding='max_length', max_length=self.tokenizer.model_max_length, return_tensors='pt', **options)
            with torch.no_grad():
                encoded.append(self.text_encoder(tokens.input_ids.to(self.device))[0])
        return torch.cat((encoded[1], encoded[0]))

    def sds_loss(self, text_embeddings: Float[Tensor, 'N max_length embed_dim'], image: Float[Tensor, 'BS 3 H W'],
                 guidance_scale: float = 100., grad_scaler: Optional[GradScaler] = None) -> torch.Tensor:
        resized = F.interpolate(image, size=(IMG_DIM, IMG_DIM), mode='bilinear').to(torch.float16)
        step = torch.randint(self.min_step, self.max_step + 1, (1,), device=self.device, dtype=torch.long)
        return _score_loss(self, self.imgs_to_latent(resized), text_embeddings, step, guidance_scale)

    def produce_latents(self, text_embeddings: Float[Tensor, 'N max_length embed_dim'], height: int = IMG_DIM,
                        width: int = IMG_DIM, num_inference_steps: int = 50, guidance_scale: float = 7.5,
                        latents: Optional[Float[Tensor, 'BS 4 H W']] = None) -> Float[Tensor, 'BS 4 H W']:
        value = latents
        if value is None:
            value = torch.randn(text_embeddings.shape[0] // 2, self.unet.config.in_channels, height // 8, width // 8, device=self.device)
        self.scheduler.set_timesteps(num_inference_steps)
        with torch.autocast('cuda'):
            for step in self.scheduler.timesteps:
                with torch.no_grad():
                    predicted = self.unet(torch.cat((value, value)), step.to(self.device), encoder_hidden_states=text_embeddings).sample
                value = self.scheduler.step(_guided(predicted, guidance_scale), step, value)['prev_sample']
        assert isinstance(value, Tensor)
        return value

    def latents_to_img(self, latents: Float[Tensor, 'BS 4 H W']) -> Float[Tensor, 'BS 3 H W']:
        with torch.no_grad():
            decoded = self.auto_encoder.decode(latents / CONST_SCALE).sample
        return decoded.mul(.5).add(.5).clamp(0, 1)

    def imgs_to_latent(self, imgs: Float[Tensor, 'BS 3 H W']) -> Float[Tensor, 'BS 4 H W']:
        return self.auto_encoder.encode(imgs.mul(2).sub(1)).latent_dist.sample().mul(CONST_SCALE)

    def prompt_to_img(self, prompts: Union[str, List[str]], negative_prompts: Union[str, List[str]] = '',
                      num_inference_steps: int = 50, guidance_scale: float = 7.5, latents=None) -> np.ndarray:
        positive = [prompts] if isinstance(prompts, str) else prompts
        negative = [negative_prompts] if isinstance(negative_prompts, str) else negative_prompts
        embedding = self.get_text_embeds(positive, negative)
        latent = self.produce_latents(embedding, height=IMG_DIM, width=IMG_DIM,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, latents=latents)
        images = self.latents_to_img(latent.half()).detach().cpu().permute(0, 2, 3, 1).numpy()
        return np.round(images * 255).astype('uint8')

    def forward(self, prompts, negative_prompts='', num_inference_steps=50, guidance_scale=7.5, latents=None) -> np.ndarray:
        return self.prompt_to_img(prompts, negative_prompts, num_inference_steps, guidance_scale, latents)


def generate_image(
    prompt: Annotated[str, tyro.conf.arg(help='The prompt to use.')],
    negative: Annotated[str, tyro.conf.arg(help='The negative prompt to use.')] = '',
    seed: Annotated[int, tyro.conf.arg(help='The random seed to use.')] = 0,
    steps: Annotated[int, tyro.conf.arg(help='The number of steps to use.')] = 50,
    save_path: Annotated[Path, tyro.conf.arg(help='The path to save the image to.')] = Path('test_sd.png'),
):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    with torch.no_grad():
        model = StableDiffusion(torch.device('cuda'))
        images = model.prompt_to_img(prompt, negative, steps)
        import mediapy
        mediapy.write_image(str(save_path), images[0])


if __name__ == '__main__':
    tyro.cli(generate_image, description='Generate an image from a prompt using Stable Diffusion.')
