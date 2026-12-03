import gc
from pathlib import Path
from typing import Annotated, List, Optional, Union
import torch
from torch import Generator, Tensor, nn
from torch.nn import functional as F
from torch.cuda.amp.grad_scaler import GradScaler
from jaxtyping import Float
from PIL import Image
import tyro
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.generative.stable_diffusion import _missing_packages, _score_loss

IMG_DIM = 64


class DeepFloyd(nn.Module):
    def __init__(self, device: Union[torch.device, str]):
        super().__init__()
        self.device = device
        try:
            from diffusers import DiffusionPipeline, IFPipeline
            from transformers import T5EncoderModel
        except ImportError:
            _missing_packages(CONSOLE)
        self.text_encoder = T5EncoderModel.from_pretrained('DeepFloyd/IF-I-L-v1.0', subfolder='text_encoder',
            load_in_8bit=True, variant='8bit', device_map='auto')
        self._load_pipeline(self.text_encoder)
        self.num_train_timesteps = self.scheduler.config['num_train_timesteps']
        self.min_step, self.max_step = int(.02 * self.num_train_timesteps), int(.98 * self.num_train_timesteps)
        self.alphas: Float[Tensor, '...'] = self.scheduler.alphas_cumprod.to(device)

    def _load_pipeline(self, text_encoder):
        from diffusers import DiffusionPipeline, IFPipeline
        pipeline = IFPipeline.from_pretrained('DeepFloyd/IF-I-L-v1.0', text_encoder=text_encoder,
            safety_checker=None, watermarker=None, feature_extractor=None, requires_safety_checker=False,
            variant='fp16', torch_dtype=torch.float16)
        assert isinstance(pipeline, DiffusionPipeline)
        self.pipe = pipeline.to(self.device)
        self.pipe.enable_attention_slicing(1)
        self.unet = self.pipe.unet
        self.unet.to(memory_format=torch.channels_last)
        for parameter in self.unet.parameters():
            parameter.requires_grad_(False)
        self.scheduler = self.pipe.scheduler

    def delete_text_encoder(self):
        del self.text_encoder, self.pipe
        gc.collect()
        torch.cuda.empty_cache()
        self._load_pipeline(None)

    def get_text_embeds(self, prompt: Union[str, List[str]], negative_prompt: Union[str, List[str]]) -> Float[Tensor, '2 max_length embed_dim']:
        from diffusers import DiffusionPipeline
        assert isinstance(self.pipe, DiffusionPipeline)
        positive = [prompt] if isinstance(prompt, str) else prompt
        negative = [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
        with torch.no_grad():
            conditional, unconditional = self.pipe.encode_prompt(positive, negative_prompt=negative)
        assert isinstance(unconditional, Tensor) and isinstance(conditional, Tensor)
        return torch.cat((unconditional, conditional))

    def sds_loss(self, text_embeddings: Float[Tensor, 'N max_length embed_dim'], image: Float[Tensor, 'BS 3 H W'],
                 guidance_scale: float = 100., grad_scaler: Optional[GradScaler] = None) -> torch.Tensor:
        resized = F.interpolate(image.half(), size=(IMG_DIM, IMG_DIM), mode='bilinear', align_corners=False)
        step = torch.randint(self.min_step, self.max_step + 1, (1,), device=self.device, dtype=torch.long)
        return _score_loss(self, resized, text_embeddings, step, guidance_scale, variance_channels=True)

    def prompt_to_image(self, prompts: Union[str, List[str]], negative_prompts: Union[str, List[str]] = '',
                        generator: Optional[Generator] = None, num_inference_steps: int = 50, guidance_scale: float = 7.5) -> Image.Image:
        from diffusers import DiffusionPipeline, IFPipeline
        from diffusers.pipelines.deepfloyd_if import IFPipelineOutput
        positive = [prompts] if isinstance(prompts, str) else prompts
        negative = [negative_prompts] if isinstance(negative_prompts, str) else negative_prompts
        assert isinstance(self.pipe, DiffusionPipeline)
        conditional, unconditional = self.pipe.encode_prompt(positive, negative_prompt=negative)
        assert isinstance(self.pipe, IFPipeline)
        result = self.pipe(prompt_embeds=conditional, negative_prompt_embeds=unconditional, generator=generator)
        assert isinstance(result, IFPipelineOutput)
        return result.images[0]


def generate_image(
    prompt: Annotated[str, tyro.conf.arg(help='The prompt to use.')],
    negative: Annotated[str, tyro.conf.arg(help='The negative prompt to use.')] = '',
    seed: Annotated[int, tyro.conf.arg(help='The random seed to use.')] = 0,
    steps: Annotated[int, tyro.conf.arg(help='The number of steps to use.')] = 50,
    save_path: Annotated[Path, tyro.conf.arg(help='The path to save the image to.')] = Path('test_deepfloyd.png'),
):
    generator = torch.manual_seed(seed)
    with torch.no_grad():
        model = DeepFloyd(torch.device('cuda'))
        model.prompt_to_image(prompt, negative, generator, steps).save(save_path)


if __name__ == '__main__':
    tyro.cli(generate_image, description='Generate an image from a prompt using DeepFloyd IF.')
