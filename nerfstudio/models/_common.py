import torch
from nerfstudio.model_components.losses import MSELoss
from nerfstudio.model_components.renderers import RGBRenderer, AccumulationRenderer, DepthRenderer
from nerfstudio.utils import colormaps

def image_metrics(model, normalized=True):
    from torchmetrics.functional import structural_similarity_index_measure
    from torchmetrics.image import PeakSignalNoiseRatio
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    model.psnr = PeakSignalNoiseRatio(data_range=1.)
    model.ssim = structural_similarity_index_measure
    model.lpips = LearnedPerceptualImagePatchSimilarity(normalize=normalized)

def rgb_modules(model, depth='median', normalized=True):
    model.renderer_rgb = RGBRenderer(background_color=model.config.background_color)
    model.renderer_accumulation = AccumulationRenderer()
    model.renderer_depth = DepthRenderer(method=depth)
    model.rgb_loss = MSELoss()
    image_metrics(model, normalized)

def nchw(image):
    return image.movedim(-1, 0).unsqueeze(0)

def scores(model, target, prediction):
    a, b = nchw(target), nchw(prediction)
    return {name: float(getattr(model, name)(a, b)) for name in ('psnr', 'ssim', 'lpips')}

def rgb_loss(model, outputs, image, suffix=''):
    prediction, target = model.renderer_rgb.blend_background_for_loss_computation(
        pred_image=outputs['rgb' + suffix], pred_accumulation=outputs['accumulation' + suffix], gt_image=image)
    return model.rgb_loss(target, prediction)

def image_report(model, outputs, batch, planes=None):
    target = model.renderer_rgb.blend_background(batch['image'].to(model.device))
    images = dict(img=torch.cat((target, outputs['rgb']), 1),
                  accumulation=colormaps.apply_colormap(outputs['accumulation']),
                  depth=colormaps.apply_depth_colormap(outputs['depth'], accumulation=outputs['accumulation'], **(planes or {})))
    return scores(model, target, outputs['rgb']), images
