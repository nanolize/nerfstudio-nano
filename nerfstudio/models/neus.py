from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Type
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.model_components.ray_samplers import NeuSSampler
from nerfstudio.models.base_surface_model import SurfaceModel, SurfaceModelConfig

@dataclass
class NeuSModelConfig(SurfaceModelConfig):
    _target: Type = field(default_factory=lambda: NeuSModel)
    num_samples: int = 64
    num_samples_importance: int = 64
    num_up_sample_steps: int = 4
    base_variance: float = 64
    perturb: bool = True

class NeuSModel(SurfaceModel):
    config: NeuSModelConfig

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        self.sampler = NeuSSampler(num_samples=c.num_samples, num_samples_importance=c.num_samples_importance,
            num_samples_outside=c.num_samples_outside, num_upsample_steps=c.num_up_sample_steps, base_variance=c.base_variance)
        self.anneal_end = 50000

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        def anneal(step):
            self.field.set_cos_anneal_ratio(min(1., step / self.anneal_end))
        return [] if self.anneal_end <= 0 else [TrainingCallback(where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION], update_every_num_iters=1, func=anneal)]

    def _evaluate_surface(self, samples):
        values = self.field(samples, return_alphas=True)
        weights, transmission = samples.get_weights_and_transmittance_from_alphas(values[FieldHeadNames.ALPHA])
        return dict(ray_samples=samples, field_outputs=values, weights=weights, bg_transmittance=transmission[:, -1, :])

    def sample_and_forward_field(self, ray_bundle: RayBundle) -> Dict:
        return self._evaluate_surface(self.sampler(ray_bundle, sdf_fn=self.field.get_sdf))

    def get_metrics_dict(self, outputs, batch) -> Dict:
        result = super().get_metrics_dict(outputs, batch)
        if self.training:
            result['s_val'] = self.field.deviation_network.get_variance().item()
            result['inv_s'] = 1 / self.field.deviation_network.get_variance().item()
        return result
