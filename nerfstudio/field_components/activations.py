import torch
from torch.cuda.amp import custom_fwd, custom_bwd


class _TruncExp(torch.autograd.Function):
    @staticmethod
    @custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.exp()

    @staticmethod
    @custom_bwd
    def backward(ctx, g):
        (saved,) = ctx.saved_tensors
        return saved.clamp(min=-15, max=15).exp().mul(g)


trunc_exp = _TruncExp.apply
