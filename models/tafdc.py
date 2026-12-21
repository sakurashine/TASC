import torch
from torch import nn
from torch.nn import functional as F
from models.unet import get_timestep_embedding


class TAFDC(nn.Module):
    MODES = ('baseline', 'global', 'spatial', 'dual_static', 'tafdc')

    def __init__(self, channels, mode='baseline', hidden_dim=16, time_dim=32,
                 pool_size=3, spatial_input='highpass'):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f'Unknown TAFDC mode: {mode}; expected {self.MODES}')
        if hidden_dim < 1 or time_dim < 4 or pool_size < 1 or pool_size % 2 != 1:
            raise ValueError('Require hidden_dim >= 1, time_dim >= 4 and odd pool_size >= 1')
        if spatial_input not in ('highpass', 'raw'):
            raise ValueError("spatial_input must be 'highpass' or 'raw'")
        self.channels, self.mode = channels, mode
        self.time_dim, self.pool_size = time_dim, pool_size
        self.spatial_input = spatial_input
        self.spec = dict(mode=mode, channels=channels, hidden_dim=hidden_dim,
                         time_dim=time_dim, pool_size=pool_size)
        if spatial_input != 'highpass':
            self.spec['spatial_input'] = spatial_input
        if mode in ('global', 'dual_static', 'tafdc'):
            self.global_branch = nn.Sequential(nn.Linear(2 * channels, hidden_dim),
                                               nn.SiLU(), nn.Linear(hidden_dim, 2 * channels))
            self._zero(self.global_branch[-1])
        if mode in ('spatial', 'dual_static', 'tafdc'):
            self.spatial_branch = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                nn.SiLU(), nn.Conv2d(channels, 2 * channels, 1))
            self._zero(self.spatial_branch[-1])
        if mode == 'tafdc':
            self.time_gate = nn.Sequential(nn.Linear(time_dim, hidden_dim), nn.SiLU(),
                                           nn.Linear(hidden_dim, 2), nn.Sigmoid())
        elif mode != 'baseline':
            self.gate_logits = nn.Parameter(torch.zeros(2 if mode == 'dual_static' else 1))

    @staticmethod
    def _zero(layer):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)

    def forward(self, feature, t, return_deltas=False, return_visualization=False):
        if return_deltas and return_visualization:
            raise ValueError('Choose either return_deltas or return_visualization')
        if self.mode == 'baseline':
            if return_visualization:
                return feature, {
                    'highpass_residual': None,
                    'spatial_input': None,
                    'spatial_effect': None,
                    'spatial_gate': None,
                    'global_delta': None,
                    'spatial_delta': None,
                }
            if return_deltas:
                return feature, None, None
            return feature
        if feature.ndim != 4 or feature.shape[1] != self.channels:
            raise ValueError(f'Expected B x {self.channels} x H x W condition')
        if t.ndim != 1 or t.shape[0] != feature.shape[0] or t.device != feature.device:
            raise ValueError('Timesteps must have shape [B] on the condition device')
        if self.mode == 'tafdc':
            # Same sinusoidal function and raw diffusion timestep convention as LRDM.
            embedding = get_timestep_embedding(t, self.time_dim).to(feature.dtype)
            gates = self.time_gate(embedding).to(feature.dtype)
        else:
            gates = self.gate_logits.sigmoid().expand(feature.shape[0], -1).to(feature.dtype)
        result = feature
        global_delta = None
        spatial_delta = None
        highpass_residual = None
        spatial_branch_input = None
        spatial_effect = None
        spatial_gate = None
        if hasattr(self, 'global_branch'):
            # Accumulate half-precision statistics in fp32; epsilon keeps constant
            # features differentiable (including 1x1 spatial maps).
            stats = feature.float() if feature.dtype in (torch.float16, torch.bfloat16) else feature
            variance, mean = torch.var_mean(stats, dim=(-2, -1), unbiased=False)
            stats = torch.cat((mean, (variance + 1e-6).sqrt()), dim=1).to(feature.dtype)
            gamma, beta = self.global_branch(stats).to(feature.dtype).chunk(2, dim=1)
            global_delta = gamma[:, :, None, None] * feature + beta[:, :, None, None]
            result = result + gates[:, 0, None, None, None] * global_delta
        if hasattr(self, 'spatial_branch'):
            smooth = F.avg_pool2d(feature, self.pool_size, stride=1,
                                  padding=self.pool_size // 2, count_include_pad=False)
            highpass_residual = feature - smooth
            spatial_branch_input = (
                highpass_residual if self.spatial_input == 'highpass' else feature
            )
            gamma, beta = self.spatial_branch(spatial_branch_input).to(feature.dtype).chunk(2, dim=1)
            index = 1 if self.mode in ('dual_static', 'tafdc') else 0
            spatial_delta = gamma * feature + beta
            spatial_gate = gates[:, index, None, None, None]
            spatial_effect = spatial_gate * spatial_delta
            result = result + spatial_effect
        if return_visualization:
            return result, {
                'highpass_residual': highpass_residual,
                'spatial_input': spatial_branch_input,
                'spatial_effect': spatial_effect,
                'spatial_gate': spatial_gate,
                'global_delta': global_delta,
                'spatial_delta': spatial_delta,
            }
        if return_deltas:
            return result, global_delta, spatial_delta
        return result
