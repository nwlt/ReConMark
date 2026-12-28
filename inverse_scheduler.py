"""Inverse Euler scheduler for Flow Matching pipelines."""

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin


class FlowMatchEulerDiscreteInverseScheduler(SchedulerMixin, ConfigMixin):
    """Integrate a Flow Matching trajectory from data back toward noise."""

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        sigma_min: float = 0.0,
        sigma_max: float = 1.0,
    ):
        self.timesteps = None
        self._sigma_min = sigma_min
        self._sigma_max = sigma_max

    @property
    def sigma_min(self):
        """Return the lower sigma bound."""
        return self._sigma_min

    @property
    def sigma_max(self):
        """Return the upper sigma bound."""
        return self._sigma_max

    def set_timesteps(self, num_inference_steps, device, strength=1.0):
        """Create a descending normalized timestep and sigma schedule."""
        self.num_inference_steps = num_inference_steps
        dt = 1.0 / num_inference_steps
        self.timesteps = torch.linspace(1.0 - dt, 0.0, num_inference_steps, device=device)
        self.sigmas = self.timesteps * (self._sigma_max - self._sigma_min) + self._sigma_min

    def step(self, model_output, timestep, sample, return_dict=True):
        """Advance one inverse Euler step along the predicted vector field."""
        dt = 1.0 / self.num_inference_steps
        prev_sample = sample - model_output * dt
        if return_dict:
            from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
                FlowMatchEulerDiscreteSchedulerOutput,
            )
            return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)
        return (prev_sample,)

    def scale_model_input(self, sample, timestep):
        """Return model inputs without scheduler-specific scaling."""
        return sample

    def scale_noise(self, sample, timestep, noise):
        """Return the supplied noise for scheduler API compatibility."""
        return noise

    def init_noise_sigma(self):
        """Return the sigma used to initialize latent noise."""
        return self._sigma_max

    def __len__(self):
        return self.num_inference_steps
