"""
This module provides tools to simulate Stochastic Differential Equations (SDEs) using explicit and implicit schemes. 
It includes functionality to generate trajectories based on specified models, potentials, internal energies, and interactions. 
The simulations are performed using PyTorch, which enables efficient computations and automatic differentiation.

Classes
-----------
- ``SDESimulator``
    Simulates SDEs using an explicit scheme, allowing for the application of potential, internal energy, and interaction 
    components. The class supports forward sampling of trajectories based on the initial condition and a random seed.

- ``SDESimulatorImplicitTime``
    Simulates SDEs using implicit time-stepping methods. This class is designed to handle time-varying potentials 
    and performs fixed-point iterations to account for implicit dynamics. It supports forward sampling similar to ``SDESimulator``.

Functions
-------------
- ``get_SDE_predictions``
    A helper function to choose between explicit and implicit SDE simulators based on the model type and return 
    the simulated trajectories.

References
----------
- PyTorch: https://pytorch.org/
- Stochastic Differential Equations (SDE): https://en.wikipedia.org/wiki/Stochastic_differential_equation
"""

import torch
from torch import nn
from typing import Callable, Union

def _pad_tensor_dim(tensor: torch.Tensor, target_size: int, start_dim: int) -> torch.Tensor:
    """
    Unsqueezes the tensor to ensure it has the specified target size.
    If the tensor already has the target size, it is returned unchanged.
    """
    while tensor.dim() < target_size:
        tensor = tensor.unsqueeze(start_dim)
    if tensor.dim() > target_size:
        raise ValueError(f"Tensor has more dimensions than the target size {target_size}.")
    return tensor

def get_SDE_predictions(
    model: str,
    dt: float,
    n_timesteps: int,
    start_timestep: int,
    potential: Union[bool, Callable[[torch.Tensor], torch.Tensor]],
    internal: Union[bool, Callable[[torch.Tensor], torch.Tensor], float],
    interaction: Union[bool, Callable[[torch.Tensor], torch.Tensor]],
    seed: int,
    init_pp: torch.Tensor
) -> torch.Tensor:
    """
    Get predictions from a Stochastic Differential Equation (SDE) simulator based on the specified model type.

    Depending on the model type, it selects the appropriate SDE simulator (`SDESimulator` or `SDESimulatorImplicitTime`)
    and performs forward sampling to generate predictions.

    Parameters
    ----------
    model : str
        The name of the model to use for simulation. If 'jkonet-star-time-potential' is specified,
        `SDESimulatorImplicitTime` is used; otherwise, `SDESimulator` is used.
    dt : float
        The timestep size for the SDE simulation.
    n_timesteps : int
        The total number of timesteps to simulate.
    start_timestep : int
        The initial timestep index for the simulation.
    potential : Union[bool, Callable[[torch.Tensor], torch.Tensor]]
        If `True`, a potential function is used in the simulation. If a callable is provided, it should accept
        a PyTorch tensor as input and return the potential. If `False`, no potential is applied.
    internal : Union[bool, Callable[[torch.Tensor], torch.Tensor], float]
        If a float, represents the internal energy scale used in the simulation. If a callable is provided, it should
        accept a PyTorch tensor, returning the internal component. If `False`, no internal component is used.
    interaction : Union[bool, Callable[[torch.Tensor], torch.Tensor]]
        If `True`, an interaction function is used in the simulation. If a callable is provided, it should accept
        a PyTorch tensor as input and return the interaction component. If `False`, no interaction is applied.
    seed : int
        A random seed used for stochastic processes in the SDE simulation.
    init_pp : torch.Tensor
        The initial state for the simulation, typically a PyTorch tensor representing the starting point of the system.

    Returns
    -------
    torch.Tensor
        A tensor representing the simulated trajectories of the system, with shape (n_timesteps + 1, ...),
        where the first dimension corresponds to the timesteps and the remaining dimensions correspond
        to the state variables of the system.
    """
    torch.manual_seed(seed)
    if model == 'jkonet' or model == 'ae_jko_mr':
        sde = SDESimulatorExplicitTime
    else:
        sde = SDESimulator
    return sde(dt, n_timesteps, start_timestep, potential, internal, interaction).forward_sampling(init_pp)


class SDESimulator:
    """
    Simulator for Stochastic Differential Equations (SDEs) with an explicit scheme.
    """
    def __init__(
            self, 
            dt: float,
            n_timesteps: int,
            start_timestep: int,
            potential: Union[bool, Callable[[torch.Tensor], torch.Tensor]],
            internal: Union[bool, Callable[[torch.Tensor], torch.Tensor], float],
            interaction: Union[bool, Callable[[torch.Tensor], torch.Tensor]]):

        self.dt = dt
        self.n_timesteps = n_timesteps
        self.sqrt_dt = (2 * dt) ** 0.5

        self.potential_component = lambda pp: torch.zeros_like(pp)
        self.internal_component = lambda pp: torch.zeros_like(pp)
        self.interaction_component = lambda pp: torch.zeros_like(pp)

        if potential:
            def potential_grad(x):
                x.requires_grad_(True)
                grad = torch.autograd.grad(potential(x).sum(), x, create_graph=True)[0]
                x.requires_grad_(False)
                return grad

            self.potential_component = lambda pp: -potential_grad(pp) * dt

        if internal:
            if not isinstance(internal, float):
                raise NotImplementedError(
                    'Generic internal energies not implemented yet.')
            
            self.internal_component = lambda pp: -torch.sqrt(torch.abs(torch.tensor(internal))) * torch.randn_like(pp) * self.sqrt_dt

        if callable(interaction):
            def interaction_grad(x):
                x.requires_grad_(True)
                grad = torch.autograd.grad(interaction(x).sum(), x, create_graph=True)[0]
                x.requires_grad_(False)
                return grad

            def get_interaction_component(pp):
                return lambda p: torch.mean(-interaction_grad(p - pp), dim=0)

            self.interaction_component = lambda pp: torch.stack([get_interaction_component(pp)(p) for p in pp]) * dt

    def forward_sampling(self, init: torch.Tensor) -> torch.Tensor:
        """
        Performs forward sampling of the SDE from the initial condition.
        """
        pp = init.clone()
        trajectories = [pp]
        for _ in range(self.n_timesteps):
            pp = pp + self.potential_component(pp) + self.internal_component(pp) + self.interaction_component(pp)
            trajectories.append(pp)
        return torch.stack(trajectories)


class SDESimulatorImplicitTime:
    """
    Simulator for Stochastic Differential Equations (SDEs) using implicit methods.
    """
    def __init__(
            self,
            dt: Union[float, torch.Tensor],
            n_timesteps: int,
            start_timestep: Union[int, torch.Tensor],
            potential: Union[bool, Callable[[torch.Tensor], torch.Tensor]],
            internal: Union[bool, Callable[[torch.Tensor], torch.Tensor], float],
            interaction: Union[bool, Callable[[torch.Tensor], torch.Tensor]]):
        self.dt = dt
        self.n_timesteps = n_timesteps
        self.start_timestep = start_timestep
        self.potential = potential
        self.sqrt_dt = (2 * dt) ** 0.5

    def potential_component_implicit(self, pp: torch.Tensor, t_array: torch.Tensor, idx=None) -> torch.Tensor:
        """
        Computes the implicit potential component using fixed-point iterations (Implicit Euler method).
        """
        if self.potential:
            def fixed_point_iteration(x, pp, t_array):
                # Ensure x is a leaf tensor with requires_grad=True
                if not x.requires_grad:
                    x = x.detach().clone().requires_grad_(True)
                if not t_array.requires_grad:
                    t_array = t_array.detach().clone().requires_grad_(True)
                
                potential_val = self.potential(t_array, x)
                # If potential_val is not scalar, sum to get a scalar for grad
                if potential_val.numel() > 1:
                    potential_val = potential_val.sum() 

                gradient = torch.autograd.grad(potential_val, x, create_graph=False)[0]
                # Explicitly disable gradient tracking after computation
                if isinstance(self.dt, torch.Tensor):
                    assert idx is not None, "Index must be provided when dt is a tensor."
                    gradient = gradient * _pad_tensor_dim(self.dt[:, idx], gradient.dim(), -1)  # Adjust gradient scaling for each batch
                    return pp - gradient
                return pp - gradient * self.dt

            x = pp.clone()
            for _ in range(50):  # Perform fixed-point iterations
                x = fixed_point_iteration(x, pp, t_array).detach()  # Detach to reduce memory usage

            return x - pp
        else:
            return torch.zeros_like(pp)

    def forward_sampling(self, init: torch.Tensor) -> torch.Tensor:
        """
        Performs forward sampling of the SDE from the initial condition.
        """
        pp = init.clone()
        trajectories = [pp.detach().clone()]  # Detach and clone to avoid keeping computation graph
        if isinstance(self.dt, torch.Tensor):
            for i in range(self.n_timesteps):
                # Sum the time steps to get the current time
                t = self.start_timestep + torch.sum(self.dt[:, :i+1], dim=1)# if i > 0 else self.start_timestep
                if isinstance(t, int):
                    t = torch.full((pp.shape[0],), t, dtype=pp.dtype, device=pp.device)
                # breakpoint()
                # Match dtype and device of pp
                t_array = t.to(pp.device).type(pp.dtype)
                pp = pp + self.potential_component_implicit(pp, t_array, i)
                trajectories.append(pp.detach().clone())
        else:
            for i in range(self.start_timestep, self.start_timestep + self.n_timesteps):
                t_array = torch.full((pp.shape[0],), i, dtype=pp.dtype, device=pp.device) * self.dt
                pp = pp + self.potential_component_implicit(pp, t_array)
                trajectories.append(pp.detach().clone())  # Detach and clone to reduce memory usage
        return torch.stack(trajectories).permute(1, 0, 2)  # Permute to match the expected output shape

class SDESimulatorExplicitTime:
    """
    Simulator for Stochastic Differential Equations (SDEs) using the explicit Euler method.
    """
    def __init__(
            self,
            dt: Union[float, torch.Tensor],
            n_timesteps: int,
            start_timestep: Union[int, torch.Tensor],
            potential: Union[bool, Callable[[torch.Tensor], torch.Tensor]],
            internal: Union[bool, Callable[[torch.Tensor], torch.Tensor], float],
            interaction: Union[bool, Callable[[torch.Tensor], torch.Tensor]]):
        self.dt = dt
        self.n_timesteps = n_timesteps
        self.start_timestep = start_timestep
        self.potential = potential
        self.internal = internal
        self.interaction = interaction
        self.sqrt_dt = (2 * dt) ** 0.5

    def potential_component_explicit(self, pp: torch.Tensor, t_array: torch.Tensor, idx=None) -> torch.Tensor:
        """
        Computes the explicit potential component (Explicit Euler method).
        """
        if self.potential:
            pp = pp.detach().clone().requires_grad_(True)
            t_array = t_array.detach().clone().requires_grad_(True)
            potential_val = self.potential(t_array, pp)
            # if potential_val.numel() > 1:
            #     potential_val = potential_val.sum()
            gradient = torch.autograd.grad(potential_val, pp, create_graph=False, grad_outputs=torch.ones(pp.shape[0]).to(pp.device))[0]
           
            if isinstance(self.dt, torch.Tensor):
                assert idx is not None, "Index must be provided when dt is a tensor."
                gradient = gradient * _pad_tensor_dim(self.dt[:, idx], gradient.dim(), -1)
                return -gradient
            return -gradient * self.dt
        else:
            return torch.zeros_like(pp)

    def forward_sampling(self, init: torch.Tensor) -> torch.Tensor:
        """
        Performs forward sampling of the SDE from the initial condition using explicit Euler steps.
        """
        pp = init.clone()
        trajectories = [pp.detach().clone()]
        if isinstance(self.dt, torch.Tensor):
            for i in range(self.n_timesteps):
                t = self.start_timestep + torch.sum(self.dt[:, :i], dim=1)
                if isinstance(t, int):
                    t = torch.full((pp.shape[0],), t, dtype=pp.dtype, device=pp.device)
                t_array = t.to(pp.device).type(pp.dtype)
                delta = self.potential_component_explicit(pp, t_array, i)
              
                pp = pp + delta
                trajectories.append(pp.detach().clone())
        else:
            for i in range(self.start_timestep, self.start_timestep + self.n_timesteps):
                t_array = torch.full((pp.shape[0],), i, dtype=pp.dtype, device=pp.device) * self.dt
                delta = self.potential_component_explicit(pp, t_array)
                
                pp = pp + delta
                trajectories.append(pp.detach().clone())
        return torch.stack(trajectories).transpose(0, 1)