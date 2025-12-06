import torch
import torch.distributions as td
import numpy as np
from model.model_utils import to_one_hot


class GMM2D(td.Distribution):
    def __init__(self, log_pis, mus, log_sigmas, corrs):
        super(GMM2D, self).__init__(
            batch_shape=log_pis.shape[:-1], event_shape=log_pis.shape[-1:], validate_args=False
        )
        self.components = log_pis.shape[-1]
        self.dimensions = 2
        self.device = log_pis.device

        log_pis = torch.clamp(log_pis, min=-1e5)
        self.log_pis = log_pis - torch.logsumexp(log_pis, dim=-1, keepdim=True)
        self.mus = self.reshape_to_components(mus)  # [..., N, 2]
        self.log_sigmas = self.reshape_to_components(log_sigmas)  # [..., N, 2]
        self.sigmas = torch.exp(self.log_sigmas)  # [..., N, 2]
        self.one_minus_rho2 = 1 - corrs**2
        self.one_minus_rho2 = torch.clamp(self.one_minus_rho2, min=1e-5, max=1)
        self.corrs = corrs  # [..., N]

        # Adjust dimensions for L1 and L2
        L1 = torch.stack(
            [self.sigmas[..., 0], torch.zeros_like(self.sigmas[..., 0])], dim=-1
        )  # [..., N, 2]
        L2 = torch.stack(
            [
                self.sigmas[..., 1] * self.corrs,
                self.sigmas[..., 1] * torch.sqrt(self.one_minus_rho2),
            ],
            dim=-1,
        )  # [..., N, 2]

        # Concatenate L1 and L2 to form L with shape [..., N, 2, 2]
        self.L = torch.stack([L1, L2], dim=-2)

        self.pis_cat_dist = td.Categorical(logits=log_pis)

    @classmethod
    def from_log_pis_mus_cov_mats(cls, log_pis, mus, cov_mats):
        corrs_sigma12 = cov_mats[..., 0, 1]
        sigma_1 = torch.clamp(cov_mats[..., 0, 0], min=1e-8)
        sigma_2 = torch.clamp(cov_mats[..., 1, 1], min=1e-8)
        sigmas = torch.stack([torch.sqrt(sigma_1), torch.sqrt(sigma_2)], dim=-1)
        log_sigmas = torch.log(sigmas)
        corrs = corrs_sigma12 / (torch.prod(sigmas, dim=-1))
        return cls(log_pis, mus, log_sigmas, corrs)

    def rsample(self, sample_shape=torch.Size()):
        """
        Generates a sample_shape shaped reparameterized sample or sample_shape
        shaped batch of reparameterized samples if the distribution parameters
        are batched.

        :param sample_shape: Shape of the samples
        :return: Samples from the GMM.
        """
        mvn_samples = (self.mus +
                       torch.squeeze(
                           torch.matmul(self.L,
                                        torch.unsqueeze(
                                            torch.randn(size=sample_shape + self.mus.shape, device=self.device),
                                            dim=-1)
                                        ),
                           dim=-1))
        component_cat_samples = self.pis_cat_dist.sample(sample_shape)
        selector = torch.unsqueeze(to_one_hot(component_cat_samples, self.components), dim=-1)
        return torch.sum(mvn_samples*selector, dim=-2)

    def log_prob(self, value):
        r"""
        Calculates the log probability of a value using the PDF for bivariate normal distributions:

        .. math::
            f(x | \mu, \sigma, \rho)={\frac {1}{2\pi \sigma _{x}\sigma _{y}{\sqrt {1-\rho ^{2}}}}}\exp
            \left(-{\frac {1}{2(1-\rho ^{2})}}\left[{\frac {(x-\mu _{x})^{2}}{\sigma _{x}^{2}}}+
            {\frac {(y-\mu _{y})^{2}}{\sigma _{y}^{2}}}-{\frac {2\rho (x-\mu _{x})(y-\mu _{y})}
            {\sigma _{x}\sigma _{y}}}\right]\right)

        :param value: The log probability density function is evaluated at those values.
        :return: Log probability
        """
        # x: [..., 2]
        value = torch.unsqueeze(value, dim=-3)       # [..., 1, 2]
        dx = value - self.mus                       # [..., N, 2]

        exp_nominator = ((torch.sum((dx/self.sigmas)**2, dim=-1)  # first and second term of exp nominator
                          - 2*self.corrs*torch.prod(dx, dim=-1)/torch.prod(self.sigmas, dim=-1)))    # [..., N]

        component_log_p = -(2*np.log(2*np.pi)
                            + torch.log(self.one_minus_rho2)
                            + 2*torch.sum(self.log_sigmas, dim=-1)
                            + exp_nominator/self.one_minus_rho2) / 2

        return torch.logsumexp(self.log_pis + component_log_p, dim=-1)

    def get_for_node_at_time(self, n, t):
        return self.__class__(self.log_pis[:, n:n+1, t:t+1], self.mus[:, n:n+1, t:t+1],
                              self.log_sigmas[:, n:n+1, t:t+1], self.corrs[:, n:n+1, t:t+1])

    def mode(self):
        """
        Calculates the mode of the GMM by calculating probabilities of a 2D mesh grid
        with adaptive resolution and chunked processing.
        """
        if self.mus.shape[-2] > 1:
            samp, bs, time, comp, _ = self.mus.shape
            assert samp == 1, "For taking the mode only one sample makes sense."
            mode_node_list = []

            # Add memory tracking
            print(f"Initial GPU memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")

            for n in range(bs):
                mode_t_list = []
                for t in range(time):
                    nt_gmm = self.get_for_node_at_time(n, t)

                    # Calculate bounds
                    x_min = self.mus[:, n, t, :, 0].min()
                    x_max = self.mus[:, n, t, :, 0].max()
                    y_min = self.mus[:, n, t, :, 1].min()
                    y_max = self.mus[:, n, t, :, 1].max()

                    # Calculate adaptive step size based on range
                    x_range = x_max - x_min
                    y_range = y_max - y_min
                    # Use fewer points for larger ranges to maintain reasonable memory usage
                    points_per_dim = max(20, min(50, int(100 / max(x_range, y_range))))

                    print(f"Grid points per dimension: {points_per_dim}")

                    # Create grid with adaptive resolution
                    x = torch.linspace(x_min, x_max, points_per_dim, device=self.device)
                    y = torch.linspace(y_min, y_max, points_per_dim, device=self.device)
                    grid_x, grid_y = torch.meshgrid(x, y)
                    search_grid = torch.stack(
                        [grid_x.reshape(-1), grid_y.reshape(-1)], dim=1
                    )

                    print(f"Search grid created, shape: {search_grid.shape}")
                    print(
                        f"Memory after grid creation: {torch.cuda.memory_allocated()/1e9:.2f} GB"
                    )

                    # Process the grid in chunks to avoid OOM
                    chunk_size = 1000
                    max_ll_score = float("-inf")
                    best_point = None

                    for i in range(0, search_grid.shape[0], chunk_size):
                        chunk = search_grid[i : i + chunk_size]
                        ll_score_chunk = nt_gmm.log_prob(chunk)

                        # Update best point if necessary
                        max_score_chunk = torch.max(ll_score_chunk)
                        if max_score_chunk > max_ll_score:
                            max_ll_score = max_score_chunk
                            best_point = chunk[torch.argmax(ll_score_chunk)]

                        # Clear unnecessary tensors
                        del ll_score_chunk
                        torch.cuda.empty_cache()

                    mode_t_list.append(best_point)
                    print(
                        f"Memory after time step {t}: {torch.cuda.memory_allocated()/1e9:.2f} GB"
                    )

                mode_node_list.append(torch.stack(mode_t_list, dim=0))
                torch.cuda.empty_cache()

            return torch.stack(mode_node_list, dim=0).unsqueeze(dim=0)
        return torch.squeeze(self.mus, dim=-2)

    def reshape_to_components(self, tensor):
        if len(tensor.shape) >= 5:  # Already reshaped
            return tensor
        
        # Check if the last dimension matches the expected size
        expected_size = self.components * self.dimensions
        if tensor.shape[-1] != expected_size:
            raise ValueError(
                f"Cannot reshape tensor of shape {tensor.shape} to "
                f"[..., {self.components}, {self.dimensions}]. "
                f"Last dimension ({tensor.shape[-1]}) must equal {expected_size}."
            )
        
        # Perform reshaping
        return torch.reshape(tensor, list(tensor.shape[:-1]) + [self.components, self.dimensions])


    def get_covariance_matrix(self):
        cov = self.corrs * torch.prod(self.sigmas, dim=-1)
        E = torch.stack([torch.stack([self.sigmas[..., 0]**2, cov], dim=-1),
                         torch.stack([cov, self.sigmas[..., 1]**2], dim=-1)],
                        dim=-2)
        return E
