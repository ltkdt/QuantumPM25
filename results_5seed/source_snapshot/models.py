"""Five-qubit state-vector models. Qubit 0 is the most significant bit."""
import itertools
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
VARIANTS = ('ry', 'no_cnot', 'z_only', 'ry_rz', 'rz_only')
LABELS = dict(ry='AmpVQC', no_cnot='AmpVQC-NoCNOT', z_only='AmpVQC-Zonly',
              ry_rz='AmpVQC-RYRZ', rz_only='AmpVQC-RZonly')


def set_seed(seed, threads=1):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def ry(psi, angle, q):
    p = psi.movedim(q + 1, -1)
    a, b = p[..., 0], p[..., 1]
    c, s = torch.cos(angle / 2), torch.sin(angle / 2)
    return torch.stack((c*a - s*b, s*a + c*b), -1).movedim(-1, q + 1)


def rz(psi, angle, q):
    p = psi.movedim(q + 1, -1)
    phases = torch.stack((torch.exp(-0.5j*angle), torch.exp(0.5j*angle)))
    return (p*phases).movedim(-1, q + 1)


def cnot(psi, control, target):
    p = psi.movedim((control + 1, target + 1), (-2, -1))
    p = torch.stack((p[..., 0, :], p[..., 1, :].flip(-1)), -2)
    return p.movedim((-2, -1), (control + 1, target + 1))


class VQC(torch.nn.Module):
    def __init__(self, layers=7, variant='ry', seed=0):
        super().__init__()
        if variant not in VARIANTS or layers < 1:
            raise ValueError('Unknown variant or invalid depth')
        self.layers, self.variant = int(layers), variant
        # Match the original pipeline's lift and RY initialization.
        g = torch.Generator().manual_seed(seed)
        self.lift = torch.nn.Linear(20, 32)
        torch.nn.init.normal_(self.lift.weight, 0, .3, generator=g)
        torch.nn.init.zeros_(self.lift.bias)
        with torch.no_grad():
            self.lift.bias[0] = 1.
        self.theta = torch.nn.Parameter(.1*torch.randn(layers, 5, generator=g))
        if variant == 'ry_rz':
            self.phi = torch.nn.Parameter(.1*torch.randn(layers, 5, generator=g))
        bits = torch.tensor([[(i >> (4-q)) & 1 for q in range(5)] for i in range(32)])
        z = (1-2*bits).to(torch.float64)
        pairs = list(itertools.combinations(range(5), 2))
        obs = z if variant == 'z_only' else torch.cat(
            [z, torch.stack([z[:, i]*z[:, j] for i, j in pairs], 1)], 1)
        self.register_buffer('obs', obs)
        self.head = torch.nn.Linear(obs.shape[1], 1)

    def state(self, x):
        h = self.lift(x)
        norm = h.norm(dim=1, keepdim=True)
        # A zero lift has no amplitude encoding. Use |00000> in that rare case.
        fallback = torch.zeros_like(h)
        fallback[:, 0] = 1
        psi = torch.where(norm > 1e-12, h/norm.clamp_min(1e-12), fallback)
        if self.variant in ('ry_rz', 'rz_only'):
            psi = psi.to(torch.complex128)
        psi = psi.reshape(-1, 2, 2, 2, 2, 2)
        for l in range(self.layers):
            for q in range(5):
                if self.variant != 'rz_only':
                    psi = ry(psi, self.theta[l, q], q)
                if self.variant == 'ry_rz':
                    psi = rz(psi, self.phi[l, q], q)
                elif self.variant == 'rz_only':
                    psi = rz(psi, self.theta[l, q], q)
            if self.variant != 'no_cnot':
                for q in range(5):
                    psi = cnot(psi, q, (q+1) % 5)
        return psi.reshape(-1, 32)

    def quantum_features(self, x):
        p = self.state(x).abs().square()
        return p @ self.obs

    def forward(self, x):
        return self.head(self.quantum_features(x)).squeeze(1)


class MLP(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(20, 32), torch.nn.Tanh(),
                                      torch.nn.Linear(32, 15), torch.nn.Tanh(),
                                      torch.nn.Linear(15, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
