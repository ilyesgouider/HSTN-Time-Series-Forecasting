import torch
import torch.nn as nn

# ============================================================
# REVERSIBLE INSTANCE NORMALIZATION (RevIN)
# ============================================================
class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, 1, num_features))
        self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x, mode="norm"):
        if mode == "norm":
            self._get_statistics(x)
            return ((x - self.mean) / self.stdev) * self.weight + self.bias
        else:
            return (
                (x - self.bias) / (self.weight + self.eps) * self.stdev
                + self.mean
            )

    def _get_statistics(self, x):
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.stdev = torch.sqrt(
            x.var(dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()

# ============================================================
# SERIES DECOMPOSITION MODULE
# ============================================================
class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.avg = nn.AvgPool1d(
            kernel_size=kernel_size, stride=1, padding=kernel_size // 2
        )

    def forward(self, x):
        x_permuted = x.permute(0, 2, 1)
        trend = self.avg(x_permuted)
        trend = trend.permute(0, 2, 1)
        residual = x - trend
        return residual, trend

# ============================================================
# SELECTIVE STATE SPACE MODEL (Selective SSM)
# ============================================================
class SelectiveSSM(nn.Module):
    def __init__(self, dim, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.dt_proj = nn.Linear(dim, d_state)
        self.A = nn.Parameter(torch.ones(d_state) * -0.5)
        self.B = nn.Linear(dim, d_state)
        self.C = nn.Linear(d_state, dim)

    def forward(self, x):
        B, L, D = x.shape
        dt = torch.sigmoid(self.dt_proj(x))
        dA = torch.exp(self.A * dt)
        u = self.B(x)

        dB = (1 - dA) * u
        dA_cum = torch.cumprod(dA, dim=1)
        h = torch.cumsum(dB / (dA_cum + 1e-7), dim=1) * dA_cum
        return self.C(h)

# ============================================================
# MULTI-SCALE CONVOLUTION MODULE
# ============================================================
class MultiScaleConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv1d(
            dim, dim, kernel_size=3, padding=1, groups=dim
        )
        self.conv2 = nn.Conv1d(
            dim, dim, kernel_size=5, padding=4, dilation=2, groups=dim
        )
        self.norm = nn.GroupNorm(4, dim)

    def forward(self, x):
        res = x
        x = x.transpose(1, 2)
        out = self.conv1(x) + self.conv2(x)
        out = self.norm(out)
        out = out.transpose(1, 2)
        return out + res

# ============================================================
# HSTN BLOCK
# ============================================================
class HSTNBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.ssm = SelectiveSSM(dim)
        self.cnn = MultiScaleConv(dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        self.trust_gate = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, 2)
        )

        self.gamma1 = nn.Parameter(1e-2 * torch.ones(dim))
        self.gamma2 = nn.Parameter(1e-2 * torch.ones(dim))

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x_s, x_t):
        out_ssm = self.ssm(x_s)
        out_cnn = self.cnn(x_t)

        gate = self.trust_gate(x_s.mean(dim=1))
        w = torch.softmax(gate, dim=-1).view(-1, 1, 1, 2)

        fused = w[..., 0] * out_ssm + w[..., 1] * out_cnn
        x = self.norm1(x_s + self.gamma1 * self.dropout(fused))
        x = self.norm2(x + self.gamma2 * self.ffn(x))
        return x

# ============================================================
# HSTN MODEL
# ============================================================
class HSTN(nn.Module):
    def __init__(
        self,
        input_len,
        output_len,
        input_dim,
        d_model,
        n_layers,
        patch_len=16,
        stride=8,
    ):
        super().__init__()
        self.input_len = input_len
        self.output_len = output_len
        self.input_dim = input_dim
        self.patch_len = patch_len
        self.stride = stride

        self.revin = RevIN(input_dim)
        self.decomp = SeriesDecomp(kernel_size=25)

        self.s_embed = nn.Linear(patch_len * input_dim, d_model)
        self.t_embed = nn.Linear(patch_len * input_dim, d_model)

        self.blocks = nn.ModuleList([HSTNBlock(d_model) for _ in range(n_layers)])
        self.num_patches = (input_len - patch_len) // stride + 1
        self.head = nn.Linear(self.num_patches * d_model, output_len * input_dim)

    def forward(self, x):
        B, T, D = x.shape
        x = self.revin(x, mode="norm")
        seasonal, trend = self.decomp(x)

        s_patches = (
            seasonal.unfold(dimension=1, size=self.patch_len, step=self.stride)
            .reshape(B, -1, self.patch_len * D)
        )
        t_patches = (
            trend.unfold(dimension=1, size=self.patch_len, step=self.stride)
            .reshape(B, -1, self.patch_len * D)
        )

        enc_s = self.s_embed(s_patches)
        enc_t = self.t_embed(t_patches)

        for block in self.blocks:
            enc_s = block(enc_s, enc_t)

        out = enc_s.reshape(B, -1)
        out = self.head(out).reshape(B, self.output_len, D)
        out = self.revin(out, mode="denorm")
        return out