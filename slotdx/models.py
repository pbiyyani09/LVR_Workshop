"""SlotDx (iterative concept-slot head) and all comparison heads.

Every head consumes cached backbone tokens X [B, N, 384] and returns logits.
Iterative heads (SlotDx, SA, RG) also expose init/project/step/readout so the
analysis code can probe, swap and ablate the latent state between steps.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(d, ratio=4):
    return nn.Sequential(nn.Linear(d, d * ratio), nn.GELU(), nn.Linear(d * ratio, d))


class TokenProj(nn.Module):
    def __init__(self, din, d):
        super().__init__()
        self.lin, self.ln = nn.Linear(din, d), nn.LayerNorm(d)

    def forward(self, x):
        return self.ln(self.lin(x))


# ----------------------------------------------------------------------------- SlotDx

class StepBlock(nn.Module):
    """read (slot-competitive) -> concept graph (slot-slot attn + learned bias) -> glimpse (token-normalised)."""

    def __init__(self, K, D, heads=4, use_graph=True, use_glimpse=True, competitive=True, order="rgg",
                 gru_residual=True, dropout=0.0):
        super().__init__()
        self.K, self.D, self.h = K, D, heads
        self.gru_residual = gru_residual
        self.drop = nn.Dropout(dropout)
        self.use_graph, self.use_glimpse, self.competitive, self.order = use_graph, use_glimpse, competitive, order
        # read
        self.r_ln, self.r_q, self.r_k, self.r_v = nn.LayerNorm(D), nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.gru = nn.GRUCell(D, D)
        self.r_ln2, self.r_mlp = nn.LayerNorm(D), mlp(D)
        # concept graph
        if use_graph:
            self.g_ln, self.g_qkv, self.g_o = nn.LayerNorm(D), nn.Linear(D, 3 * D), nn.Linear(D, D)
            self.B = nn.Parameter(torch.zeros(K, K))
            self.g_ln2, self.g_mlp = nn.LayerNorm(D), mlp(D)
        # glimpse
        if use_glimpse:
            self.q_ln, self.q_q, self.q_k, self.q_v, self.q_o = (nn.LayerNorm(D), nn.Linear(D, D, bias=False),
                                                                 nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False), nn.Linear(D, D))
            self.q_ln2, self.q_mlp = nn.LayerNorm(D), mlp(D)

    def read(self, S, X):
        logits = self.r_q(self.r_ln(S)) @ self.r_k(X).transpose(1, 2) / math.sqrt(self.D)  # [B,K,N]
        A = logits.softmax(1) if self.competitive else logits.softmax(2)
        Abar = A / (A.sum(-1, keepdim=True) + 1e-8)
        U = Abar @ self.r_v(X)
        B, K, D = S.shape
        g = self.gru(U.reshape(-1, D), S.reshape(-1, D)).reshape(B, K, D)
        S = S + g if self.gru_residual else g
        return S + self.drop(self.r_mlp(self.r_ln2(S))), A

    def graph(self, S):
        B, K, D = S.shape
        q, k, v = self.g_qkv(self.g_ln(S)).reshape(B, K, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=self.B.to(q.dtype))
        S = S + self.drop(self.g_o(o.transpose(1, 2).reshape(B, K, D)))
        return S + self.drop(self.g_mlp(self.g_ln2(S)))

    def glimpse(self, S, X):
        G = (self.q_q(self.q_ln(S)) @ self.q_k(X).transpose(1, 2) / math.sqrt(self.D)).softmax(-1)  # [B,K,N]
        S = S + self.drop(self.q_o(G @ self.q_v(X)))
        return S + self.drop(self.q_mlp(self.q_ln2(S))), G

    def forward(self, S, X):
        A = G = None
        ops = {"r": lambda S: self.read(S, X), "g": lambda S: (self.graph(S), None) if self.use_graph else (S, None),
               "q": lambda S: self.glimpse(S, X) if self.use_glimpse else (S, None)}
        order = {"rgg": "rgq", "rqg": "rqg"}[self.order]
        for o in order:
            S, m = ops[o](S)
            if o == "r":
                A = m
            elif o == "q":
                G = m
        return S, A, G


class SlotDx(nn.Module):
    iterative = True

    def __init__(self, n_cls, din=384, K=8, T=3, D=256, heads=4, tied=True, use_graph=True, use_glimpse=True,
                 competitive=True, order="rgg", readout="linear", readout_hidden=512, gru_residual=True, dropout=0.0,
                 state_drop=0.0, token_keep=1.0, schedule="same", n_global=None):
        super().__init__()
        self.K, self.T, self.D = K, T, D
        # token schedule when the input is [global tokens | zoomed-quadrant tokens]:
        #   same   = every step reads all given tokens; global = every step reads the global tokens only;
        #   zoom   = step 1 reads the global tokens, later steps read CLS + the zoomed tokens (new evidence per step)
        self.schedule, self.n_global = schedule, n_global
        # training-only interventions that force later steps to re-read the image:
        # state_drop = dropout on the state carried into steps t>0; token_keep = fraction of patch tokens each step sees
        self.state_drop, self.token_keep = state_drop, token_keep
        self.proj = TokenProj(din, D)
        self.S0 = nn.Parameter(torch.randn(K, D) * D ** -0.5)
        mk = lambda: StepBlock(K, D, heads, use_graph, use_glimpse, competitive, order, gru_residual, dropout)
        self.steps = nn.ModuleList([mk()] if tied else [mk() for _ in range(T)])
        self.out_ln = nn.LayerNorm(D)
        if readout == "mlp":
            self.head = nn.Sequential(nn.Linear(K * D, readout_hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(readout_hidden, n_cls))
        else:
            self.head = nn.Linear(K * D, n_cls)

    def project(self, X):
        return self.proj(X)

    def init(self, B):
        return self.S0.unsqueeze(0).expand(B, -1, -1)

    def tokens_for_step(self, Xp, t):
        if self.schedule == "global" or (self.schedule == "zoom" and t == 0):
            return Xp[:, :self.n_global]
        if self.schedule == "zoom":
            return torch.cat([Xp[:, :1], Xp[:, self.n_global:]], 1)
        return Xp

    def step(self, S, Xp, t):
        return self.steps[t % len(self.steps)](S, self.tokens_for_step(Xp, t))

    def readout(self, S):
        return self.head(self.out_ln(S).flatten(1))

    def token_subset(self, Xp):
        """Random subset of patch tokens per sample (CLS always kept)."""
        B, N, D = Xp.shape
        n_keep = max(1, int(round((N - 1) * self.token_keep)))
        idx = torch.rand(B, N - 1, device=Xp.device).argsort(1)[:, :n_keep] + 1
        idx = torch.cat([torch.zeros(B, 1, dtype=idx.dtype, device=idx.device), idx], 1)
        return Xp.gather(1, idx[..., None].expand(-1, -1, D))

    def forward(self, X, return_all=False):
        Xp = self.project(X)
        S = self.init(len(X))
        states, As, Gs = [], [], []
        for t in range(self.T):
            if self.training and t > 0 and self.state_drop > 0:
                S = F.dropout(S, self.state_drop)
            Xt = self.tokens_for_step(Xp, t)
            Xt = self.token_subset(Xt) if self.training and self.token_keep < 1 else Xt
            S, A, G = self.steps[t % len(self.steps)](S, Xt)
            states.append(S); As.append(A)
            Gs.append(G if (self.token_keep >= 1 and self.schedule == "same") else None)  # diversity only when all steps see the same tokens
        out = self.readout(S)
        if return_all:
            return out, dict(states=states, A=As, G=Gs)
        return out


def diversity_loss(Gs):
    """Mean pairwise cosine overlap between time-averaged glimpse maps of different slots."""
    Gs = [g for g in Gs if g is not None]
    if not Gs:
        return torch.zeros(())
    G = torch.stack(Gs).mean(0)  # [B,K,N]
    G = F.normalize(G, dim=-1)
    sim = G @ G.transpose(1, 2)
    K = sim.shape[1]
    off = sim - torch.diag_embed(torch.diagonal(sim, dim1=1, dim2=2))
    return off.sum((1, 2)).mean() / (K * (K - 1))


# ----------------------------------------------------------------------------- external iterative baselines

class SlotAttention(nn.Module):
    """Locatello et al. 2020: exchangeable slots sampled from a learned Gaussian, softmax over slots,
    GRU + MLP update. Permutation-invariant readout (mean over slots)."""
    iterative = True

    def __init__(self, n_cls, din=384, K=8, T=3, D=256):
        super().__init__()
        self.K, self.T, self.D = K, T, D
        self.proj = TokenProj(din, D)
        self.mu = nn.Parameter(torch.randn(1, 1, D) * D ** -0.5)
        self.logsig = nn.Parameter(torch.zeros(1, 1, D))
        self.ln_s, self.q, self.k, self.v = nn.LayerNorm(D), nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.gru = nn.GRUCell(D, D)
        self.ln_m, self.mlp = nn.LayerNorm(D), mlp(D)
        self.out_ln, self.head = nn.LayerNorm(D), nn.Linear(D, n_cls)

    def project(self, X):
        return self.proj(X)

    def init(self, B):
        eps = torch.randn(B, self.K, self.D, device=self.mu.device)
        if not self.training:  # deterministic eval
            g = torch.Generator(device=self.mu.device).manual_seed(0)
            eps = torch.randn(B, self.K, self.D, device=self.mu.device, generator=g)
        return self.mu + self.logsig.exp() * eps

    def step(self, S, Xp, t):
        A = (self.q(self.ln_s(S)) @ self.k(Xp).transpose(1, 2) / math.sqrt(self.D)).softmax(1)
        U = (A / (A.sum(-1, keepdim=True) + 1e-8)) @ self.v(Xp)
        B, K, D = S.shape
        S = self.gru(U.reshape(-1, D), S.reshape(-1, D)).reshape(B, K, D)
        return S + self.mlp(self.ln_m(S)), A, A

    def readout(self, S):
        return self.head(self.out_ln(S).mean(1))

    def forward(self, X, return_all=False):
        Xp = self.project(X)
        S = self.init(len(X))
        states, As = [], []
        for t in range(self.T):
            S, A, _ = self.step(S, Xp, t)
            states.append(S); As.append(A)
        out = self.readout(S)
        return (out, dict(states=states, A=As, G=As)) if return_all else out


class RecurrentGlimpse(nn.Module):
    """Single latent state h updated by multi-head soft attention over tokens for T steps (GRU update)."""
    iterative = True

    def __init__(self, n_cls, din=384, T=3, D=512, heads=8):
        super().__init__()
        self.T, self.D, self.h = T, D, heads
        self.proj = TokenProj(din, D)
        self.h0 = nn.Parameter(torch.zeros(1, 1, D))
        self.ln, self.q, self.k, self.v = nn.LayerNorm(D), nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.gru = nn.GRUCell(D, D)
        self.ln_m, self.mlp = nn.LayerNorm(D), mlp(D)
        self.out_ln, self.head = nn.LayerNorm(D), nn.Linear(D, n_cls)

    def project(self, X):
        return self.proj(X)

    def init(self, B):
        return self.h0.expand(B, -1, -1)

    def step(self, S, Xp, t):
        B, N, D = Xp.shape
        H, dh = self.h, D // self.h
        q = self.q(self.ln(S)).reshape(B, 1, H, dh).transpose(1, 2)
        k = self.k(Xp).reshape(B, N, H, dh).transpose(1, 2)
        v = self.v(Xp).reshape(B, N, H, dh).transpose(1, 2)
        att = (q @ k.transpose(-1, -2) / math.sqrt(dh)).softmax(-1)  # [B,H,1,N]
        r = (att @ v).transpose(1, 2).reshape(B, D)
        S = self.gru(r, S.reshape(B, D)).reshape(B, 1, D)
        return S + self.mlp(self.ln_m(S)), None, att.squeeze(2)

    def readout(self, S):
        return self.head(self.out_ln(S).flatten(1))

    def forward(self, X, return_all=False):
        Xp = self.project(X)
        S = self.init(len(X))
        states = []
        for t in range(self.T):
            S, _, _ = self.step(S, Xp, t)
            states.append(S)
        out = self.readout(S)
        return (out, dict(states=states)) if return_all else out


# ----------------------------------------------------------------------------- non-iterative baselines

class MeanPool(nn.Module):  # B0
    iterative = False

    def __init__(self, n_cls, din=384):
        super().__init__()
        self.head = nn.Linear(din, n_cls)

    def forward(self, X):
        return self.head(X.mean(1))


class AttnPool(nn.Module):
    """B1 (hidden=None) / B2 parameter-matched (deep MLP after the pooled vector)."""
    iterative = False

    def __init__(self, n_cls, din=384, D=256, queries=1, heads=4, mlp_hidden=0, mlp_layers=0):
        super().__init__()
        self.proj = TokenProj(din, D)
        self.qry = nn.Parameter(torch.randn(1, queries, D) * D ** -0.5)
        self.attn = nn.MultiheadAttention(D, heads, batch_first=True)
        self.ln = nn.LayerNorm(D)
        self.ffn = mlp(D)
        layers, d = [], D * queries
        for _ in range(mlp_layers):
            layers += [nn.Linear(d, mlp_hidden), nn.GELU(), nn.LayerNorm(mlp_hidden)]
            d = mlp_hidden
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_cls)

    def forward(self, X):
        Xp = self.proj(X)
        q = self.qry.expand(len(X), -1, -1)
        z = q + self.attn(q, Xp, Xp, need_weights=False)[0]
        z = z + self.ffn(self.ln(z))
        return self.head(self.mlp(z.flatten(1)))


class AttentiveProbe(AttnPool):
    """Psomas et al. (ICLR'26)-style multi-query attentive probe: K learned queries, one cross-attention."""

    def __init__(self, n_cls, din=384, D=256, queries=8, heads=8):
        super().__init__(n_cls, din, D, queries, heads)


class TokenTransformer(nn.Module):
    """B2F / B2D: a non-iterative transformer over all tokens (compute scales with N), then attention pooling."""
    iterative = False

    def __init__(self, n_cls, din=384, D=128, L=2, heads=4, mlp_ratio=2, mlp_hidden=0, mlp_layers=0):
        super().__init__()
        self.proj = TokenProj(din, D)
        layer = nn.TransformerEncoderLayer(D, heads, D * mlp_ratio, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.pool = AttnPool(n_cls, D, D, 1, heads, mlp_hidden, mlp_layers)
        self.pool.proj = nn.Identity()

    def forward(self, X):
        return self.pool(self.enc(self.proj(X)))


# ----------------------------------------------------------------------------- unfrozen control

class BackboneTail(nn.Module):
    """Last DINOv2-S blocks + final norm, initialised from the pretrained backbone; consumes the residual
    stream cached after `start` blocks, so training it is identical to fine-tuning those blocks."""

    def __init__(self, img_size, start=10):
        super().__init__()
        import timm
        net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=img_size, num_classes=0)
        self.blocks, self.norm = net.blocks[start:], net.norm

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class Unfrozen(nn.Module):
    def __init__(self, tail, head):
        super().__init__()
        self.tail, self.head = tail, head
        self.iterative = getattr(head, "iterative", False)

    def readout(self, S):
        return self.head.readout(S)

    def forward(self, X, return_all=False):
        z = self.tail(X)
        return self.head(z, return_all=True) if return_all else self.head(z)


# ----------------------------------------------------------------------------- registry

def build(name, n_cls, **kw):
    kw = dict(kw)
    if name == "slotdx":
        return SlotDx(n_cls, **kw)
    if name == "b4":
        return SlotDx(n_cls, **{**kw, "T": 1})
    if name == "b3":
        return SlotDx(n_cls, **{**kw, "tied": False})
    if name == "sa":
        return SlotAttention(n_cls, **kw)
    if name == "rg":
        return RecurrentGlimpse(n_cls, **kw)
    if name == "b0":
        return MeanPool(n_cls)
    if name == "b1":
        return AttnPool(n_cls)
    if name == "ap":
        return AttentiveProbe(n_cls)
    if name == "b2":
        return AttnPool(n_cls, **kw)
    if name in ("b2f", "b2d"):
        return TokenTransformer(n_cls, **kw)
    raise ValueError(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def head_flops(m, n_tokens, din=384, device="cpu"):
    from torch.utils.flop_counter import FlopCounterMode
    m = m.to(device).eval()
    x = torch.zeros(1, n_tokens, din, device=device)
    with FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops()  # 2 x multiply-accumulates
