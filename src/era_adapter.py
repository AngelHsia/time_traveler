"""Zero-initialised era adapter for the ACE-Step 1.5 DiT (SURVEY6-CGPT; idea: SongEcho IA-EiLM, zero-init feature-wise modulation).
A condition vector z (B, 6) = dose * one-hot(decade) is mapped by a small shared network and one linear head per DiT layer (zero-initialised, so the adapted model equals the base model at initialisation and at dose 0) to (gamma, beta); the input of each layer's feed-forward block is modulated as x * (1 + gamma) + beta. mode 'static' replaces z by a constant vector (same parameters, no era information: capacity control).
Usage: ad = EraAdapter(decoder); ad.attach(decoder); ad.set_condition(z); (train or generate); ad.state_dict() holds the trainable weights."""
import torch, torch.nn as nn


class EraAdapter(nn.Module):
    def __init__(self, decoder, n_cond=6, emb=128, mode="era", site="mlp"):
        super().__init__()
        H = decoder.config.hidden_size; self.L = len(decoder.layers); self.mode = mode; self.n_cond = n_cond; self.site = site   # site: mlp (feed-forward input), cross (input of the cross-attention branch), both
        self.net = nn.Sequential(nn.Linear(n_cond, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.heads = nn.ModuleList([nn.Linear(emb, 2 * H) for _ in range(self.L)]) if site in ("mlp", "both") else nn.ModuleList()
        self.heads_c = nn.ModuleList([nn.Linear(emb, 2 * H) for _ in range(self.L)]) if site in ("cross", "both") else nn.ModuleList()
        for h in list(self.heads) + list(self.heads_c): nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        self.z = None; self._h = []

    def set_condition(self, z):
        self.z = z

    def _film(self, i, heads=None):
        heads = self.heads if heads is None else heads
        def pre(mod, args):
            if self.z is None: return None
            x = args[0]; z = self.z if self.mode == "era" else torch.ones_like(self.z) / self.n_cond
            z = z.to(self.net[0].weight.dtype)
            if z.shape[0] != x.shape[0]: z = z.expand(x.shape[0], -1)
            g, b = heads[i](self.net(z)).chunk(2, dim=-1)
            return ((x.float() * (1 + g.unsqueeze(1)) + b.unsqueeze(1)).to(x.dtype),) + tuple(args[1:])
        return pre

    def attach(self, decoder):
        self.detach()
        for i, layer in enumerate(decoder.layers):
            if self.site in ("mlp", "both"): self._h.append(layer.mlp.register_forward_pre_hook(self._film(i, self.heads)))
            if self.site in ("cross", "both") and hasattr(layer, "cross_attn"): self._h.append(layer.cross_attn.register_forward_pre_hook(self._film_kw(i), with_kwargs=True))
        return self

    def _film_kw(self, i):
        def pre(mod, args, kwargs):
            if self.z is None: return None
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]; z = self.z if self.mode == "era" else torch.ones_like(self.z) / self.n_cond
            z = z.to(self.net[0].weight.dtype)
            if z.shape[0] != x.shape[0]: z = z.expand(x.shape[0], -1)
            g, b = self.heads_c[i](self.net(z)).chunk(2, dim=-1); y = (x.float() * (1 + g.unsqueeze(1)) + b.unsqueeze(1)).to(x.dtype)
            if "hidden_states" in kwargs: kwargs = dict(kwargs); kwargs["hidden_states"] = y; return args, kwargs
            return (y,) + tuple(args[1:]), kwargs
        return pre

    def detach(self):
        for h in self._h: h.remove()
        self._h = []
