"""Train the zero-initialised era adapter (src/era_adapter.py) on the ACE-Step 1.5 turbo decoder with the base model frozen, on preprocessed tensors of the dataset-A TRAIN accompaniment stems (same data as the LoRA; build them with the NEUTRAL caption so the era enters only through the adapter: 221_era_adapter.sh). Loss = flow-matching MSE as in the Side-Step 'fixed' trainer (logit-normal timesteps, r = t). Decade of a clip = its dataset-A label; the 'static' mode feeds a constant condition (capacity control). Neutral condition at generation = uniform vector, decade request = (1 - dose) * uniform + dose * one-hot.
usage (from ext/ACE-Step-1.5, venv_ace): CUDA_VISIBLE_DEVICES=<g> python ~/era_market/src/220_era_adapter_train.py --tensors ace_lora_tensors_neutral --out ace_era_adapter_<name> --mode era|static --epochs 6 --lr 5e-4 --seed 0 [--lora <era LoRA dir>]"""
import os, sys, glob, json, argparse, random, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/src"))
from acestep.training_v2.model_loader import load_decoder_for_training
from acestep.training_v2.timestep_sampling import sample_timesteps
from era_adapter import EraAdapter
from common import manifest
ap = argparse.ArgumentParser(); ap.add_argument("--tensors", required=True); ap.add_argument("--out", required=True); ap.add_argument("--mode", default="era"); ap.add_argument("--site", default="mlp"); ap.add_argument("--zdrop", type=float, default=0.0); ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lora", default=None, help="era LoRA dir merged into the frozen decoder before the adapter is trained (adapter on top of the LoRA)"); a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
DS = os.environ.get("ADAPTER_DS", "A"); D = ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s"] if DS == "A" else ["US", "UK", "Brazil", "Spain", "Germany", "Italy"]; lab = {r["sample_id"]: D.index(r["label"]) for r in manifest(DS) if r["split"] == "train" and r["label"]}   # ADAPTER_DS=B: market adapter on dataset B (6 markets), same recipe
files = sorted(glob.glob(os.path.join(a.tensors, "*.pt"))); files = [f for f in files if os.path.basename(f)[:-3] in lab]; print("clips", len(files), flush=True)
dev = "cuda:0"; dt = torch.bfloat16
model = load_decoder_for_training("./checkpoints", "turbo", dev, "bf16")
if a.lora:
    from peft import PeftModel
    model.decoder = PeftModel.from_pretrained(model.decoder, os.path.abspath(a.lora)).merge_and_unload(); print("merged LoRA", a.lora, flush=True)
dec = model.decoder
for q in dec.parameters(): q.requires_grad_(False)
ad = EraAdapter(dec, mode=a.mode, site=a.site).to(dev).float(); ad.attach(dec); nparam = sum(p.numel() for p in ad.parameters()); print("adapter params", nparam, flush=True)
opt = torch.optim.AdamW(ad.parameters(), lr=a.lr, weight_decay=0.01); steps = a.epochs * (len(files) // a.bs); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / steps) ** 0.5)
pad = lambda xs: torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
step = 0; log = []
for ep in range(a.epochs):
    random.shuffle(files); tot = 0; n = 0
    for i in range(0, len(files) - a.bs + 1, a.bs):
        bt = [torch.load(f, map_location="cpu") for f in files[i:i + a.bs]]
        g = lambda k, dtp=dt: pad([b[k] for b in bt]).to(dev, dtp)
        x0, am, eh, em, cl = g("target_latents"), g("attention_mask"), g("encoder_hidden_states"), pad([b["encoder_attention_mask"] for b in bt]).to(dev), g("context_latents")
        z = F.one_hot(torch.tensor([lab[os.path.basename(f)[:-3]] for f in files[i:i + a.bs]]), 6).float().to(dev); z = z * (torch.rand(z.shape[0], 1, device=dev) >= a.zdrop).float(); ad.set_condition(z)   # era-condition dropout (MuseControlLite-style): z zeroed per sample with probability --zdrop
        x1 = torch.randn_like(x0); t, r = sample_timesteps(batch_size=len(bt), device=dev, dtype=dt, data_proportion=0.5, timestep_mu=-0.4, timestep_sigma=1.0, use_meanflow=False); t_ = t.view(-1, 1, 1)
        xt = t_ * x1 + (1 - t_) * x0
        with torch.autocast("cuda", dtype=dt):
            out = dec(hidden_states=xt, timestep=t, timestep_r=t, attention_mask=am, encoder_hidden_states=eh, encoder_attention_mask=em, context_latents=cl)
        loss = F.mse_loss(out[0].float(), (x1 - x0).float()); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0); opt.step(); sched.step(); step += 1; tot += loss.item(); n += 1
    print(f"epoch {ep + 1}/{a.epochs} loss {tot / n:.4f}", flush=True); log.append(tot / n)
os.makedirs(a.out, exist_ok=True); torch.save({"state": ad.state_dict(), "mode": a.mode, "args": vars(a), "loss": log}, os.path.join(a.out, "adapter.pt")); print("saved", a.out, flush=True)
