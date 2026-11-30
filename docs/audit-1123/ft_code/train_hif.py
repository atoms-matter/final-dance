"""Fine-matcher trainer for hif_fine_v1 (a copy of thermal_uav/ftlow/code/train_low.py = the s250 recipe, with the HyTES pair set): MINIMA-LoFTR, backbone FROZEN IN EVAL MODE
(weights and batch-norm statistics identical to the init, checked by hash), coarse transformer trained (+ the fine stage with --fine) on positives + impostors rendered on the fly.
Every --val-every steps the checkpoint is evaluated the way the pipeline matches a pair, on two fixed sets: HIF val sites (350-3000 m) and the Thermal-UAV val blocks (100-119 m).
  python train_hif.py --out DIR --init stock|CKPT --p-tuav 0.4 --steps 1500"""
import argparse, hashlib, json, math, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import hiflib as HL
sys.path.insert(1, "/scratch/yashm.iitp/hytes_ft/fyn-fyn-shit"); sys.path.append("/scratch/yashm.iitp/thermal_uav/ftlow/code")
np.float = float
try:
    import kornia.utils.grid  # noqa: F401
except ImportError:
    import kornia.geometry.grid as _g
    sys.modules["kornia.utils.grid"] = _g
import torch
from torch.utils.data import DataLoader
import match_minima as mm                      # repo_v4's (imported before lowval puts an older copy on the path)
from ftcore.train_loftr import build
from ftcore import data as D, paths

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--init", default="stock"); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--val-every", type=int, default=250)
ap.add_argument("--fine", action="store_true"); ap.add_argument("--budget-gb", type=float, default=0.0); ap.add_argument("--frac-neg", type=float, default=0.5); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--p-boson", type=float, default=0.0); ap.add_argument("--kinds", default="good,hard,roma"); ap.add_argument("--p-tuav", type=float, default=0.0); ap.add_argument("--no-perturb", action="store_true"); ap.add_argument("--tuav-val", type=int, default=1)
ap.add_argument("--feat-w", type=float, default=0.0)    # round 12: weight of the brute-force-aligned loss on layer-8 cosine similarities (0 = off, the original recipe)
ap.add_argument("--feat-tau", type=float, default=0.05); ap.add_argument("--m-pos", type=float, default=0.5); ap.add_argument("--m-neg", type=float, default=0.3)
ap.add_argument("--loftr-w", type=float, default=1.0)   # weight of LoFTR's own loss
ap.add_argument("--labels", default="v1")   # v1 = ft_run2 labels (kinds); v2 = stage-0 verified labels of the NEW train split (HL.load_labels_v2)
ap.add_argument("--bb", default="")         # stage 6: backbone parts to train, e.g. "layer3,layer3_outconv" (batch-norm weights AND statistics stay frozen); "" = backbone frozen
ap.add_argument("--bb-lr-mult", type=float, default=0.1)   # learning rate of the trained backbone parts = lr x this
ap.add_argument("--sched", default="const", choices=["const", "cosine"]); ap.add_argument("--warmup", type=int, default=0)   # stage 5 (plan design): lr warmup (linear, steps) then const / cosine decay to 0; default = the original constant lr
ap.add_argument("--ema", type=float, default=0.0)   # stage 5: EMA of the trained tensors (decay, e.g. 0.999); each checkpoint step also saves minima_loftr_ft_ema_s<step>.ckpt; 0 = off
ap.add_argument("--accum", type=int, default=1)   # stage 5: micro-batches per step (gradient accumulation); 1 = the original single batch
ap.add_argument("--lora", type=int, default=0)   # training batch 17 Nov: LoRA rank on q/k/v/merge of every coarse layer; the base transformer is then FROZEN (0 = off)
ap.add_argument("--lora-lr-mult", type=float, default=20.0)   # LoRA lr = lr x this (new parameters, as the adapter)
ap.add_argument("--freeze-coarse", action="store_true")   # training batch 17 Nov: keep the coarse transformer frozen (adapter-only arm)
ap.add_argument("--bottleneck", type=int, default=0)   # 22 Nov item 3: bottleneck adapters (rank) inside every coarse layer (arch_mods.add_bottleneck); 0 = off
ap.add_argument("--bna-lr-mult", type=float, default=20.0)   # bottleneck lr = lr x this
ap.add_argument("--coarse-attn", default="linear", choices=["linear", "full"])   # training batch 17 Nov: full = exact softmax attention (arch_mods.SDPAAttention)
ap.add_argument("--swap", default="")       # stage 6 trained backbone test: "resnet" | "dino" = coarse features from swap_bb.SwapBB (frozen source + trained adapter); "" = the original model
ap.add_argument("--swap-lr-mult", type=float, default=100.0)   # the adapter is new (random init): its lr = lr x this
ap.add_argument("--val", default="old")     # old = in-loop val on FT/val_val.pkl; none = only save checkpoints (selection afterwards on the stage-0 dev pairs) + Thermal-UAV val
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed)
dev = torch.device("cuda")
stock_path = str(paths.weight("minima_loftr.ckpt"))
init = stock_path if a.init == "stock" else a.init
model, loss_fn, sup, cfg = build("loftr", init)
model.to(dev)
if a.swap:
    import swap_bb
    swap_bb.wrap(model, a.swap)
import arch_mods as AM
AM.set_coarse_attention(model, a.coarse_attn)
if a.lora:
    AM.add_lora(model, a.lora); model.to(dev)
if a.bottleneck:
    AM.add_bottleneck(model, a.bottleneck); model.to(dev)
BB = tuple("backbone.%s." % x for x in a.bb.split(",") if x)
BN = tuple(m_ + "." for m_, mod in model.named_modules() if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm))   # every batch-norm module, by TYPE (ResNet's downsample.1 is one)
is_bb = lambda n: bool(BB) and n.startswith(BB) and not n.startswith(BN)   # trained backbone tensor (never a batch-norm weight or statistic)
for n, p in model.named_parameters():
    p.requires_grad_((n.startswith("loftr_coarse") and not a.freeze_coarse and not a.lora and ".lora_" not in n) or (".lora_" in n) or (a.fine and (n.startswith("fine_preprocess") or n.startswith("loftr_fine"))) or is_bb(n) or (bool(a.swap) and n.startswith("backbone.adapter")) or (bool(a.bottleneck) and ".bna_" in n))
train_params = [p for p in model.parameters() if p.requires_grad]
bb_params = [p for n, p in model.named_parameters() if p.requires_grad and is_bb(n)]
print("backbone tensors trained", len(bb_params), "params %.2f M" % (sum(p.numel() for p in bb_params) / 1e6), [n for n, p in model.named_parameters() if is_bb(n)][:6], flush=True)
print("init", init, "| trainable tensors", len(train_params), "params", round(sum(p.numel() for p in train_params) / 1e6, 2), "M", flush=True)
ad_params = [p for n, p in model.named_parameters() if n.startswith("backbone.adapter")]
lo_params = [p for n, p in model.named_parameters() if ".lora_" in n and p.requires_grad]
bna_params = [p for n, p in model.named_parameters() if ".bna_" in n and p.requires_grad]
_ids = {id(p) for p in bb_params} | {id(p) for p in ad_params} | {id(p) for p in lo_params} | {id(p) for p in bna_params}
opt = torch.optim.AdamW([g for g in ({"params": [p for p in train_params if id(p) not in _ids], "lr": a.lr},
                                     {"params": bb_params, "lr": a.lr * a.bb_lr_mult}, {"params": ad_params, "lr": a.lr * a.swap_lr_mult}, {"params": lo_params, "lr": a.lr * a.lora_lr_mult}, {"params": bna_params, "lr": a.lr * a.bna_lr_mult}) if g["params"]], lr=a.lr, weight_decay=a.wd)
rows = HL.load_labels_v2(("train",)) if a.labels == "v2" else HL.load_labels(("train",), tuple(a.kinds.split(",")))
print("train frames", len(rows), "good", sum(r["kind"] == "good" for r in rows), "hard", sum(r["kind"] == "hard" for r in rows), "lines", len({r["line_id"] for r in rows}), flush=True)


def autobs(budget_gb, cands=(64, 48, 32, 24, 16, 12, 8)):
    probe = HL.HifPairs(rows, max(cands), seed=991, frac_neg=0.5, perturb=not a.no_perturb)
    items = [probe[i] for i in range(max(cands))]
    for bs in cands:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            batch = D.to_loftr(items[:bs], dev); model.train(); model.backbone.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sup.compute_supervision_coarse(batch, cfg); model(batch); sup.compute_supervision_fine(batch, cfg); loss_fn(batch); loss = batch["loss"]
            loss.backward(); opt.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            print("autobs probe bs", bs, "peak %.1f GB" % peak, flush=True)
            if peak <= budget_gb:
                return bs
        except torch.cuda.OutOfMemoryError:
            print("autobs probe bs", bs, "OOM", flush=True); opt.zero_grad(set_to_none=True)
    return 8


if a.budget_gb > 0:
    a.bs = autobs(a.budget_gb)
print("batch size", a.bs, flush=True)
ds = HL.HifPairs(rows, n=a.steps * a.bs, seed=a.seed + 1, frac_neg=a.frac_neg, perturb=not a.no_perturb, p_tuav=a.p_tuav, p_boson=a.p_boson)
loader = iter(DataLoader(ds, batch_size=a.bs, num_workers=a.workers, collate_fn=D.collate, shuffle=False, prefetch_factor=4, persistent_workers=True, pin_memory=False))


def backbone_hash(sd):
    parts = {"weights": hashlib.sha256(), "bn_buffers": hashlib.sha256()}
    for k in sorted(k for k in sd if k.startswith("backbone.") and not is_bb(k)):   # trained backbone parts excluded; their batch-norm tensors stay checked
        g = "bn_buffers" if k.endswith(("running_mean", "running_var", "num_batches_tracked")) else "weights"
        parts[g].update(k.encode()); parts[g].update(sd[k].cpu().numpy().tobytes())
    return {k: v.hexdigest() for k, v in parts.items()}


def clean(sd):
    sd = sd.get("state_dict", sd)
    return {(k[len("matcher."):] if k.startswith("matcher.") else k): v for k, v in sd.items()}


h_stock = backbone_hash(clean(torch.load(stock_path, map_location="cpu", weights_only=False)))
VAL = pickle.load(open(HL.FT + "val_val.pkl", "rb")) if a.val == "old" else None
TUAV = None
if a.tuav_val:
    import lowval as LV
    TUAV = LV.val_pairs(n_pos=int(os.environ.get("HIF_TUAV_N", 300)), n_neg=int(os.environ.get("HIF_TUAV_N", 300)))
vlog = open(os.path.join(a.out, "val.jsonl"), "a"); tlog = open(os.path.join(a.out, "log.jsonl"), "a")


EMA = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad} if a.ema > 0 else None
for g in opt.param_groups:
    g["base_lr"] = g["lr"]


def lr_factor(step):
    w = min(1.0, step / a.warmup) if a.warmup else 1.0
    if a.sched == "cosine":
        t = max(0.0, (step - a.warmup) / max(1, a.steps - a.warmup))
        return w * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return w


def validate(step):
    if EMA is not None:   # the EMA weights as their own checkpoint (trained tensors replaced, everything else as the model)
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for n, v in EMA.items():
            sd[n] = v.to(sd[n].dtype).cpu()
        torch.save({"state_dict": AM.export_sd(sd)}, os.path.join(a.out, f"minima_loftr_ft_ema_s{step}.ckpt"))
    p = os.path.join(a.out, f"minima_loftr_ft_s{step}.ckpt")
    torch.save({"state_dict": AM.export_sd({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})}, p)   # LoRA merged: stock key set
    if a.swap or a.bottleneck:   # 22 Nov: bottleneck checkpoints too (MINIMA load_model is strict). The swapped model is not the stock architecture: no hash check, no in-loop matcher; scored afterwards by hif_cmp swap:<ckpt>:<kind>
        print("VAL step %d | swap checkpoint saved" % step, flush=True); torch.set_grad_enabled(True); return
    hb = backbone_hash(torch.load(p, map_location="cpu", weights_only=False)["state_dict"])
    if hb != h_stock:
        print("BACKBONE CHANGED: stopping", flush=True); sys.exit(3)
    os.environ["NADIR_MINIMA_CKPT"] = p
    cwd = os.getcwd(); match = mm.load_matcher(os.environ["MINIMA_REPO"], "loftr", 0.2); os.chdir(cwd); mm.autocast_fp16(match)
    t0 = time.time()
    out = dict(step=step, hif=HL.summarise(HL.run_matcher(match, mm, VAL)) if VAL is not None else None)
    if TUAV is not None:
        t = LV.summarise(LV.run_matcher(match, mm, TUAV))
        out["tuav"] = dict(T=t["T_at_1pct_impostors"], imp_p99=t["impostor_p99"], imp_median=t["impostor_median_inl"], passT=t["pos"]["passT"], correct=t["pos"]["passT_correct"], median_inl=t["pos"]["median_inl"])
    out["val_s"] = round(time.time() - t0, 1)
    vlog.write(json.dumps(out) + "\n"); vlog.flush()
    h = out["hif"]
    if h is None:
        print("VAL step %d | checkpoint saved | TUAV %s" % (step, json.dumps(out.get("tuav"))), flush=True); del match; torch.set_grad_enabled(True); return
    c = lambda k: (h.get(k) or {}).get("correct", float("nan"))
    print("VAL step %d | HIF T %d imp p99 %.0f max %d | pos correct %.3f pass %.3f inl %.0f | <1000 m %.3f >=1000 m %.3f | good %.3f roma %.3f | TUAV %s" % (
        step, h["T"], h["imp_p99"], h["imp_max"], h["pos"]["correct"], h["pos"]["passT"], h["pos"]["median_inl"], c("pos_lt1000"), c("pos_ge1000"), c("pos_good"), c("pos_roma"),
        json.dumps(out.get("tuav"))), flush=True)
    del match
    torch.set_grad_enabled(True)   # the MINIMA matcher wrapper disables autograd globally


CAP = {}
if a.feat_w > 0:   # round 12: capture the coarse transformer's output (layer-8 features) for the brute-force-aligned loss
    model.loftr_coarse.register_forward_hook(lambda m, i, o: CAP.__setitem__("f", o))


def feat_loss(batch):
    """Layer-8 features as brute force uses them (L2-normalised, cosine): InfoNCE of each true cell against every cell of the other image (rows and columns, temperature feat_tau),
    true-pair cosine above m_pos, and on impostor pairs every valid query cell's best cosine below m_neg (so an absolute cosine floor can reject)."""
    import torch.nn.functional as F
    f0, f1 = CAP["f"]; f0 = F.normalize(f0.float(), dim=-1); f1 = F.normalize(f1.float(), dim=-1)
    S = f0 @ f1.transpose(1, 2)
    gt = batch["conf_matrix_gt"] > 0; b, i, j = gt.nonzero(as_tuple=True); out = {}
    if len(b):
        out["nce"] = F.cross_entropy(S[b, i] / a.feat_tau, j) + F.cross_entropy(S[b, :, j] / a.feat_tau, i)
        out["mpos"] = torch.relu(a.m_pos - S[b, i, j]).mean()
    neg = batch["is_neg"]
    if neg.any():
        v0 = F.avg_pool2d(batch["depth0"][:, None].float(), 8).flatten(1) > 0.5
        mx = S[neg].max(-1).values[v0[neg]]
        out["mneg"] = torch.relu(mx - a.m_neg).mean()
    tot = sum(out.values()) if out else S.sum() * 0
    batch["feat_scalars"] = {k: float(v) for k, v in out.items()}
    return tot


validate(0)
torch.set_grad_enabled(True); model.train(); model.backbone.eval()
t0 = time.time()
skipped = 0
for step in range(1, a.steps + 1):
    items = next(loader)
    oom = False
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * lr_factor(step)
    try:
        opt.zero_grad(set_to_none=True)
        mb = -(-len(items) // a.accum)   # --accum k: the batch in k micro-batches, gradients accumulated (same effective batch, ~1/k peak memory)
        for c0 in range(0, len(items), mb):
            chunk = items[c0:c0 + mb]
            batch = D.to_loftr(chunk, dev)
            model.train(); model.backbone.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sup.compute_supervision_coarse(batch, cfg); model(batch); sup.compute_supervision_fine(batch, cfg); loss_fn(batch)
                loss = a.loftr_w * batch["loss"]
                if a.feat_w > 0:
                    loss = loss + a.feat_w * feat_loss(batch)
            (loss * len(chunk) / len(items)).backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0); opt.step()
        if EMA is not None:
            with torch.no_grad():
                for n, p_ in model.named_parameters():
                    if n in EMA:
                        EMA[n].mul_(a.ema).add_(p_.detach().float(), alpha=1.0 - a.ema)
    except torch.cuda.OutOfMemoryError:   # the memory of a step depends on how many matches its pairs have: an oversized batch is skipped, not fatal
        oom = True
    if oom:   # cleanup OUTSIDE the except block, so the exception's traceback no longer pins the step's activations (stage 5: one OOM had made every later step OOM)
        skipped += 1; batch = {}; loss = None; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        print("OOM_SKIP step", step, "skipped so far", skipped, flush=True)
        if skipped > max(2, 0.01 * a.steps):
            print("TOO MANY OOM SKIPS (%d): stopping, the run would not be the recipe it claims" % skipped, flush=True); sys.exit(4)
        continue
    if step % 25 == 0:
        rec = {**{k: float(v) for k, v in batch.get("loss_scalars", {}).items()}, **batch.get("feat_scalars", {}), "step": step, "lr": opt.param_groups[0]["lr"], "loss": float(loss), "s": round(time.time() - t0, 1)}
        tlog.write(json.dumps(rec) + "\n"); tlog.flush(); print(rec, flush=True)
    if step % a.val_every == 0 or step == a.steps:
        validate(step)
print("TRAIN_DONE", round(time.time() - t0), "s", flush=True)
