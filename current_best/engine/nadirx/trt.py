"""TensorRT for the Orin: the four network parts that take most of the GPU time, as fp16 engines built on the board itself.

Off by default (nadirx/config.py trt=False). NOT TESTED ON TENSORRT YET: PARAM has no TensorRT, so only the ONNX export has run there
(tools/export_onnx.py). tests/check_trt.py is the Jetson test: it builds the engines, compares each with PyTorch and times both. Turn trt on
only after it passes on the board. An fp16 engine is not bit-identical to PyTorch's autocast (other kernels, other fusions): it changes
results slightly, so the switch also needs the accuracy A/B.

Parts (each an ONNX file from tools/export_onnx.py, made on any machine with the weights; the plan is built per board and TensorRT version):
- dino:   token search, DINOv2 (maplora merged) blocks 1-9 up to block 9's v. Input: the tokens after patch embedding and position encoding,
          (B, N, 768) with B 1..8 and N up to 4097, so the canvas size can vary; the patch embedding and its position interpolation stay in
          PyTorch (cheap, and the interpolation size depends on the canvas).
- desc:   BoQ + MegaLoc photo side (one stock pass of blocks 1-7, then each trained model), fixed input (1, 3, 322, 322) -> (BoQ, MegaLoc),
          before their final normalisation.
- minima_backbone: MINIMA-LoFTR's ResNet-FPN on one 480 x 640 window -> (coarse, fine) features. best-ship's TRTBackbone hook, written new
          (its trt_backbone.py and rebuild script were never vendored).
- minima_coarse:   LoFTR's position encoding + coarse transformer on two 60 x 80 coarse maps -> the two token sets coarse matching reads.
Coarse matching, fine refinement and RANSAC stay in PyTorch / OpenCV (data-dependent sizes).

Start-up: Pipeline.warm -> build_all() builds missing plans into trt_cache (default /tmp/nadirx_trt, inside the 16 GB on the board) from the
ONNX files in trt_onnx (default <models>/onnx), then install() swaps the engines in. Every part falls back to PyTorch on any error.
"""
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

PARTS = ("dino", "desc", "minima_backbone", "minima_coarse")
DINO_N_MAX = 4097          # tokens: a 64 x 64 canvas grid + cls; canvases are about 28-47 cells a side
DINO_B_MAX = 8             # = the token search's batch


# ---------------------------------------------------------------- export wrappers (PyTorch modules ONNX can trace)

class DinoBlocks(nn.Module):
    """tokens (B, N, C) -> the `kind` (q / k / v) part of block `last`'s qkv projection, (B, N, C). The same steps as Dino.__call__ after
    prepare_tokens_with_masks: blocks 0 .. last-1 in full, then norm1 and qkv of block `last`."""

    def __init__(self, vit, last=8, kind="v"):
        super().__init__()
        self.blocks = nn.ModuleList(vit.blocks[:last + 1])
        self.last, self.j = last, "qkv".index(kind)

    def forward(self, t):
        for blk in self.blocks[:self.last]:
            t = blk(t)
        blk = self.blocks[self.last]
        qkv = blk.attn.qkv(blk.norm1(t))
        C = t.shape[-1]
        return qkv[..., self.j * C:(self.j + 1) * C]


class DescPhoto(nn.Module):
    """nadirx.coarse.Desc.embed after the resize: normalised image (1, 3, 322, 322) -> (BoQ, MegaLoc) before F.normalize."""

    def __init__(self, desc):
        super().__init__()
        ext = desc.ext
        self.net, self.tb, self.tm, self.cell = ext.net, desc.tb, desc.tm, ext.cell

    def forward(self, x):
        from coarse.rankers.dino_tokens import SHARED_BLOCKS
        t = self.net.prepare_tokens_with_masks(x)
        for blk in self.net.blocks[:SHARED_BLOCKS]:
            t = blk(t)
        b = t
        for blk in self.tb.blocks:
            b = blk(b)
        B, _, C = b.shape
        h = x.shape[2] // self.cell
        qb = self.tb.head(b[:, 1:].permute(0, 2, 1).reshape(B, C, h, h))
        m = t
        for blk in self.tm.blocks:
            m = blk(m)
        m = self.tm.norm(m)
        qm = self.tm.mega(m[:, 1:].reshape(B, h, h, C).permute(0, 3, 1, 2), m[:, 0])
        return qb, qm


class MinimaCoarse(nn.Module):
    """LoFTR.forward's step 2: (coarse maps of both windows, (1, C, 60, 80) each) -> the two token sets after the coarse transformer."""

    def __init__(self, model):
        super().__init__()
        self.pos, self.coarse = model.pos_encoding, model.loftr_coarse

    def forward(self, c0, c1):
        a = self.pos(c0).flatten(2).transpose(1, 2)        # rearrange 'n c h w -> n (h w) c'
        b = self.pos(c1).flatten(2).transpose(1, 2)
        return self.coarse(a, b, None, None)


def export(module, args, path, input_names, output_names, dynamic_axes=None):
    """fp32 ONNX (opset 17, the legacy exporter; it needs the onnx package). TensorRT makes it fp16 at build time. nn.TransformerEncoderLayer's
    fused eval fast path (aten::_transformer_encoder_layer_fwd, in BoQ) has no ONNX op, so it is turned off for the export: same math."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    module = module.float().eval()
    fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(module, tuple(a.float() for a in args), str(path), dynamo=False, opset_version=17, input_names=input_names,
                              output_names=output_names, dynamic_axes=dynamic_axes or {}, do_constant_folding=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
    return path


# ---------------------------------------------------------------- engines

def _trt():
    import tensorrt as trt      # JetPack ships it; nothing is installed for this
    return trt


# ONNX ops kept in fp32 inside an otherwise fp16 engine ("norm" = the layers that overflow / lose precision in fp16 on DINOv2: the
# LayerNorm, the attention Softmax, the GELU's Erf, and the Div / Pow / Sqrt / ReduceMean a decomposed norm would use).
NORM_FP32 = frozenset({"LayerNormalization", "Softmax", "Erf", "Pow", "Sqrt", "Div", "ReduceMean"})


def fp32_set(spec):
    """None / "" / "none" -> None; "norm" -> NORM_FP32; a list or set of ONNX op names -> that set."""
    if not spec or spec == "none":
        return None
    if spec == "norm":
        return NORM_FP32
    return frozenset([spec] if isinstance(spec, str) else spec)


def fp32_tag(ops):
    """Plan-name tag so a plain fp16 plan is never reused for an fp32-pinned build ('' when ops is None)."""
    if not ops:
        return ""
    return "__fp32norm" if frozenset(ops) == NORM_FP32 else "__fp32" + "".join(sorted(o[:3] for o in ops))


def plan_path(cache, name, tag=""):
    trt = _trt()
    dev = torch.cuda.get_device_name(0).replace(" ", "_")
    return Path(cache) / f"{name}__trt{trt.__version__}__{dev}{tag}.plan"


def _pin_fp32(trt, network, ops, log):
    """Set precision / output type float32 on every layer that implements one of the ONNX ops `ops`. Matches by layer type (the ONNX parser
    turns LayerNormalization into NORMALIZATION, Softmax into SOFTMAX, Erf / Sqrt into UNARY, Div / Pow into ELEMENTWISE, ReduceMean into
    REDUCE), not by name. Returns the number of layers pinned."""
    LT = trt.LayerType
    want = {}                                  # layer type -> sub-op names wanted (None = any)

    def add(lt, sub=None):
        lt = getattr(LT, lt, None)
        if lt is not None:
            want.setdefault(lt, set() if sub else None)
            if sub and want[lt] is not None:
                want[lt].add(sub)
    for o in ops:
        if o == "LayerNormalization":
            add("NORMALIZATION")
        elif o == "Softmax":
            add("SOFTMAX")
        elif o in ("Erf", "Sqrt", "Exp", "Log", "Tanh", "Sigmoid"):
            add("UNARY", o.upper())
        elif o in ("Div", "Pow", "Mul", "Add", "Sub"):
            add("ELEMENTWISE", o.upper())
        elif o in ("ReduceMean", "ReduceSum"):
            add("REDUCE")
    floats = (trt.float32, trt.float16)
    n = 0
    for i in range(network.num_layers):
        try:
            layer = network.get_layer(i)
            subs = want.get(layer.type, False)
            if subs is False:
                continue
            if subs is not None:                       # UNARY / ELEMENTWISE: check the operation
                opn = getattr(layer, "op", None)
                if opn is None or opn.name not in subs:
                    continue
            outs = [j for j in range(layer.num_outputs) if layer.get_output(j).dtype in floats]
            if not outs:
                continue
            layer.precision = trt.float32
            for j in outs:
                layer.set_output_type(j, trt.float32)
            n += 1
        except Exception as e:                         # never let one odd layer kill the build
            log(f"trt: could not pin layer {i} to fp32 ({type(e).__name__}: {e})")
    return n


def build(onnx, plan, profile=None, fp16=True, workspace_gb=2.0, opt_level=3, log=print, fp32_layers=None):
    """ONNX -> serialized fp16 engine. profile: {input name: (min shape, opt shape, max shape)} for dynamic inputs.
    fp32_layers: None (all layers free to be fp16) or a set of ONNX op names (e.g. NORM_FP32) whose layers are pinned to fp32 while the rest
    stays fp16 (OBEY_PRECISION_CONSTRAINTS, else PREFER_PRECISION_CONSTRAINTS). Use the same set in fp32_tag() for the plan name."""
    trt = _trt()
    t = time.time()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):     # TensorRT 8; 10 is always explicit
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx).read_bytes()):
        raise RuntimeError(f"{onnx}: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * 2 ** 30))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if fp32_layers:
        flag = next((getattr(trt.BuilderFlag, n) for n in ("OBEY_PRECISION_CONSTRAINTS", "PREFER_PRECISION_CONSTRAINTS")
                     if hasattr(trt.BuilderFlag, n)), None)
        if flag is None:
            log("trt: no precision-constraint builder flag in this TensorRT; fp32 layers are only a hint")
        else:
            config.set_flag(flag)
        log(f"trt: {_pin_fp32(trt, network, frozenset(fp32_layers), log)} layers pinned to fp32 ({getattr(flag, 'name', flag)})")
    if hasattr(config, "builder_optimization_level"):
        config.builder_optimization_level = int(opt_level)      # lower = faster build on the board, maybe slower engine
    if profile:
        p = builder.create_optimization_profile()
        for name, (lo, opt, hi) in profile.items():
            p.set_shape(name, lo, opt, hi)
        config.add_optimization_profile(p)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"{onnx}: TensorRT build failed")
    Path(plan).parent.mkdir(parents=True, exist_ok=True)
    Path(plan).write_bytes(bytes(blob))
    log(f"trt: built {Path(plan).name} in {time.time() - t:.0f} s")
    return plan


class Engine:
    """A built plan as a callable on CUDA tensors (TensorRT 8.5+ tensor API): inputs in the engine's input order, outputs as new tensors."""

    def __init__(self, plan):
        trt = _trt()
        self.trt = trt
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(plan).read_bytes())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        tt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64, trt.bool: torch.bool}
        self.dtype = {n: tt[self.engine.get_tensor_dtype(n)] for n in names}

    def __call__(self, *xs):
        keep = []
        for n, x in zip(self.inputs, xs):
            x = x.to(self.dtype[n]).contiguous()
            keep.append(x)
            self.ctx.set_input_shape(n, tuple(x.shape))
            self.ctx.set_tensor_address(n, x.data_ptr())
        outs = []
        for n in self.outputs:
            o = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self.dtype[n], device="cuda")
            self.ctx.set_tensor_address(n, o.data_ptr())
            outs.append(o)
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execute failed")
        return outs


PROFILES = dict(
    dino=dict(tokens=((1, 2, 768), (DINO_B_MAX, 33 * 33 + 1, 768), (DINO_B_MAX, DINO_N_MAX, 768))),
    desc=None, minima_backbone=None, minima_coarse=None,
)


def build_all(onnx_dir, cache, parts=PARTS, log=print, opt_level=3, fp32=None):
    """Build every missing plan of `parts` whose ONNX file exists. -> {part: plan path}.
    fp32: {part: "norm" | list of ONNX op names} = parts built fp16 with those layers pinned to fp32 (config trt_fp32)."""
    fp32 = fp32 or {}
    out = {}
    for p in parts:
        onnx = Path(onnx_dir) / f"{p}.onnx"
        if not onnx.exists():
            log(f"trt: no {onnx}, {p} stays in PyTorch")
            continue
        ops = fp32_set(fp32.get(p))
        plan = plan_path(cache, p, fp32_tag(ops))
        if not plan.exists():
            build(onnx, plan, PROFILES.get(p), log=log, opt_level=opt_level, fp32_layers=ops)
        out[p] = plan
    return out


# ---------------------------------------------------------------- swapping the engines in

class _Backbone(nn.Module):
    """model.backbone stand-in: a batch of 480 x 640 windows -> (coarse, fine) features, one window per engine call (the plan is batch 1)."""

    def __init__(self, eng, orig):
        super().__init__()
        self.eng, self.orig = eng, orig

    def forward(self, x):
        if tuple(x.shape[1:]) != (1, 480, 640):
            return self.orig(x)
        cs, fs = zip(*(self.eng(x[i:i + 1]) for i in range(len(x))))
        return torch.cat(cs), torch.cat(fs)


class _Coarse(nn.Module):
    """model.loftr_coarse stand-in for the query-cache path (pos_encoding is folded into the engine, so install() makes it the identity)."""

    def __init__(self, eng):
        super().__init__()
        self.eng = eng

    def forward(self, c0, c1):
        return tuple(self.eng(c0, c1))


def install(pipeline, cfg, log=print):
    """Build (if needed) and swap in the engines named in cfg['trt_parts']. Every failure leaves that part in PyTorch and logs why."""
    done = []
    try:
        mdl = Path(cfg.get("trt_onnx") or Path(cfg["models"]) / "onnx")
        parts = cfg.get("trt_parts") or PARTS
        if pipeline.coarse.desc is None:
            parts = [part for part in parts if part != "desc"]
        plans = build_all(mdl, cfg.get("trt_cache") or os.environ.get("TMPDIR", "/tmp") + "/nadirx_trt", parts, log,
                          int(cfg.get("trt_opt_level", 3)), cfg.get("trt_fp32"))
    except Exception as e:
        log(f"trt: off ({type(e).__name__}: {e})")
        return done
    co, fine = pipeline.coarse, pipeline.fine
    for part, plan in plans.items():
        try:
            eng = Engine(plan)
            if part == "dino":
                co.ext.trt = eng
            elif part == "desc":
                co.desc.trt = eng
            elif part == "minima_backbone":
                m = fine.match.model if hasattr(fine.match, "model") else fine.match.__self__.model
                m.backbone = _Backbone(eng, m.backbone)
            elif part == "minima_coarse":
                q = fine.match
                if not hasattr(q, "_query"):
                    raise RuntimeError("needs fine_query_cache (the engine takes the coarse maps, not the images)")
                q.trt_coarse = eng
            done.append(part)
        except Exception as e:
            log(f"trt: {part} stays in PyTorch ({type(e).__name__}: {e})")
    log("trt: " + (", ".join(done) if done else "nothing swapped in"))
    return done
