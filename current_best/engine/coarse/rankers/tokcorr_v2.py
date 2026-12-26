import torch
import torch.nn.functional as F

import coarse.rankers.dino_tokens as DT
from coarse.rankers.dino_tokens import MapFFT, rerank_robust, windows_at


def geometry(H, W, kernel_pad, tile=None):
    pad = int(kernel_pad * 1.25) + 1
    T = DT.TILE if tile is None else tile
    while T < 2 * pad:
        T *= 2
    B = T - pad
    ny, nx = -(-(H + pad) // B), -(-(W + pad) // B)
    return dict(pad=pad, T=T, B=B, ny=ny, nx=nx, pad_h=(ny - 1) * B + T - pad - H, pad_w=(nx - 1) * B + T - pad - W)


FALLBACK_LOG = []      # audit 5 Dec: what fell back to lower precision in this process, once each


def _say_fallback(msg):
    if msg not in FALLBACK_LOG:
        FALLBACK_LOG.append(msg)
        import sys
        print(f"PRECISION FALLBACK: {msg}", file=sys.stderr, flush=True)


class MapFFTv2(MapFFT):

    def __init__(self, M, group=8):
        super().__init__(M, group=group)
        self.sdtype = torch.bfloat16
        self.out32_ok = True

    def _tiles_x(self, i, c):
        x = F.pad(self.M[i:i + c], (self.pad, self.pad_w, self.pad, self.pad_h))
        return x.unfold(1, self.T, self.B).unfold(2, self.T, self.B).flatten(1, 2)

    def _spec(self, i, c):
        f = torch.fft.rfft2(self._tiles_x(i, c))
        return f.permute(2, 3, 0, 1).reshape(-1, f.shape[0], f.shape[1])

    def _prepare(self, pad):
        H, W = self.M.shape[1:]
        g = geometry(H, W, pad)
        self.f, self.pad, self.T, self.B, self.ny, self.nx, self.pad_h, self.pad_w = (None, g["pad"], g["T"], g["B"], g["ny"], g["nx"],
                                                                                      g["pad_h"], g["pad_w"])
        self.nt = self.ny * self.nx
        P, C = self.T * (self.T // 2 + 1), len(self.M)
        dt = self.sdtype
        if self.nt == 0:
            self.f = torch.empty(P, C * 2, 0, dtype=dt, device=self.M.device)
            return
        self.f = torch.empty(P, 2 * C, self.nt, dtype=dt, device=self.M.device)
        for i in range(0, C, DT.FFT_CHUNK):
            c = min(DT.FFT_CHUNK, C - i)
            fc = self._spec(i, c)
            re, im = fc.real, fc.imag
            self.f[:, i:i + c] = re.to(dt)
            self.f[:, C + i:C + i + c] = im.to(dt)

    def _bmm32(self, a, b):
        if a.is_cuda:
            if self.out32_ok:
                try:
                    return torch.bmm(a, b, out_dtype=torch.float32)
                except torch.OutOfMemoryError:
                    raise     # audit 5 Dec: out of memory is not a missing op (it used to drop this map to the low-precision path for good)
                except (RuntimeError, TypeError) as e:
                    self.out32_ok = False
                    _say_fallback(f"tokcorr_v2: bmm(out_dtype=float32) unavailable ({type(e).__name__}: {str(e)[:120]}); "
                                  f"sums rounded to {a.dtype} before float32")
            return torch.bmm(a, b).float()
        return torch.bmm(a.float(), b.float())

    def _product(self, kc, mp):
        V = kc.shape[1]
        kr, ki = kc.real, kc.imag
        k2 = torch.cat([torch.cat([kr, -ki], 2), torch.cat([ki, kr], 2)], 1)
        o = self._bmm32(k2.to(self.sdtype), mp)
        return torch.complex(o[:, :V], o[:, V:])

    def many(self, Ks):
        H, W = self.M.shape[1:]
        pads = [K.shape[-1] - 1 for K in Ks]
        if max(pads) > self.pad or self.f is None:
            self._prepare(max(pads))
        T, P, C, out = self.T, self.T * (self.T // 2 + 1), len(self.M), []
        for g in range(0, len(Ks), self.group):
            grp, acc = Ks[g:g + self.group], 0
            if self.nt > 0:
                k = torch.empty(P, len(grp), C, dtype=torch.complex64, device=self.M.device)
                for j, K in enumerate(grp):
                    for a in range(0, C, DT.FFT_CHUNK):
                        b = min(a + DT.FFT_CHUNK, C)
                        k[:, j, a:b] = torch.fft.rfft2(K[a:b].flip((1, 2)), s=(T, T)).permute(1, 2, 0).reshape(P, b - a)
                acc = acc + self._product(k, self.f)
                del k
                y = torch.fft.irfft2(acc.reshape(T, T // 2 + 1, len(grp), -1).permute(2, 3, 0, 1), s=(T, T))[:, :, self.pad:, self.pad:]
            else:
                y = torch.zeros(len(grp), self.ny * self.nx, self.B, self.B, device=self.M.device)
            y = y.reshape(len(grp), self.ny, self.nx, self.B, self.B).permute(0, 1, 3, 2, 4).reshape(len(grp), self.ny * self.B, self.nx * self.B)
            out += [y[j, :H + p, :W + p] for j, p in enumerate(pads[g:g + self.group])]
        return out


def rerank_robust_v2(P, m, M, ys, xs, pad, q=0.5, chunk=25):
    n = P.shape[-1]
    from cuda_ops import v2_tokcorr
    o = v2_tokcorr.ops(M.device)
    if o is not None and n * n <= v2_tokcorr.NMAXC and M.dtype in (torch.float32, torch.float16):
        return o.rerank_robust(P, m, M, ys, xs, pad, q)
    Mf = M.float()
    if len(ys) == 0:
        return torch.zeros(0, device=M.device)
    return torch.cat([rerank_robust(P, m, windows_at(Mf, ys[i:i + chunk], xs[i:i + chunk], n, pad), q) for i in range(0, len(ys), chunk)])
