"""Real CFOG search of the example frame over 4 x 4 km at 2 m per pixel (nine edge directions, masked NCC by FFT)."""
import sys, numpy as np, torch
from scipy import ndimage as nd
d = np.load(sys.argv[1]); M = d["map"].astype(np.float32).reshape(2000, 4, 2000, 4).mean((1, 3)); n = d["q"].shape[0] // 4 * 4, d["q"].shape[1] // 4 * 4
q = d["q"][:n[0], :n[1]].astype(np.float32); v = d["valid"][:n[0], :n[1]]; q[~v] = q[v].mean(); q = q.reshape(n[0] // 4, 4, -1, 4).mean((1, 3)); v = nd.binary_erosion(v.reshape(n[0] // 4, 4, -1, 4).all((1, 3)), iterations=3)
def cfog(a):
    gx, gy = nd.sobel(a, 1), nd.sobel(a, 0); f = np.stack([nd.gaussian_filter(np.abs(gx * np.cos(t) + gy * np.sin(t)), 1) for t in np.deg2rad(np.arange(0, 180, 20))]); f = (np.roll(f, 1, 0) + 2 * f + np.roll(f, -1, 0)) / 4; return f / (np.linalg.norm(f, axis=0) + 1e-6)
Fm, Fq = cfog(M), cfog(q) * v; s = None
t = torch.nn.functional.conv2d(torch.from_numpy(Fm.astype(np.float32))[None].cuda(), torch.from_numpy(Fq.astype(np.float32))[None].cuda())[0, 0].cpu().numpy() / v.sum()
off = nd.binary_dilation(M == 0, iterations=4)[q.shape[0] // 2:q.shape[0] // 2 + t.shape[0], q.shape[1] // 2:q.shape[1] // 2 + t.shape[1]]; t[off] = np.median(t); i = np.unravel_index(t.argmax(), t.shape)
e = lambda k, w: ((k + w / 2) - 1000) * 2; print("peak E %.0f N %.0f z %.1f" % (e(i[1], q.shape[1]), -e(i[0], q.shape[0]), (t.max() - t.mean()) / t.std()))
c = t.copy(); pk = []
for _ in range(20):
    i = np.unravel_index(c.argmax(), c.shape); pk.append([round(e(i[1], q.shape[1])), round(-e(i[0], q.shape[0]))]); c[max(0, i[0] - 64):i[0] + 64, max(0, i[1] - 64):i[1] + 64] = -1
print(pk[:5]); np.savez("cfog.npz", pk=pk, th=Fq, mp=Fm[:, 1000 - 54 - 6:1000 + 54 - 6, 1000 - 54 - 2:1000 + 54 - 2], v=v)
