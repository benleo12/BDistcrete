"""g3sec3/dctr: the three-generator DCTR heads against a direct evaluation of all three terms (values and gradients),
at the pure corners and at an interior point."""
import os, sys
os.environ.update(LADDER_MIX_SPLIT3="8,8,8", LADDER_ACT="silu", LADDER_EMB_SCALE="auto")
import torch
import r2_ladder as R
torch.manual_seed(0)
B, P, C = 64, 20, 7
f = torch.randn(B, P, C); m = (torch.rand(B, P) > 0.3).float()
def theta(xh, xp):
    t = torch.rand(B, 26)*2 - 1; t[:, -2] = 2*xh - 1; t[:, -1] = 2*xp - 1; return t
ok = True
for cls in (R.ConcatGeo3Mixture, R.LateGeo3Mixture):
    torch.manual_seed(1); net = cls(C, 26); net.autoscale(f, m)
    for name, (xh, xp) in dict(S=(0, 0), H=(1, 0), P=(0, 1), mix=(0.3, 0.2)).items():
        th = theta(xh, xp)
        def direct():
            c = R._coef3(th); out = 0
            for k in range(3):
                a = net._arg(th[:, net.offs[k]:net.offs[k] + net.sizes[k]], k)
                l = net.g(f, m, a) if cls is R.ConcatGeo3Mixture else net.head(torch.cat([net.emb(f, m), a], 1)).squeeze(-1)
                out = c[k]*l if k == 0 else out + c[k]*l
            return out
        net.zero_grad(); y1 = net(f, m, th); y1.sum().backward(); g1 = [p.grad.clone() for p in net.parameters()]
        net.zero_grad(); y2 = direct(); y2.sum().backward(); g2 = [p.grad.clone() for p in net.parameters()]
        dv = float((y1 - y2).abs().max()); dg = max(float((a - b).abs().max()) for a, b in zip(g1, g2))
        good = dv == 0.0 and dg == 0.0 if name != "mix" else dv < 1e-5 and dg < 1e-4
        ok &= good; verdict = "OK" if good else "FAIL"
        print(f"{cls.__name__:18s} {name:4s} max|dvalue| {dv:.2e} max|dgrad| {dg:.2e} {verdict}")
print("HEADS OK" if ok else "HEADS FAILED"); sys.exit(0 if ok else 1)
