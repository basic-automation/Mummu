import sys; sys.dont_write_bytecode = True
import torch, loosen, span
torch.set_num_threads(2); torch.manual_seed(0); base = torch.randn(12, 1500)
rows = torch.cat((torch.randn(150, 12) @ base + 0.05 * torch.randn(150, 1500), torch.randn(20, 1500))) * torch.rand(170, 1).add(0.1); no = torch.zeros(170, dtype=torch.bool); stays, never = no.clone(), no.clone(); stays[3] = True; never[[5, 60]] = True
weak = torch.ones(170); weak[160:] = 1e-4
for form, worth, least in (("a", torch.ones(170), 0), ("b", weak, 8), ("c", torch.ones(170), 0)):
    p = span.Patterns(rows[:, :1100].clone(), rows[:, 1100:].clone()); seen, tags = [], []; every = torch.arange(170); n0 = p.near(every, every[~never], 64); w0, h0 = p.fitted(every, n0, ~never, 16)
    def level(x, whole, alive, near, shares, lost, fits, tag):
        gone = torch.nonzero(~alive)[:, 0]; new = torch.bmm(shares[gone][:, None], p.held[near[gone]])[:, 0]; own = p.held[gone]; held = 1 - (own - new).pow(2).sum(1) / own.pow(2).sum(1)
        if form == "c":
            first = torch.bmm(w0[gone][:, None], p.held[n0[gone]])[:, 0]; d = (new - first).pow(2).sum(1) / first.pow(2).sum(1); assert (h0[gone] > 0).all()
        else: d = (1 - held) * worth[gone]; assert alive[150:160].all() and (tag or int((~alive[160:]).sum()) >= least)
        assert (d <= x + 1e-4).all() and torch.allclose(d, lost[gone], atol=1e-4) and torch.allclose(held, fits[gone], atol=1e-4) and alive[3] and alive[near[gone]][shares[gone] != 0].all() and not never[near[gone]][shares[gone] != 0].any()
        seen.append(len(gone)); tags.append(tag); print(form, x, tag, len(gone), "whole" if whole else "")
    loosen.loosen(p, stays, never, worth, [0.02, 0.05, 0.1], level, most_gone=1, itself=form == "c", sizes=(0.2, 0.34)); assert seen == sorted(seen) and seen[-1] > 100 and seen[:2] == [34, 58] and tags[:2] == ["-at-20", "-at-34"], (seen, tags)
print("ok")
