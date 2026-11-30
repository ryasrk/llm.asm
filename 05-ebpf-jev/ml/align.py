"""Fit the existing recurrent model to application lifecycles with legacy replay."""
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from evaluate import temperature, lut


@torch.no_grad()
def predictions(model, data, split):
    x, ids, lengths, y, *_ = data.splits[split]
    return model(data.pool, x, ids, lengths), y


def validation(model, legacy, apps):
    cal, cy = predictions(model, legacy, "cal")
    scale = temperature(cal.numpy(), cy.numpy())
    table = lut(scale)
    metrics = []
    for data in (legacy, apps):
        z, y = predictions(model, data, "val")
        s = table[np.rint(z.numpy()*8).astype(int)+128]
        target = y.numpy()[:,0].astype(bool)
        deny = (s[:,0]>=192) & (s[:,3]<=127)
        p = s[:,0]/255
        bins = np.minimum((p*15).astype(int),14)
        ece = abs(np.bincount(bins,weights=p-target,minlength=15)).sum()/len(p)
        metrics.append((int(deny[~target].sum()), int(deny[target].sum()), ece,
                        float(F.binary_cross_entropy_with_logits(z,y))))
    return metrics


def align(model, legacy, apps):
    # Preserve representations used by the stateless comparator and filename ABI.
    torch.manual_seed(7183)
    reference = deepcopy(model).eval()
    model.emb.requires_grad_(False)
    teacher, _ = predictions(reference, legacy, "train")
    lx, li, ll, *_ = legacy.splits["train"]
    ax, ai, al, ay, *_ = apps.splits["train"]
    baseline, _ = validation(reference,legacy,apps)
    positives = int(apps.splits["val"][3][:,0].sum())
    opt = torch.optim.Adam(model.parameters(), lr=.0004)
    best_rank, best = None, None
    for epoch in range(72):
        for a in torch.randperm(len(ax)).split(128):
            b = torch.randint(len(lx),(256,))
            legacy_logits = model(legacy.pool,lx[b],li[b],ll[b])
            app_logits = model(apps.pool,ax[a],ai[a],al[a])
            loss = F.smooth_l1_loss(legacy_logits,teacher[b]) + F.binary_cross_entropy_with_logits(app_logits,ay[a])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
        old, app = validation(model,legacy,apps)
        quality = old[3]+app[3]
        eligible = (old[0]<=baseline[0] and old[1]>=baseline[1] and old[2]<=baseline[2]+.01
                    and app[0]==0 and app[1]/positives >= baseline[1]/float(legacy.splits["val"][3][:,0].sum()))
        rank = (app[1], -quality)
        if eligible and (best_rank is None or rank>best_rank):
            best_rank=rank
            best=deepcopy(model.state_dict())
        if epoch%6==5:
            print(f"epoch {epoch+1}: legacy val {old[:3]}, application val {app[:3]}",flush=True)
    if best is None:
        raise RuntimeError("No checkpoint met the legacy and application validation criteria.")
    model.load_state_dict(best)
    return model
