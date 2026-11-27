"""Matched-budget RGB baseline. Predictions encode camera x/z, y/z and depth in metres."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn

SEED = 261126
STEPS = 600
BATCH = 32


def network():
    layers = []
    channels = 3
    for width in (16,32,48):
        layers.extend([nn.Conv2d(channels,width,3,stride=2,padding=1), nn.ReLU()])
        channels = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(48*6*8,128), nn.ReLU(), nn.Linear(128,66))


def images(f, device):
    return torch.from_numpy(f["rgb"]).flatten(0,2).permute(0,3,1,2).to(device)


def fit(f, out, device, paired_views=None):
    train_groups = np.atleast_1d(f["group"]).tolist()
    pixels = images(f, device)
    cv = f["cv"]
    cam_xyz = np.einsum("rtcab,tjb->rtcja",cv[...,:3],f["xyz"]) + cv[...,3][...,None,:]
    cam_xyz[...,:2] /= cam_xyz[...,2:]
    labels = torch.tensor(cam_xyz.reshape(-1,66), dtype=torch.float32, device=device)
    rooms, ticks, cameras = cv.shape[:3]
    for count in ((paired_views,) if paired_views else (2,4)):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        rows = np.arange(rooms*ticks*cameras).reshape(rooms,ticks,cameras)[:,:,:count]
        train_labels = labels[rows.ravel()]
        mean, scale = train_labels.mean(0), train_labels.std(0).clamp_min(.01)
        model = network().to(device)
        opt = torch.optim.Adam(model.parameters(),lr=.001)
        for _ in range(STEPS):
            room = rng.integers(rooms,size=BATCH)
            tick = rng.integers(ticks,size=BATCH)
            view = rng.integers(4,size=BATCH) % count
            # Reuse every (room, tick, camera) drawn by the original two-view branch.
            # Pair its update with the same instants observed by the two extra cameras.
            batches = [view]
            if paired_views:
                batches = [view % 2, (view % 2 + 2) % count]
            for cameras_in_batch in batches:
                ix = rows[room,tick,cameras_in_batch]
                prediction = model(pixels[ix].float()/255)
                loss = nn.functional.mse_loss(prediction, (labels[ix]-mean)/scale)
                opt.zero_grad()
                loss.backward()
                opt.step()
        torch.save(dict(state=model.state_dict(),mean=mean,scale=scale,steps=STEPS*(2 if paired_views else 1),batch=BATCH,
                        paired_views=paired_views,
                        seed=SEED,train_group=train_groups[0],train_groups=train_groups,views=f["cameras"][:count].tolist()),
                   out/f"model-{count}.pt")


@torch.no_grad()
def predict(f, out, device, counts=(2,4)):
    pixels = images(f, device)
    assert set(f.files) == {"rgb", "group", "layout"}
    shape = tuple(f["layout"])
    for count in counts:
        bundle = torch.load(out/f"model-{count}.pt",map_location=device,weights_only=True)
        assert str(f["group"]) not in bundle.get("train_groups", [bundle["train_group"]])
        model = network().to(device)
        model.load_state_dict(bundle["state"])
        model.eval()
        pred = torch.cat([model(x.float()/255)*bundle["scale"]+bundle["mean"] for x in pixels.split(64)])
        np.save(out/f"predicted-camera-{count}.npy",pred.cpu().numpy().reshape(*shape,22,3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["fit","fit-paired","fit-repeat","predict"])
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--extra-training-take", type=Path)
    p.add_argument("--predict-views", type=int, choices=(2,4))
    args = p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    with np.load(args.archive) as f:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.mode == "predict":
            if args.extra_training_take:
                p.error("Training take supplied for prediction")
            predict(f,args.output,device,(args.predict_views,) if args.predict_views else (2,4))
        else:
            if args.extra_training_take:
                with np.load(args.extra_training_take) as second:
                    for key in ("rooms","cameras"):
                        np.testing.assert_array_equal(f[key],second[key])
                    groups = [str(f["group"]),str(second["group"])]
                    if len(set(groups)) != 2:
                        raise ValueError("Duplicate generated trajectories in training set")
                    f = dict(group=groups,cameras=f["cameras"],
                             rgb=np.concatenate([f["rgb"],second["rgb"]],axis=1),
                             cv=np.concatenate([f["cv"],second["cv"]],axis=1),
                             xyz=np.concatenate([f["xyz"],second["xyz"]]))
            fit(f,args.output,device,paired_views={"fit-paired":4,"fit-repeat":2}.get(args.mode))
