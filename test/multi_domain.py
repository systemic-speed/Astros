"""Multi-regime benchmark: does context-memory gating help?

One backbone is pretrained on domain 0 only, then adapted on a mixture of all
domains.  The domain is visible in the input, so context-conditioned adapters
can in principle tell the regimes apart.

  --data synthetic  same inputs, a different labelling rule per domain
  --data mnist      MNIST digits rotated by 0/90/180/270 degrees (domain = rotation)

Methods (--methods, default all):

  base    pretrained backbone, no training
  head    train only the output layer
  full    fine-tune every layer
  lora    low-rank update on the first layer (plus the output layer)
  film    input-conditioned scale/shift on the first layer (plus the output layer)
  gate    AstroMod with a plain gate MLP (memory=0)
  memory  AstroMod with context-memory slots

Every trained method gets the same learning-rate search (--lrs).  The rate is
chosen on a validation split held out of the training mixture; the test set is
only used to report the chosen run.  Reported per method (mean +- std over
seeds): accuracy, worst-domain accuracy, trainable parameters and the chosen
rates.  For gate/memory also the accuracy after collapse() (one averaged
model); for memory the accuracy after collapse_slots() (one model per routed
slot) and the routing purity (how well the top slot names the domain).

    python test/multi_domain.py [--data mnist] [--seeds 5] [--epochs 30]
"""

import argparse
import gc
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import keras as k
import numpy as np

from src.astrocyte import AstroMod

N_TASK = 6
ALL_METHODS = ["base", "head", "full", "lora", "film", "gate", "memory"]


def synthetic(args, rng):
    triples = [np.arange(3)] + [rng.permutation(N_TASK)[:3]
                                for _ in range(args.domains - 1)]

    def make(n):
        x = rng.normal(size=(n, N_TASK + args.domains)).astype("float32")
        dom = rng.integers(args.domains, size=n)
        x[:, N_TASK:] = 0.0
        x[np.arange(n), N_TASK + dom] = 3.0
        y = np.empty(n, dtype="int32")
        for d in range(args.domains):
            rows = dom == d
            y[rows] = np.argmax(x[rows][:, triples[d]], axis=-1)
        return x, y, dom

    return make(5000), make(2000), 3, (32, 16)


def mnist(args, rng):
    (xa, ya), (xb, yb) = k.datasets.mnist.load_data()

    def make(images, labels, n):
        pick = rng.choice(len(images), n, replace=False)
        x = images[pick].astype("float32") / 255.0
        dom = rng.integers(args.domains, size=n)
        for d in range(args.domains):
            rows = dom == d
            x[rows] = np.rot90(x[rows], d, axes=(1, 2))
        return x.reshape(n, -1), labels[pick].astype("int32"), dom

    return make(xa, ya, 15000), make(xb, yb, 4000), 10, (128, 64)


def pretrain(x, y, classes, widths, epochs):
    inp = k.Input((x.shape[1],))
    h = k.layers.Dense(widths[0], activation="relu", name="features")(inp)
    h = k.layers.Dense(widths[1], activation="relu", name="hidden")(h)
    base = k.Model(inp, k.layers.Dense(classes, name="logits")(h))
    base.compile(k.optimizers.Adam(1e-3),
                 k.losses.SparseCategoricalCrossentropy(from_logits=True),
                 metrics=["accuracy"])
    base.fit(x, y, batch_size=64, epochs=epochs, verbose=0)
    return base


def compiled(model, lr):
    model.compile(k.optimizers.Adam(lr),
                  k.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model


def clone(base, train_all, lr):
    model = k.models.clone_model(base)
    model.set_weights(base.get_weights())
    for layer in model.layers[:-1]:
        layer.trainable = train_all
    return compiled(model, lr)


def apply(layer, tensor, trainable, activation=None):
    cfg = layer.get_config()
    if activation:
        cfg["activation"] = activation
    copy = layer.__class__.from_config(cfg)
    out = copy(tensor)
    copy.set_weights(layer.get_weights())
    copy.trainable = trainable
    return out


def finish(base, inp, h, lr):
    h = apply(base.get_layer("hidden"), h, False)
    return compiled(k.Model(inp, apply(base.get_layer("logits"), h, True)), lr)


def lora_model(base, rank, lr):
    feats = base.get_layer("features")
    inp = k.Input(base.input_shape[1:])
    low = k.layers.Dense(rank, use_bias=False)(inp)
    update = k.layers.Dense(feats.units, use_bias=False,
                            kernel_initializer="zeros")(low)
    h = apply(feats, inp, False, activation="linear") + update
    return finish(base, inp, k.layers.Activation("relu")(h), lr)


def film_model(base, lr):
    feats = base.get_layer("features")
    inp = k.Input(base.input_shape[1:])
    h = apply(feats, inp, False)
    scale = k.layers.Dense(feats.units, kernel_initializer="zeros")(inp)
    shift = k.layers.Dense(feats.units, kernel_initializer="zeros")(inp)
    return finish(base, inp, h * (1.0 + scale) + shift, lr)


def trainable_params(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def report(logits, y, dom, domains):
    pred = logits.argmax(-1)
    per_domain = [np.mean(pred[dom == d] == y[dom == d]) for d in range(domains)]
    return float(np.mean(pred == y)), float(min(per_domain))


def purity(pi, dom):
    top = pi.argmax(-1)
    return sum(np.bincount(dom[top == s]).max() for s in np.unique(top)) / len(dom)


def run_seed(seed, args):
    k.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    (x_all, y_all, d_all), (x_te, y_te, d_te), classes, widths = \
        {"synthetic": synthetic, "mnist": mnist}[args.data](args, rng)

    cut = int(0.8 * len(x_all))
    x_tr, y_tr, d_tr = x_all[:cut], y_all[:cut], d_all[:cut]
    x_val, y_val = x_all[cut:], y_all[cut:]

    first = d_tr == 0
    base = pretrain(x_tr[first], y_tr[first], classes, widths, args.epochs)
    fit = dict(x=x_tr, y=y_tr, batch_size=64, epochs=args.epochs, verbose=0)
    score = lambda logits: report(logits, y_te, d_te, args.domains)
    out = {}

    def adapt(memory, lr):
        return AstroMod.adapt(base, outputs=classes, target="features", ctx="input",
                              sides="ab", memory=memory, mem_reg=1e-3,
                              slot_noise=args.slot_noise if memory else 0.0, lr=lr)

    builders = {
        "head": lambda lr: clone(base, False, lr),
        "full": lambda lr: clone(base, True, lr),
        "lora": lambda lr: lora_model(base, args.rank, lr),
        "film": lambda lr: film_model(base, lr),
        "gate": lambda lr: adapt(0, lr),
        "memory": lambda lr: adapt(args.slots, lr),
    }

    def tune(build):
        best = None
        for lr in args.lrs:
            model = build(lr)
            model.fit(**fit)
            val = float(np.mean(model.predict(x_val, verbose=0).argmax(-1) == y_val))
            if best is None or val > best[0]:
                best = (val, lr, model)
        return best[2], best[1]

    if "base" in args.methods:
        out["base"] = (*score(base.predict(x_te, verbose=0)), 0, None, None, None, None)

    for name, build in builders.items():
        if name not in args.methods:
            continue
        model, lr = tune(build)
        collapsed = slots = pur = None
        if name in ("gate", "memory"):
            plain = AstroMod.collapse(model, base, x_tr[:1024])
            collapsed = score(plain.predict(x_te, verbose=0))[0]
        if name == "memory":
            _, route = AstroMod.collapse_slots(model, base, x_tr[:2048])
            slots = score(route(x_te))[0]
            pur = purity(AstroMod.routing(model, x_te), d_te)
        out[name] = (*score(model.predict(x_te, verbose=0)), trainable_params(model),
                     collapsed, slots, pur, lr)
        print(f"seed {seed} {name}: acc={out[name][0]:.3f} lr={lr:g}", flush=True)
    return out


def fmt(values):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    return f"{np.mean(values):.3f}+-{np.std(values):.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["synthetic", "mnist"], default="synthetic")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--domains", type=int, default=4)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lrs", default="0.001,0.01,0.03")
    parser.add_argument("--slot-noise", type=float, default=0.0)
    parser.add_argument("--methods", default=",".join(ALL_METHODS))
    args = parser.parse_args()
    args.methods = args.methods.split(",")
    args.lrs = [float(v) for v in args.lrs.split(",")]

    runs = []
    for seed in range(args.seeds):
        runs.append(run_seed(seed, args))
        k.backend.clear_session()
        gc.collect()
    print(f"\n{args.data}: {args.domains} domains, {args.seeds} seeds, "
          f"lrs={args.lrs}, rank={args.rank}, slot_noise={args.slot_noise}")
    print(f"{'method':8} {'acc':>13} {'worst-domain':>13} {'params':>8} "
          f"{'collapsed':>13} {'slot-collapse':>13} {'purity':>13}  chosen lrs")
    for name in runs[0]:
        col = lambda i: [run[name][i] for run in runs]
        chosen = sorted({v for v in col(6) if v is not None})
        print(f"{name:8} {fmt(col(0)):>13} {fmt(col(1)):>13} "
              f"{int(np.mean(col(2))):>8} {fmt(col(3)):>13} {fmt(col(4)):>13} "
              f"{fmt(col(5)):>13}  {','.join(f'{v:g}' for v in chosen) or '-'}")


if __name__ == "__main__":
    main()
