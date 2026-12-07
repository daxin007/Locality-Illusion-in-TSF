import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def response_wave(length):
    t = np.linspace(0, np.pi, length)
    return np.sin(t) ** 1.5


def add_event(base, response, start, motif, delay, polarity, response_len, response_scale):
    end = start + len(motif)
    if end >= len(base):
        return
    base[start:end] += motif

    r_start = start + delay
    r_end = r_start + response_len
    if r_end >= len(response):
        return
    response[r_start:r_end] += polarity * response_scale * response_wave(response_len)


def make_series(length, seed, event_gap, response_len, response_scale, noise_std):
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, noise_std, length)
    response = np.zeros(length, dtype=np.float64)

    # Same values, different local order. The future response sign depends on
    # the ordered shape, not the marginal value distribution.
    motif_up = np.array([-0.45, -0.25, 0.05, 0.45, 0.85, 0.35, -0.15, -0.35])
    motif_down = motif_up[::-1]

    # Delay is encoded by a second ordered variant so the model must detect
    # local shape and its approximate position to place the future response.
    motif_late = np.array([-0.35, 0.15, 0.75, 0.25, -0.45, -0.85, -0.20, 0.40])
    motif_late_rev = motif_late[::-1]
    variants = [
        (motif_up, 32, 1.0),
        (motif_down, 32, -1.0),
        (motif_late, 64, 1.0),
        (motif_late_rev, 64, -1.0),
    ]

    starts = []
    t = 64
    while t < length - 128:
        t += int(rng.integers(event_gap // 2, event_gap + event_gap // 2))
        if t >= length - 128:
            break
        starts.append(t)

    for start in starts:
        motif, delay, polarity = variants[int(rng.integers(0, len(variants)))]
        jitter = int(rng.integers(-4, 5))
        add_event(
            base=base,
            response=response,
            start=start,
            motif=motif,
            delay=delay + jitter,
            polarity=polarity,
            response_len=response_len,
            response_scale=response_scale,
        )

    observed = base + response
    return observed, base, response, len(starts)


def make_cue_target_series(length, seed, event_gap, response_len, response_scale, noise_std):
    rng = np.random.default_rng(seed)
    cue = rng.normal(0.0, noise_std, length)
    target = rng.normal(0.0, noise_std, length)

    motif_up = np.array([-0.45, -0.25, 0.05, 0.45, 0.85, 0.35, -0.15, -0.35])
    motif_down = motif_up[::-1]
    motif_late = np.array([-0.35, 0.15, 0.75, 0.25, -0.45, -0.85, -0.20, 0.40])
    motif_late_rev = motif_late[::-1]
    variants = [
        (motif_up, 32, 1.0),
        (motif_down, 32, -1.0),
        (motif_late, 64, 1.0),
        (motif_late_rev, 64, -1.0),
    ]

    starts = []
    t = 64
    while t < length - 128:
        t += int(rng.integers(event_gap // 2, event_gap + event_gap // 2))
        if t >= length - 128:
            break
        starts.append(t)

    for start in starts:
        motif, delay, polarity = variants[int(rng.integers(0, len(variants)))]
        cue[start:start + len(motif)] += motif
        jitter = int(rng.integers(-4, 5))
        r_start = start + delay + jitter
        r_end = r_start + response_len
        if 0 <= r_start and r_end < length:
            target[r_start:r_end] += polarity * response_scale * response_wave(response_len)

    return cue, target, len(starts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="dataset/synthetic_local/synthetic_local.csv")
    parser.add_argument("--length", type=int, default=18000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--event_gap", type=int, default=36)
    parser.add_argument("--response_len", type=int, default=24)
    parser.add_argument("--response_scale", type=float, default=3.0)
    parser.add_argument("--noise_std", type=float, default=0.03)
    parser.add_argument("--mode", choices=["single", "cue_target"], default="single")
    args = parser.parse_args()

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2020-01-01", periods=args.length, freq="h")
    if args.mode == "single":
        observed, base, response, n_events = make_series(
            length=args.length,
            seed=args.seed,
            event_gap=args.event_gap,
            response_len=args.response_len,
            response_scale=args.response_scale,
            noise_std=args.noise_std,
        )
        df = pd.DataFrame({"date": dates, "OT": observed})
        print(f"observed_std={observed.std():.6f} response_std={response.std():.6f} base_std={base.std():.6f}")
    else:
        cue, target, n_events = make_cue_target_series(
            length=args.length,
            seed=args.seed,
            event_gap=args.event_gap,
            response_len=args.response_len,
            response_scale=args.response_scale,
            noise_std=args.noise_std,
        )
        df = pd.DataFrame({"date": dates, "cue": cue, "OT": target})
        print(f"cue_std={cue.std():.6f} target_std={target.std():.6f}")
    df.to_csv(path, index=False)

    print(f"wrote {path}")
    print(f"length={args.length} events={n_events}")


if __name__ == "__main__":
    main()
