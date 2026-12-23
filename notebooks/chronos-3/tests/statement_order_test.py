"""Do extra statements about a series make a Chronos-3 forecast worse, and does their order matter?

40 invented hourly series, each with one event (a temporary level shift) of known size in the forecast window. The model
gets the statement about that event, plus 0 to 4 true but irrelevant statements about old one-hour shocks.

Usage (from the repository root; CPU is enough, all versions together take about 20 to 30 minutes):
    python notebooks/chronos-3/tests/statement_order_test.py                  # all versions
    python notebooks/chronos-3/tests/statement_order_test.py normal:0 last:4  # only these versions
    python notebooks/chronos-3/tests/statement_order_test.py --example        # the single series shown in the article

Versions, written as name:number of extra statements
    none      no text at all (none:0)
    normal    the important statement first, then the extras
    last      the extras first, then the important statement
    rows_only like normal, but the extras only get their position rows; their text is left out
    uncapped  like normal, but with enough text vectors that nothing is averaged (the model was not trained for this)
"""
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import chronos.chronos3.text.encoding as encoding
from chronos import Chronos3Pipeline
from chronos.chronos3.text import ForecastTexts, Statement
from chronos.chronos3.text.translation import ItemTranslation

RESULTS = Path(__file__).parent / "results"
N_SERIES, HISTORY, HORIZON, SEED = 40, 672, 48, 7
ALL = ["none:0", "normal:0", "normal:1", "normal:2", "normal:4", "last:4",
       "rows_only:1", "rows_only:2", "rows_only:4", "uncapped:1", "uncapped:2", "uncapped:4"]
# text switches these off anyway; switched off here for the version without text too
SETTINGS = dict(cross_learning=False, symmetric_averaging=False, context_upsampling=False, trend_differencing=False)
TIMES = pd.date_range("2025-01-06", periods=HISTORY + HORIZON, freq="h")
CUTOFF = TIMES[HISTORY - 1]


def word(sign):
    return "positive" if sign > 0 else "negative"


def make_series():
    """The invented series: a daily cycle with noise, 8 one-hour shocks in the history, 1 event in the forecast window."""
    r, series = np.random.default_rng(SEED), []
    for _ in range(N_SERIES):
        t = np.arange(HISTORY + HORIZON)
        level = r.uniform(50, 500)
        swing = level * r.uniform(0.05, 0.2)
        base = level + swing * np.sin(2 * np.pi * (t - r.integers(24)) / 24)
        y = base + r.normal(0, swing * 0.15, len(t))
        steps = np.sort(r.choice(np.arange(24, HISTORY - 24, 6), 8, replace=False))
        signs, heights = r.choice([-1, 1], 8), swing * r.uniform(1, 2, 8)
        y[steps] += signs * heights
        context_range = np.ptp(y[:HISTORY])
        start, length = int(r.integers(6, 18)), int(r.integers(12, 25))
        share, sign = round(float(r.uniform(0.2, 0.6)), 2), int(r.choice([-1, 1]))
        event = Statement(
            sentence=f"a temporary {word(sign)} level shift, occurring at {start} steps into the forecast window, "
            f"returning to the previous baseline {start + length} steps into the forecast window, with a height about "
            f"{share} of the context range.",
            type="level_shift", variate="target", episodes=((start, start + length - 1),),
        )
        extras = [
            Statement(
                sentence=f"a one-off {word(g)} shock, at {HISTORY - s} steps before the forecast window, a one-step "
                f"impulse, with a peak height around {round(float(h / context_range), 2)} of the context range.",
                type="jump", variate="target", episodes=((int(s) - HISTORY, int(s) - HISTORY),),
            )
            for s, g, h in zip(steps, signs, heights)
        ]
        r.shuffle(extras)
        series.append(dict(history=y[:HISTORY], base=base[HISTORY:], size=sign * share * context_range,
                           window=slice(start, start + length), event=event, extras=extras))
    return series


def embed_once(pipeline):
    """Embed identical sentences only once. This saves time and does not change any value."""
    encoder, cache = pipeline.text_encoder, {}
    embed = encoder._embed

    def cached(texts):
        cap = encoder.spec.max_series_tokens
        new = [t for t in texts if (t, cap) not in cache]
        if new:
            cache.update({(t, cap): v for t, v in zip(new, embed(new))})
        return [cache[t, cap] for t in texts]

    encoder._embed = cached


def forecast(pipeline, series, version, extras):
    """The median forecast of each series, (series, steps)."""
    prose, spec = encoding._prose, pipeline.text_encoder.spec
    if version == "rows_only":
        encoding._prose = lambda statements: prose([s for s in statements if s.type == "level_shift"])
    if version == "uncapped":
        pipeline.text_encoder.spec = dataclasses.replace(spec, max_series_tokens=41 + 70 * extras)
    texts = None
    if version != "none":
        items = {}
        for i, s in enumerate(series):
            more = list(s["extras"][:extras])
            order = more + [s["event"]] if version == "last" else [s["event"]] + more
            items[f"{i:02d}"] = ItemTranslation(cutoff=CUTOFF, statements=tuple(order))
        texts = ForecastTexts(freq="h", prediction_length=HORIZON, text_version=1, items=items)
    df = pd.concat([pd.DataFrame(dict(item_id=f"{i:02d}", timestamp=TIMES[:HISTORY], target=s["history"]))
                    for i, s in enumerate(series)])
    try:
        out = pipeline.predict_df(df, text=texts, prediction_length=HORIZON, batch_size=64, **SETTINGS)
    finally:
        encoding._prose, pipeline.text_encoder.spec = prose, spec
    return np.stack([out[out.item_id == f"{i:02d}"]["predictions"].to_numpy() for i in range(len(series))])


def share_of_event(prediction, s):
    """How much of the event's true size the forecast shows: 1 is exactly right, 0 is no reaction."""
    return (prediction[s["window"]] - s["base"][s["window"]]).mean() / s["size"]


def main(args):
    series = make_series()
    pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-base", device_map="cpu")
    embed_once(pipeline)
    if args == ["--example"]:
        s = series[30]  # of the 40 series, the one closest to the average result
        print("true change:", round(s["size"], 1), "\nA:", s["event"].sentence)
        for letter, e in zip("BCDE", s["extras"]):
            print(f"{letter}:", e.sentence)
        for name, version, extras in (("A", "normal", 0), ("A B C D E", "normal", 4), ("B C D E A", "last", 4)):
            p = forecast(pipeline, [s], version, extras)[0]
            print(f"{name:10s} forecast change {(p - s['base'])[s['window']].mean():6.1f}   share {share_of_event(p, s):.0%}")
        return
    rows = []
    for name in args or ALL:
        version, extras = name.split(":")
        t0 = time.time()
        for i, p in enumerate(forecast(pipeline, series, version, int(extras))):
            rows.append(dict(version=version, extras=int(extras), series=i, share=share_of_event(p, series[i])))
        print(name, f"{time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d["size_error"] = (d["share"] - 1).abs()
    print(d.groupby(["version", "extras"], sort=False)[["share", "size_error"]].mean().round(3))
    if not args:  # only a full run replaces the saved results
        RESULTS.mkdir(exist_ok=True)
        d.to_csv(RESULTS / "statement_order.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(10)
    main(sys.argv[1:])
