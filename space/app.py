"""Offline vs truth: pick an offline number and see whether it ranks release candidates the way online would."""
from __future__ import annotations

import os

import gradio as gr
import pandas as pd
from datasets import load_dataset
from logic import DECISIONS, METRICS, misleading, points, summary

DATASET = os.environ.get("DATASET_ID", "{namespace}/commerce-answer-key")
LABEL_TO_METRIC = {v: k for k, v in METRICS.items()}


def load(split: str) -> pd.DataFrame:
    return load_dataset(DATASET, "release_decisions", split=split).to_pandas()


FRAMES: dict[str, pd.DataFrame] = {}


def frame(split: str) -> pd.DataFrame:
    if split not in FRAMES:
        FRAMES[split] = load(split)
    return FRAMES[split]


def update(metric_label: str, split: str):
    try:
        df = frame(split)
    except Exception as e:  # the dataset is not reachable: say so, keep the page usable
        empty = pd.DataFrame(columns=["offline difference", "true conversion lift (pp)", "truth"])
        return f"Could not load `{DATASET}` ({type(e).__name__}). Check the dataset id and try again.", empty, None
    metric = LABEL_TO_METRIC[metric_label]
    s = summary(df, metric)
    if s["n"] == 0:
        return "This split has no release decisions.", points(df, metric), None
    text = (f"**{s['spearman']:.2f}** rank correlation with the true lift, and the same sign as the truth for "
            f"**{s['sign_agreement']:.0%}** of {s['n']} candidate-quarters.")
    return text, points(df, metric), misleading(df, metric)


theme = gr.themes.Base(primary_hue="indigo", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"])

with gr.Blocks(title="Offline vs truth") as demo:
    gr.Markdown("# Offline vs truth\nEvery dot is a release candidate in one quarter of a simulated marketplace "
                "where the true effect on homepage conversion is known. A good offline number puts them on a rising "
                "line.")
    with gr.Row():
        metric = gr.Dropdown(list(METRICS.values()), value=METRICS["discovery_diff"], label="Offline number")
        split = gr.Radio(["heldout", "dev"], value="heldout", label="Quarters")
    verdict = gr.Markdown()
    plot = gr.ScatterPlot(x="offline difference", y="true conversion lift (pp)", color="truth",
                          color_map={DECISIONS["ship"]: "#2f6f4f", DECISIONS["block"]: "#b4442c",
                                     DECISIONS["neutral"]: "#8a8f98"},
                          tooltip=["candidate", "quarter"], height=420)
    gr.Markdown("Red dots on the rising line gained conversion but should still be blocked: they hurt agent success, "
                "message honesty or one city.")
    gr.Markdown("### Where it points the wrong way")
    table = gr.Dataframe(interactive=False, wrap=True)
    for c in (metric, split):
        c.change(update, [metric, split], [verdict, plot, table])
    demo.load(update, [metric, split], [verdict, plot, table])

if __name__ == "__main__":
    demo.launch(theme=theme)
