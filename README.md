# SCOUT_sqbot

**S**uggests **C**andidates **O**f **U**nlabelled images **T**o annotate: active learning for object
detection on a SQUIDLE+ annotation set, as a bot for the acfr-sqbot dashboard. Each run is one round:
SCOUT trains a detector on the images people have reviewed, picks the next images to annotate,
flags them for review and suggests boxes on them. Round 0 picks typical images (TypiClust on DINOv2
features) and, given a few exemplar boxes, suggests boxes with SAM3-FSOD.

How to use SCOUT, its options and the annotation loop: the model's README in acfr-sqbot
(`models/hdoig/scout/README.md`).

## What's here

| Package | What |
|---|---|
| `odal_bot` | The bot, `odal_bot.scout.Scout`, and its method config `scout_cus.yaml` |
| `odal_squidle` | SQUIDLE+ annotations to COCO and back |
| `odal` | The method's runtime: training and prediction (YOLO), selection (CUS, TypiClust), test-set scoring, DINOv2 features, SAM3-FSOD |

`src/` is **exported** from the canonical research repository (od-active-learning,
`scripts/export_satellite.py scout_sqbot`); `EXPORT.json` records the commit it came from. Don't edit
`src/` here: change it there and export again. This README, `pyproject.toml` and `.gitignore` are
owned here.

## Installing (acfr-sqbot)

acfr-sqbot's workspace member `sqbot-odal` (`bots/odal/pyproject.toml`) depends on this repository
by a pinned git commit, with the `fsod` extra for round 0's suggestions:

    uv sync --package sqbot-odal

It needs acfr-sqbot's `feature/odal` pieces: SCOUT's runbot.yaml and panel templates, and
`bots/al_state`.

**Weights** go to the model store (`_weights/hdoig/scout/`): the SAM3 checkpoint `sam3.pt` is
fetched from Hugging Face `facebook/sam3` on first use (the runbot.yaml's `model_file`; needs
`HF_TOKEN` with access to the gated model), and Ultralytics downloads `yolo26s.pt` beside it. DINOv2
comes through `torch.hub`.

## Licences

Ultralytics (YOLO) is AGPL-3.0. SAM3 has Meta's SAM licence; check both before offering SCOUT
outside the project.
