# Detecting object changes across views of synthetic rooms

Can a vision-language model tell which object appeared or disappeared, and where? I made one edit in each of ten Blender rooms and gave four local models matching views before and after. I also showed them unchanged rooms. When the two sets of pictures were identical, **19 of 40 replies reported an edit**.

[Read the paper](paper/report.pdf) · [Explore the reviewed scores](research/EXP-010-author-reviewed-scores-2026-11-30.csv) · [Download the rooms and images](https://github.com/siddarak/spec-fall26/releases/tag/v1.0.0) · [Presentation](presentation/)

| Before | After |
| --- | --- |
| <img width="340" alt="Living room coffee table with a cream mug beside a pink mug" src="paper/figures/cases/room02-before.png"> | <img width="340" alt="The same table with the cream mug removed and the pink mug still present" src="paper/figures/cases/room02-after.png"> |

In this living room the cream mug disappeared. With five matched pairs, two models correctly said something had been removed. One named a television and the other a plant. This is why the paper scores the direction of change, the object, and its location separately.

## Results

The first two columns count correct **change labels** at five pairs. The third counts false alarms when five unchanged images were shown twice. The last column requires a correct label, object and location at ten pairs.

| Model | Added, 5 rooms | Removed, 5 rooms | False alarms, 10 repeats | Label + object + place, 10 rooms |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 E4B | 5/5 | 0/5 | 9/10 | 1/10 |
| Qwen3-VL 4B | 5/5 | 1/5 | 5/10 | 4/10 |
| Qwen3-VL 8B | 5/5 | 1/5 | 3/10 | 5/10 |
| Qwen3.5 4B | 5/5 | 2/5 | 2/10 | 5/10 |

The 280 primary replies cover 200 edited-room calls at 1, 3, 5, 7 and 10 pairs, plus 80 unchanged controls. Each call started fresh with a 32,768-token context. At five pairs all ten rooms were eligible. Across all checkpoints, 188 of 200 edited-room calls were eligible after review. An AI assistant familiar with the edits screened the views and coded replies. I revisited disputed images in seven rooms and adjudicated 18 object descriptions after the runs. [Author review](research/EXP-010-author-image-audit-2026-11-30.md)

These are ten edits. Boxes appeared only as additions, the camera order was fixed, and the two unchanged controls had different prompt wording. A comparison using the same object once as an addition and once as a removal would provide a better test of that difference.

## Reproduce the four tables

From the repository root, run this command with Python 3.10 or newer. The saved replies are included. Reproducing the tables takes no model calls or dataset download.

```sh
python3 check_report_tables.py
```

The script checks the 280 response hashes, scene labels and submitted image schedules against the manifests. It reconstructs the reviewed scores from the original coding and the author's decisions. Raw JSON files include the primary answer, extra observations, model digest, prompt and ordered image hashes. The reviewed score table links each row to its source file.

## Inspect the inputs or repeat inference

Download `synthetic-room-stimuli-v1.zip` from the [data release](https://github.com/siddarak/spec-fall26/releases/tag/v1.0.0). Extract it at the repository root to restore the recorded paths. It contains the 200 submitted PNGs and 20 Blender files. Verify the images locally:

```sh
python3 experiments/EXP-010-synthetic-rooms/study-runs/run_change_pilot.py --check-inputs
```

The [run protocols and local Ollama runner](experiments/EXP-010-synthetic-rooms/study-runs/) preserve the prompts and model digests. The [Blender generator](experiments/EXP-010-synthetic-rooms/change-pairs/build_ten_view_pilot.py) records how the ten matched views and scene edits were made. The [scene key](experiments/EXP-010-synthetic-rooms/change-pairs/researcher-only/ten-view-gold.json) is for evaluation. The model received only the prompt and the images.

The [original proposal](paper/original-proposal.pdf) asked whether two complementary views could identify a particular object. The final study kept the object-level question and used a known scene edit to score each reply. It leaves open whether any particular answer required combining views.

Siddhesh Darak · Cornell University · Fall 2026
