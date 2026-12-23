# Evaluation protocol

## VQA

The question bank is a JSON array containing unique `id` values, an ordered `image` pair (UAV, UGV), `question`, four `options`, and the `answer` letter. Release records can also provide `marks` and `metadata`. The evaluator draws any reference boxes in `marks` on the corresponding images. It sends the aerial and ground images, question and answer options to the model. The scorer uses the answer key and metadata to calculate results.

The default response format is exactly one letter from A to D. For an explicit reasoning run, use `--thinking` and end the response with one `Final Answer: X` line. Multiple or malformed answers count as format failures and are scored as wrong. The evaluator uses the options in their published order. Saved question lists are checked for duplicate or unknown IDs.

Accuracy is correct responses divided by scored responses. The report includes micro accuracy, macro accuracy over task categories with scored responses, number of represented tasks, request failures, format failures and missing responses. The runner marks a run incomplete and exits with a nonzero status when requests fail or are missing. Compare runs on an identical bank and frozen selection with complete coverage.

Per-model reuse is scoped to the question-bank digest and inference settings. Results also record digests of the source images. Automatic reuse checks these values. Keep experimental runs with different question banks or model settings in separate output directories or model aliases.

## VLN

The evaluator provides the navigation instruction and the current aerial and ground images. All episodes use one declared step budget, with early termination for an explicit stop, invalid command or simulator vehicle rollover. Reference trajectories and goal locations are used to score episodes.

- **SR** is the fraction of episodes where the agent explicitly stops within the configured goal radius with no rollover.
- **OSR** is the fraction of episodes where the agent enters the goal region at any observed step, including the start.
- **SPL** multiplies episode success by reference path length divided by the greater of reference and executed length. Executed length sums the observed position changes between actions. The recorded reference trajectory supplies the reference length.
- **NE** is the raw Euclidean distance from the final observed position to the goal in meters.

The default settings are a 10 m goal radius and a 20-step budget. To compare a run with a paper result, check the task selection, model revision, simulator and camera configuration, action budget and scoring settings for that experiment.

## Construction and scope

The question generators consume structured geometry and human annotations. Collection scripts and available label tools cover representative capture and annotation steps. Complete simulator assets, all capture environments, all original geometry export steps and manually reviewed selection manifests are separate prerequisites for rebuilding the released corpus.

