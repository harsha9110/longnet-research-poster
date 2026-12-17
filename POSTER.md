# LongNet research poster

Seminar: ML4NLU – Data and Pretraining, Universität Trier.

This repository contains a reconstructed Python/ReportLab poster generator based on the final seminar poster, not the original generation script. Its layout is not identical to the final PDF. The original PDF and figure assets are not included in this commit. No independent LongNet training or experimental reproduction was performed.

## Run

```sh
python -m pip install -r requirements.txt
python generate_poster.py
```

Output: `LongNet_Poster_Reconstructed.pdf`.

## Sources

- Paper: https://arxiv.org/abs/2307.02486
- Official implementation: https://github.com/microsoft/torchscale
- Dataset: https://huggingface.co/datasets/bigcode/the-stack

Reported numerical results are transcribed from the paper as summarized in the seminar poster. The proposed retrieval evaluation is future work, not a completed experiment.
