# MSSTAN-PyG + Module A (learnable pooling ratio)

A PyTorch Geometric re-implementation of MSSTAN (Kong et al., IEEE TMI 2025) with:

- PyG graph batching of every sliding-window brain graph (`graphs.py`)
- a GPS graph-transformer spatial encoder (GIN message passing + global attention), `GPSConv`
- interchangeable pooling: MSSTAN's own GIN-scored top-k, PyG `TopKPooling` / `SAGPooling` / `ASAPooling`, and **Module A** (`LearnableRatioPool`)
- MSSTAN's Reformer LSH temporal attention, or full attention for comparison
- a clean evaluation protocol (inner validation split) plus MSSTAN's original one

## Files

| file | what it does |
|---|---|
| `prepare_data.py` | downloads ABIDE (or reads your MDD files) → one small `.pt` of ROI time series + labels |
| `graphs.py` | on GPU: sliding-window FC → top-20% thresholded graphs → one PyG disjoint batch |
| `model.py` | spatial encoder, pooling branches, Module A, temporal attention, classifier |
| `train.py` | repeated stratified k-fold training/eval, writes per-fold JSON |
| `summarize.py` | turns all runs into a markdown results table |
| `run_experiments.sh` | SLURM job-array template for the experiment list below |

## 1. Environment (on the cluster)

```bash
conda create -n msstan python=3.11 -y && conda activate msstan
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your cluster's CUDA
pip install -r requirements.txt
python -c "import torch, torch_geometric; print(torch.cuda.is_available(), torch_geometric.__version__)"
```

No compiled PyG extensions (torch_scatter, torch_sparse) are needed.

## 2. Smoke test (2 minutes, do this first)

```bash
python prepare_data.py --source synthetic --out synth.pt --synthetic_subjects 40
python train.py --data synth.pt --pool learnable --epochs 30 --temp_epochs 20 \
       --folds 4 --only_folds 0 --batch_size 8 --run_name smoke
```

You should see training accuracy reach 1.0 and `rho` move away from `[0.3, 0.5, 0.7]`.

## 3. Data

**ABIDE** (downloads a few hundred MB of ROI files from the PCP S3 bucket the first time; run on a node with internet):

```bash
python prepare_data.py --source abide --out abide.pt --total_len 230
```

It prints how many subjects have at least 100/150/176/196/230/280 timepoints. ABIDE scan length varies by site, so
`--total_len 230` (MSSTAN's setting) drops the shorter-scan sites. If too many subjects are dropped, rerun with a
smaller `--total_len` (and a smaller `--window` at train time) and state the choice in your report.

**REST-meta-MDD** (after your data-use application is approved): point it at the ROI signal files and a label CSV.

```bash
# labels.csv columns: subject,label[,site]   (label 1 = MDD, 0 = control)
python prepare_data.py --source folder --ts_dir /path/to/ROISignals --labels_csv labels.csv \
       --mat_key ROISignals --rois 0:90 --out mdd.pt --total_len 230
```

In REST-meta-MDD the subject IDs encode the group (`S<site>-1-xxxx` = MDD, `S<site>-2-xxxx` = control) and the AAL
regions are the first 116 columns of `ROISignals`. Check both against the dataset's own documentation before running.

## 4. Experiments

Default protocol: 10-fold stratified CV, 10% of each training fold held out for checkpoint selection. Add
`--select test` to reproduce the original code's (optimistic) protocol, which picks the checkpoint by test loss.

| # | question | command flags |
|---|---|---|
| E1 | baseline: MSSTAN-PyG | `--pool msstan --ratios 0.3 0.5 0.7` |
| E1b | same, paper protocol | `--pool msstan --select test` |
| E2 | PyG pooling operators | `--pool topk`, `--pool sag`, `--pool asap` |
| E3 | Module A, per-scale ratio | `--pool learnable --rho_mode scale` |
| E4 | Module A, per-subject ratio | `--pool learnable --rho_mode subject` |
| E5 | budget sensitivity | E3/E4 with `--budget 0`, `1e-3`, `1e-2` |
| E6 | init sensitivity | E3 with `--ratios 0.5 0.5 0.5` (do branches separate on their own?) |
| E7 | is LSH actually sparse? | E1 with `--temporal full`, and with `--bucket_size 11` |

`python summarize.py results/` prints the table for your report. For Module A runs, each fold JSON also stores
`rho_per_subject` (with `test_labels`), so you can compare the learned ratio between patients and controls.

## 5. Compute notes

- One mini-batch of 32 subjects × 66 windows = 2,112 graphs, ~190k nodes, ~3.4M directed edges. Fits on an A40/A100;
  lower `--batch_size` if you hit OOM. `--pool asap` is much heavier than the others.
- Time one epoch before launching everything. The defaults (`--epochs 500 --patience 100`) follow MSSTAN; for a class
  timeline, `--epochs 200 --patience 30 --repeats 1` is a reasonable first pass.
- Use `--only_folds 0 1 2 ...` to split one run across several jobs; per-fold JSONs land in the same run folder and
  `summarize.py` merges them.

## Differences from the original MSSTAN code

- The spatial encoder is `GPSConv(GINConv)` rather than MSSTAN's masked transformer. MSSTAN adds the adjacency as an
  attention bias; GPS uses the graph through a message-passing branch instead. Report this model as
  "MSSTAN-PyG (our re-implementation)" and use it as the baseline for Modules A/B.
- Node features are projected to `--hidden` (default 64) before the encoder.
- Windows: all `(L - window) / step + 1` windows are used (66 at defaults); the original builds 65 and pads with one
  zero window.
- AUC is computed from predicted probabilities (the original computes it from hard predictions).
- Checkpoint selection uses a validation split unless `--select test`.
