# TRACE: Theoretical Risk Attribution under Covariate-shift Effects

Code for the experiments in the paper

> Hosein Anjidani, S. Yahya S. R. Tehrani, Mohammad Mahdi Mojahedian, Mohammad Hossein Yassaee.
> **TRACE: Theoretical Risk Attribution under Covariate-shift Effects.**
> arXiv:2602.10588, 2026. [[arXiv]](https://arxiv.org/abs/2602.10588) [[PDF]](https://arxiv.org/pdf/2602.10588)

TRACE studies how a model's risk on the original (source) domain changes when a source-trained
predictor is replaced by one adapted on shifted data. It bounds the source-risk change using
fixed-model evaluation gaps, an output-disagreement (model-change) term, and a covariate-shift term
estimated with optimal transport or MMD.

## Repository layout

| Folder | Experiment in the paper |
|---|---|
| [`TRACE_synthetic_analysis/`](TRACE_synthetic_analysis/trace_bench) | Controlled synthetic benchmarks (Gaussian blobs shift, two-moons warp) |
| [`TRACE_active_selection_artifact/`](TRACE_active_selection_artifact) | Case study: active selection on DomainNet (real → painting) |
| [`TRACE_deployment_gate/`](TRACE_deployment_gate) | Case study: deployment gate on DomainNet (real → sketch, 20 candidates) |

Each folder has its own README and requirements file. The DomainNet experiments need a local copy of
[DomainNet](http://ai.bu.edu/M3SDA/); set its location via `data_root` in the corresponding config.

## Quick start (synthetic benchmark)

```bash
cd TRACE_synthetic_analysis
python -m pip install -r trace_bench/requirements.txt
python -m trace_bench.run --world blobs_shift --grid trace_bench/configs/blobs.yaml --use_sinkhorn --use_mmd --output trace_bench/reports/blobs
```

## Citation

```bibtex
@article{anjidani2026trace,
  title   = {{TRACE}: Theoretical Risk Attribution under Covariate-shift Effects},
  author  = {Anjidani, Hosein and Tehrani, S. Yahya S. R. and Mojahedian, Mohammad Mahdi and Yassaee, Mohammad Hossein},
  journal = {arXiv preprint arXiv:2602.10588},
  year    = {2026}
}
```
