# Quarto paper

`template.qmd` is the clean fill-in template. The existing `paper.qmd` draft is
left untouched; use it only if you want to keep that version.

## Render

```bash
quarto render template.qmd --to pdf
quarto render template.qmd --to html
quarto preview template.qmd
```

If PDF rendering is unavailable, use HTML or can be exported to PDF from the
browser.

## Fill-in checklist

- [ ] Title, author, abstract, keywords
- [ ] Introduction motivation and contribution claims
- [ ] Related-work citations using `[@key]`
- [ ] Method notation and memory-kind description
- [ ] Setup details (dropout, weight decay, augmentation, prototypes)
- [ ] Headline table from `results/dogs_benchmark_summary.csv`
- [ ] Paired multi-seed table from `results/overfit_check.md`
- [ ] Ablations and calibration discussion
- [ ] Limitations and final claim
- [ ] Repository URL / archive ID

## Number sources

- `results/result_report.md` - headline benchmark
- `results/dogs_benchmark_summary.csv` - machine-readable mean/std values
- `results/overfit_check.md` - paired robustness and train-validation gap
- `results/better_architecture.md` - method rationale and negative result
- `results/reproducibility_manifest.json` - seeds, folds, hashes, configs, versions
