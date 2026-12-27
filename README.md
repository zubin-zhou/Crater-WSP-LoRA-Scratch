<h1 align="center">AI4PS</h1>
<p align="center"><strong>Weight-Space Programming, LoRA or Training from Scratch?<br>How Model Choice Shapes Planetary Crater Counts</strong></p>
<p align="center">
  <a href="https://raw.githubusercontent.com/zubin-zhou/AI4PS/main/kits/AI4PS-Quickstart.zip"><strong>Quickstart ZIP</strong></a> &nbsp;·&nbsp;
  <a href="#reproduce-the-results">Run locally</a> &nbsp;·&nbsp;
  <a href="docs/guide.md">Experiment guide</a> &nbsp;·&nbsp;
  <a href="https://codeload.github.com/zubin-zhou/AI4PS/zip/refs/heads/main">Full ZIP</a>
</p>
<p align="center">Moon &nbsp;·&nbsp; Mars &nbsp;·&nbsp; Mercury &nbsp;·&nbsp; Ceres<br>4 planetary bodies &nbsp; / &nbsp; 2 CNNs &nbsp; / &nbsp; 2 vision transformers</p>

**Weight-space programming (WSP)** combines aligned donor weights. **LoRA** learns low-rank updates. **Training from scratch** starts from random weights.

**Which training strategy recovers more craters in the right size bin when a survey team can inspect only a fixed number of candidates?**

![Eastern Mars. Scratch comes closest to the catalog share of large craters but retains only 5.50 of 31 per list, compared with 11.50 for selected LoRA.](docs/overview.png)

On eastern Mars, training from scratch gets close to the catalog fraction of large craters (28.22% vs 29.25%). Yet it keeps only **5.50 of 31** large sites per list. Tracing the same sites across routes reveals which craters went missing and which crossed the 20 km boundary.

## Reproduce the results

**Quickstart** · Download the [small ZIP](https://raw.githubusercontent.com/zubin-zhou/AI4PS/main/kits/AI4PS-Quickstart.zip), extract it, and open a terminal next to `reproduce.py`. Python 3.9+ is enough. No packages, GPU, account or network connection are needed after extraction.

```bash
python reproduce.py
```

On Windows, `py reproduce.py` also works. On macOS or Linux, try `python3`. The command checks three CSV files and prints the comparisons below. Its last line should read

```text
LoRA vs WSP: +4.40 large sites/list = +3.15 net recoveries +1.25 net size corrections
```

| Question | What to inspect | Open the records |
|:--|:--|:--|
| **Q1** When does each route lead? | Compare 12 and 96 fitting tiles. A screened single donor leads on grayscale at 12. At 96, selected LoRA and scratch both surpass all five CNN WSP rules on average. | [Four-body results](data/cnn.csv) |
| **Q2** Which training choices drive the gap? | Hold full updates fixed. Pretraining adds 19.01 to 38.88 recall points on the Moon and western Mars across two ViTs. | [Initialization controls](data/vit.csv) |
| **Q3** Which craters enter the size distribution? | Follow 275 complete sites across 20 paired lists per strip. Use `python reproduce.py --strip both` for both regions. | [5,500 paired records](data/sites.csv) |

### Full statistical replay

Download the [full repository](https://codeload.github.com/zubin-zhou/AI4PS/zip/refs/heads/main) and extract it, or run `git clone https://github.com/zubin-zhou/AI4PS.git` and `cd AI4PS`. In the repository root, use a fresh Python 3.9–3.12 environment.

```bash
python -m pip install -r requirements.txt
python reproduce.py --full
```

The full run checks manuscript values against stored experimental outputs, reruns paired analyses and verifies that the three quickstart exports agree byte for byte. It works in a temporary directory. The final line is `PASS  Full replay and all three quickstart exports agree.`

**Scope** · This release supports statistical reproduction from archived records. Model fitting, raw imagery, weights, and new GPU measurements are outside the replay. Full fine-tuning is an initialization and resource control. See the [guide](docs/guide.md) for denominators, data providers, matching assumptions and table coverage.

<details>
<summary>Version and earlier experiments</summary>

This release accompanies manuscript revision 44. Record the Git commit when reporting results. The [earlier 960-record study](legacy/) uses a different protocol. Its command is `python legacy/reproduce.py`. Keep its results separate from this release.

</details>
