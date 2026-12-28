# Same-donor comparison on held-out Mars regions

This post hoc analysis follows the registered comparison in Table 10 and the subsequent Appendix W checks. It does not replace either. Run `python -B replay.py` from this folder with Python 3.9+ and NumPy 2.0.2. Compare stdout with results.json at absolute tolerance 1e-8.

The axes of C in counts.npz are rule (original and strict), route (W Mean WSP, H screened donor with only a fitted head, A Selected LoRA), region, training draw, split, detector and paired latitude block. N gives the complete-site denominators by region and block. The threshold is 20 km. Full lists were rematched before filtering. The two regions have equal weight. Detector order is ring contrast, edge voting. The H and A encoders start from the same lunar donor. Each uses its original calibrated threshold. The comparison measures the effect of permitting low-rank updates during fitting under that protocol.

Contrasts are H minus W and A minus H, first original then strict. Each row gives estimate and simultaneous 95% limits in percentage points. Leave gives minima and maxima after removing one paired block. Detector and regional estimates are descriptive. The bounds in audit.json use alternative maximum matchings of the fixed lists. They are archived diagnostics, not sampling intervals. The script starts from aggregate counts and does not reconstruct matches, regenerate predictions or train models.

Run python -B analysis/mars/same-donor/check.py from the repository root to verify counts shared with Appendix W and replay Table 50. W denotes M in the paper. All four simultaneous intervals include zero.

Only project-generated aggregate statistics and analysis code are supplied. Sources include [Robbins and Hynek (2012), corrected Mars catalog](https://craters.sjrdesign.net/), [Viking MDIM 2.1](https://astrogeology.usgs.gov/search/map/viking_mdim2_1_grayscale_global_mosaic_232m) and [DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Upstream terms remain applicable to their respective materials.
