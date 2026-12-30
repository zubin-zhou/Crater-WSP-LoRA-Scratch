# Why higher recall can give a worse density contrast

Run **python -B analysis/mars/density.py** from the repository root with NumPy.
The full replay includes this check. It reads the existing matched block counts
in original.npz, regional.npz and regions/blocks.npz and checks their hashes.
No training, new detections or rematching takes place.

## Equation (4) and Appendix E.1

For the 20 to <40 km bin, sum counts and area across retained blocks.
Average the 20 lists before dividing by area in millions of square kilometres.
Let r denote catalog density, f the fraction missed and x net density entering
the bin through sizing errors. Recovered density is r(1 − f) + x.
Taking east minus west, the signed error is

    −mean(f) Δr − mean(r) Δf + Δx

Each mean weights the two windows equally. The LoRA terms round to
1.28, 10.70 and 2.18. Their unrounded sum rounds to 14.15.
With catalog diameters, drop the last term. Matching still uses diameter.
LoRA minus Mean WSP in absolute error changes from −0.26 to +4.07
when estimated diameters replace catalog diameters.

Each omission removes the same band and area from both strips.
Band 4 corresponds to 21–22°S. The catalog order flips in 6 of 14 cases.
LoRA has higher absolute error in 6 with catalog sizing and 13 with estimated
sizing. These overlapping subsets measure sensitivity, not independent trials.

## Appendix I

For both detector families combined, report **shortfall** in the highland
minus volcanic contrast. This equals the signed error for volcanic minus
highland. The final two columns give volcanic and highland miss fractions.
In the south, the miss-rate gap grows from 40.55 to 50.82 percentage points.
The three changes in shortfall sum to −15.71 + 7.01 + 0.29 = −8.41.
Only ten eligible large craters lie in the southern volcanic window.

These are post hoc accounting checks. They do not identify terrain effects,
estimate jointly missed craters or establish a stable ranking across regions.

## Shared omissions

For Appendix E.1 in v57.6, run
`python -B analysis/mars/shared_omissions.py` from the repository root.
The full replay also passes `analysis/mars/original.npz` as an argument
to verify the inputs against the published block counts with NumPy.

Suppose only the eastern interior has additional craters of 20 to under
40 km that the catalog and all three routes missed. Keep predictions,
areas and matches fixed. Each extra crater raises the east minus west
catalog contrast by 1 / 0.280296 craters per million square kilometres.
One changes the sign from -2.36 to +1.20. Four put the reference above
the midpoint of the two estimates (9.75), where Selected LoRA becomes
closer than Mean WSP with estimated diameters. These thresholds apply
only to this scenario. They give no estimate of actual omissions.
