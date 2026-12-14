<!-- PRIVATE STAGING — not published. -->

# Reproduce the certificate-bounds figure

This regenerates the **figure** from the transcribed source table. It does **not** rerun any
certificate verifier or recompute the scientific results — those live in the source reports [S4],
which are not redistributed here.

## Requirements

- Python 3.x
- Matplotlib (the only non-stdlib dependency)

```powershell
pip install matplotlib
python scripts/render_period_bounds.py
```

Output: `figures/certified-period-radii.svg` and `.png`, plus the line
`Rendered 8 source-table observations; no numerical experiment rerun.`

## Verification status on the staging host (2026-12-10)

- **Not run here:** matplotlib is not installed on the Windows staging host, so the figure was not
  regenerated in this session. The committed `figures/*.png|svg` are the previously inspected
  renders carried over from the review packet; the input `data/certified_period_radii.json` is
  present and was read successfully.
- A fresh render should be produced in the release environment and the output compared to the
  committed figure before publication.
