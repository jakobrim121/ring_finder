# WCTE analytic ring finder

Reconstruct Cherenkov rings from one event's PMT IDs, measured charge and hit
times. The analytic fitter returns a ring count and the measured charge
assigned to each ring and to background.

## Run the tutorial notebook

Use Python 3.11 or 3.12 on Linux or macOS.

```sh
git clone --branch analytic-fitter https://github.com/jakobrim121/ring_finder.git
cd ring_finder
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
jupyter lab examples/WCTE_Ring_Finder_Tutorial.ipynb
```

Open the [tutorial notebook](examples/WCTE_Ring_Finder_Tutorial.ipynb) to see
the fitted displays on GitHub. Run it top to bottom to reproduce them. The
example runs offline after dependency installation. The first fit for each
detector geometry can be slower while numerical kernels compile.

| Example | Input |
| --- | --- |
| Simulated 300 MeV pion | Digitized hits from WCSim event 0 |
| Real WCTE pion | Detector-only ROOT excerpt of Run 2079 entry 15 and its active-PMT survey |

The ROOT excerpt contains one entry at index 0 and preserves event number
15. The notebook applies the PMT readout mask and an upstream time window,
then converts the run's calibrated ADC to PE. Apply your own event selection,
trigger association and charge calibration before fitting real data.

## Fit your arrays

```python
from wcte.api import fit_hits

prediction, hypotheses, diagnostics = fit_hits(
    pmt_ids, charges_pe, times_ns,
    incoming_particle="pion",
    count_method="analytic_track_evidence",
    min_track_pmts=15,
    track_merge_angle_deg=7,
)
ring_count = prediction["fractions"].shape[1] - 1
```

- Pass aligned one-dimensional arrays for a single event. Use PE for charge
  and ns for time. Use WCTE IDs encoded as `100 * slot + position` with
  zero-based positions. For zero-based WCSim tube IDs, pass
  `pmt_id_space="wcsim"`.
- The incoming particle hypothesis can be a pion, proton or muon.
- The fitter selects prompt hits in `[-8, +7)` ns around the event's peak.
  Pass `prompt_window_ns=(low, high)` to supply your own final gate in the
  input clock. The likelihood uses that same half-open interval.
- The analytic path compares diffuse, optical and finite-track hypotheses
  using charge and first-pulse timing. It accounts for unhit active PMTs.
  With repeated prompt pulses on the same PMT, it uses the charge-only
  comparison.
- The 15-PMT support threshold and 7° merge angle reproduce the benchmark
  settings. Support is a sum of inferred PMT detection probabilities.
  Adjacent supported sections of a connected track can share a ring when
  their turn falls within the merge angle.
- Column zero of `fractions` and `shared_charge_pe` is background. Each
  later column is a fitted ring. Rows correspond to retained pulses, and
  `input_indices` maps them back to the original inputs.

The tutorial and commands here select the analytic fitter explicitly.
Calls that omit `count_method` continue to use the released trained fitter.
The analytic track-evidence method uses the analytic charge partition and
requires no trained count or partition model.

For surveyed data, set `WCTE_SURVEY` before the first in-process fit. A
survey NPZ contains `pmt_ids`, `positions_mm`, `inward_normals`,
`module_slots` and `module_centers_mm`. Use one survey per process.
`wcte.session.fit_event` starts a separate process and takes a `survey`
argument, which lets the notebook fit both detector configurations.

## Run from the command line

Install the base package with `python -m pip install -e .`, then run the
simulation example from the repository root.

```sh
python -m wcte --input examples/data/wcsim_pion_300mev_event0.npz \
  --incoming-particle pion --count-method analytic_track_evidence \
  --min-track-pmts 15 --track-merge-angle-deg 7 --output fit-output
```

The input NPZ has `raw_pmt_ids`, `charges` and `times`. The CLI defaults
to WCSim IDs. Use `--pmt-id-space wcte` and `--survey FILE` for surveyed
WCTE data. For batch fits, use `--events MANIFEST.json` with an `events`
list whose rows contain `file`, `event` and `incoming_particle`. Paths
are relative to the manifest. `--workers N` fits events in parallel.

| Output | Contents |
| --- | --- |
| `prediction.npz` | Retained PMTs, charges, input indices, fractional shares, shared PE and display labels |
| `original_fit.json` | Selected hypothesis and its competitors |
| `comparison.json` | Fitter options, supporting evidence and timing |
| `runs.json` | Event IDs, ring counts, output paths and CPU timings |

## Source layout

| Path | Purpose |
| --- | --- |
| `wcte/api.py`, `wcte/cli.py`, `wcte/session.py` | Array, command-line and isolated-process entry points |
| `wcte/fast_track_search.py`, `wcte/track_reviews.py`, `wcte/track_selection.py` | Analytic hypothesis search, evidence and ring selection |
| `wcte/model/`, `wcte/data/`, `wcte/track_models/` | Detector geometry, optical models, transport and calibration |
| `wcte/reviews/` | Track and light hypotheses and charge assignment |
| `wcte/display.py`, `wcte/display_data/` | Detector projection and event displays |
| `examples/` | Tutorial and its two example inputs |
| `tests/` | Check the ring definition and analytic reconstruction with `python -m unittest discover -s tests -v` |

The detector projection uses the LicketyFit event display. Third-party
notices are in `licenses/`.
[LicketyFit event display](https://github.com/jakobrim121/LicketyFit_official/tree/main/event_display)
