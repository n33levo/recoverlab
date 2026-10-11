# Labeled capture receipts

The actual media and raw downloaded files remain in `.scratch/` inside this
repository. This directory keeps their compact verification record in Git.

- `manifest.json`: clean capture source `7a70e42`, frozen simulation provenance,
  recorded episode identities, frame times, external revision, hashes, and license.
- `disect-summary.json`: all nine imported force traces and the full cylinder
  motion recording. There are 9,226 force samples, 22 node states, and 16,652
  recorded nodes; these are published simulation measurements.
- `browser-checks.json`: desktop/narrow gallery checks. Eleven labeled images
  loaded; all six GIFs had the expected frame counts and nonblank frames;
  browser animation changed pixels; local links resolved. No errors, network
  requests, or horizontal overflow.
- `pytest.log`: 79 passing tests, including capture and external-data validation.
- `SHA256SUMS`: checksums relative to `.scratch/gallery-02/`. Verify them from
  that capture directory, not this receipts directory.

Read [data selection and visual methods](../../docs/DATA_AND_VISUALS.md) before
reusing the external reference. It supports cutting-force/motion analysis;
it is not relabeled as retainer-extraction training data or a physical robot test.

Source data: [DiSECt, Heiden et al., RSS 2021](https://github.com/NVlabs/DiSECt/tree/ff90165070335bb8033000373d2d20c6aac13edd/dataset),
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Derived visuals use projection, displacement coloring, and force plotting.
