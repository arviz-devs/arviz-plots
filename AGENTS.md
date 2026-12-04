# Agent instructions for arviz-plots

ArviZ has an [AI usage policy](https://python.arviz.org/en/latest/contributing/ai_policy.html)
that covers all work in this repository. Read it before proposing changes. Do
not open issues or pull requests, post comments or mention maintainers on your
own. Report what you find to the person you are working with, who decides what
to submit and writes it up.

Prioritize problems that users see in figures of real posteriors. Correctness,
simplicity, parity between backends and reviewer time all count.

## Is this a bug?

- State what the plot is documented to show and who is affected. Separate a
  figure that shows something wrong on valid input from unsupported input, an
  opinionated default and a difference in how each plotting library renders.
- Reproduce it on current `main` through the `plot_*` functions or
  `PlotCollection`, on a posterior from a real model. The development version
  depends on `main` of arviz-base and arviz-stats, so install those too. The
  example datasets that the gallery uses, such as `centered_eight`, `radon` and
  `rugby` from `arviz_base.load_arviz_data`, are a good start.
- Behaviour reported against a release may already be gone on `main`. The
  `envelope` method of the rank and PIT plots was removed, for example.
- Look at the figure. The tests check that a plot runs and that the returned
  `PlotCollection` has the right contents, but they do not compare images.
  Render the figure on matplotlib, bokeh and plotly, before and after a change,
  and say what you saw.
- A failure on data built for the purpose is not enough evidence. A single draw,
  constant or all-NaN variables and argument combinations no analysis would use
  rarely occur in practice. If the figures for real posteriors do not change,
  there is nothing to fix.
- Rank findings by what a user sees. A figure that misleads matters most, such
  as values drawn under the wrong variable, facet or label, a band or reference
  line in the wrong place, or a legend that does not match the plot. A
  documented call that fails on a real dataset in one backend comes next. An
  error raised on input nobody would pass matters least.
- Matplotlib is forgiving. It flattens arrays and accepts keywords that bokeh
  and plotly reject, so a call that works on matplotlib can fail or draw nothing
  on the others. Check all three before calling something a bug or a fix.
- Fonts, spacing, sizes and interactivity differ between plotting libraries.
  That alone is not a bug.
- The batteries-included plots have opinionated defaults, such as the kind of
  marginal, the colours, the layout and which visuals are drawn. Preferring
  another default is not a bug. Issues labelled `discussion` or `question` are
  open design decisions, and a pull request that picks an answer does not settle
  them.
- Search open and closed issues and pull requests first. The problem may already
  be fixed, in progress or declined by a maintainer.
- Intervals, densities, ESS, PIT values and the other numbers in a figure are
  computed by arviz-stats. When a figure shows a wrong number, call the
  arviz-stats function on the same data. If the number is already wrong there,
  the problem belongs in arviz-stats. Problems with data conversion, labels or
  `rcParams` belong in arviz-base.
- Respect the layers. `arviz_plots.backend` wraps each plotting library behind
  the [common interface](docs/source/api/backend/index.rst),
  `arviz_plots.visuals` holds the backend-agnostic drawing functions,
  `PlotCollection` and `PlotMatrix` handle faceting and aesthetic mappings, and
  the `plot_*` functions put these together. A backend or visual function that
  misbehaves on input the layer above never passes is not broken.

## Is the fix worth its cost?

- Weigh the benefit to users against the added code, tests and maintenance. Do
  not add checks or branches for input that no real analysis produces.
- Fix the cause in the layer where it lives. When a visual hands the backends
  something the common interface does not allow, fix the visual instead of
  patching each backend.
- Every backend implements the same functions with the same signatures,
  including the `none` backend. A change to one needs the matching change in the
  others. Outside `arviz_plots.backend`, use only the common interface.
- Changes to a default, to a signature or to the name of a visual are design
  decisions even when the diff is small. Users customize plots through the keys
  of `visuals`, `aes_by_visuals` and `stats`, and the gallery examples do too.
  Propose the change in an issue first. The same goes for new plots and new
  arguments, which follow the
  [new plot guide](docs/source/contributing/new_plot.md).
- Statistical computation belongs in arviz-stats. Call it from the plot instead
  of reimplementing it here.
- Group related findings into one report. A separate issue or pull request for
  each speculative failure costs more review time than it is worth.

Test a fix with one focused test of the failing call. It should fail without the
fix and sit next to the existing tests for that plot. Parametrize it over
`backend` when the behaviour depends on the backend, and assert on the contents
of the returned `PlotCollection`. The `none` backend records what would be
drawn, which keeps those assertions simple. A rename or a docstring fix needs no
new test. When you report, give the user impact, the evidence and the trade-offs
briefly, and say which findings you set aside and why.

## Checks

- `tox -e check` runs the style checks and `tox -e test` runs the whole test
  suite on all backends. To run part of it, pass pytest arguments after `--`,
  for example `tox -e test -- -k plot_forest`.
- `--skip-mpl`, `--skip-bokeh` and `--skip-plotly` skip the tests of a backend,
  and `--save` writes the matplotlib figures from the tests to `test_images/`.
  See the [testing guide](docs/source/contributing/testing.md).
- Pytest treats warnings as errors, so a new warning on a tested path fails.
- `tests/test_hypothesis_plots.py` runs each plot over combinations of its
  arguments on the `none` backend, and a weekly job runs it with many more
  examples. Add new arguments there.
- `tox -e docs` runs every gallery example on every backend, and
  `tox -e nogallerydocs` skips the gallery and is much faster. A new plot needs
  a gallery example and an entry in `docs/source/api/plots.rst`. See the
  [documentation guide](docs/source/contributing/docs.md).
