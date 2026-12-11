(backend_architecture)=
# Backend architecture

`arviz-plots` separates statistical/data preparation from rendering through a layered architecture so that {class}`~arviz_plots.PlotCollection` and batteries-included plots work identically across `matplotlib`, `bokeh`, `plotly`, and `none`.

## Overview of layers

1. **Batteries-included plots (`src/arviz_plots/plots/`)**
   High-level functions (e.g., `plot_dist`, `plot_trace`) compute statistics with `arviz-stats`, build or reuse a {class}`~arviz_plots.PlotCollection`, and map {term}`visual` functions onto facets and aesthetics.
2. **Backend-agnostic visuals and `PlotCollection` (`src/arviz_plots/visuals/`, `src/arviz_plots/plot_collection.py`)**
   Functions in `arviz_plots.visuals` accept a `DataArray` and a `target` (a backend-specific {term}`plot` object stored in `viz_dt`), perform backend-agnostic argument handling, and dispatch to the matching backend module.
3. **Common backend interface (`src/arviz_plots/backend/`)**
   Each backend subpackage (`matplotlib`, `bokeh`, `plotly`, and `none`) implements the same set of functions with the same call signatures. Outside `arviz_plots.backend`, callers interact only with this common interface and never branch on backend-specific APIs.

## How backend dispatch works

`arviz-plots` resolves the active backend in two ways:

* **Explicit or configured backend name:** {meth}`~arviz_plots.PlotCollection.grid` and {meth}`~arviz_plots.PlotCollection.wrap` (as well as `show`, `savefig`, `set_figure_title`, `add_legend`, and `generate_aes_dt`) resolve `backend` (defaulting to `rcParams["plot.backend"]`) and dynamically import `arviz_plots.backend.<backend>` via `importlib.import_module`.
* **Inferred from a target object:** Visual functions in `arviz_plots.visuals` call `backend_from_object(target)` in `arviz_plots.plot_collection`. It inspects `target`:
  * `list` or `dict` targets map to `"none"`.
  * `arviz_plots.backend.plotly.core.PlotlyPlot` targets map to `"plotly"`.
  * Other backend objects (e.g., Matplotlib `Axes` or Bokeh figures) resolve from the top-level package name of `target.__module__`.

  `backend_from_object` then imports and returns `arviz_plots.backend.<backend>`.

## Structure of a backend subpackage

Each backend lives under `src/arviz_plots/backend/<name>/` and exposes its public functions in `__init__.py` (typically split across `core.py` and `legend.py`):

* **Grid and figure lifecycle:** `create_plotting_grid`, `scale_fig_size`, `show`, `savefig`, `set_figure_title`, `legend`
* **Theme and aesthetic defaults:** `get_background_color`, `get_default_aes`
* **Drawing primitives:** `line`, `multiple_lines`, `scatter`, `step`, `hist`, `histogram2d`, `hexbin`, `contour`, `contourf`, `fill_between_y`, `ciliney`, `vline`, `hline`, `vspan`, `hspan`, `text`
* **Axis and layout helpers:** `title`, `xlabel`, `ylabel`, `xlim`, `ylim`, `xscale`, `yscale`, `xticks`, `yticks`, `ticklabel_props`, `set_ticklabel_visibility`, `remove_ticks`, `remove_axis`, `grid`

The `none` backend (`src/arviz_plots/backend/none/`) serves as the reference interface (re-exported by `arviz_plots.backend.__init__`). Instead of rendering figures, it stores processed arrays and keyword arguments in plain `dict` and `list` structures, which allows testing and gallery/documentation scripts to run without any plotting library installed.

## Shared backend utilities

To avoid duplicating common logic across backends, `src/arviz_plots/backend/` provides two shared modules:

* **`alias_utils.py` (`create_aesthetic_handlers`, `get_contrast_colors`):**
  Generates an `expand_aesthetic_aliases` decorator for each backend using its `get_default_aes` and `get_background_color` functions. This expands cycle aliases (`C0`, `C1`, ...) for `color`, `facecolor`, `edgecolor`, `linestyle`, and `marker`, as well as background-contrast aliases (`B0`–`B3`) for color properties.
* **`utils.py` (`color_limits`):**
  Computes finite `(vmin, vmax)` bounds (falling back to `(0.0, 1.0)` or expanding constant ranges) consistently across backends.

## Adding or updating a backend

1. Implement every function exported by `arviz_plots.backend.none` with a matching signature under `src/arviz_plots/backend/<backend>/`.
2. Wrap plotting functions that accept aesthetics with `expand_aesthetic_aliases` from `create_aesthetic_handlers(get_default_aes, get_background_color)`.
3. Ensure `backend_from_object` in `src/arviz_plots/plot_collection.py` can identify your backend's target objects.
4. Run the test suite against your backend (`pytest` with the backend installed) to verify visual and interface parity.
