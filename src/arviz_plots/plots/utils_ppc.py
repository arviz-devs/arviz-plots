"""Utility functions for PPC distribution and PIT plots."""

import warnings
from importlib import import_module

import arviz_stats
import numpy as np
import xarray as xr
from arviz_base import rcParams
from arviz_base.validate import validate_ci_prob, validate_or_use_rcparam, validate_sample_dims
from arviz_stats.ppc import warn_if_binary, warn_if_prior_predictive

from arviz_plots.plots.utils import (
    _compute_func,
    filter_aes_full,
    get_visual_kwargs,
    process_group_variables_coords,
)
from arviz_plots.plots.utils_plot_types import warn_if_discrete
from arviz_plots.visuals import line_x, scatter_x


def stack_sample_dims(data, sample_dims):
    """Combine `sample_dims` into a single ``sample`` dimension.

    A single sample dimension is renamed instead, as stacking fails when it is already
    called ``sample`` (e.g. the output of :func:`arviz_base.extract`).
    """
    if len(sample_dims) == 1:
        return data.rename({sample_dims[0]: "sample"}) if sample_dims[0] != "sample" else data
    return data.stack(sample=sample_dims)


def prepare_ppc_dist_data(
    dt,
    *,
    var_names,
    filter_vars,
    group,
    coords,
    sample_dims,
    kind,
    num_samples,
    plot_collection,
    backend,
    stats,
    require_observed=False,
    warn_discrete_dist=False,
    warn_prior_predictive=True,
):
    """Prepare data for PPC distribution and PIT plots."""
    kind = validate_or_use_rcparam(kind, "plot.density_kind")

    if backend is None:
        if plot_collection is None:
            backend = rcParams["plot.backend"]
        else:
            backend = plot_collection.backend

    plot_bknd = import_module(f".backend.{backend}", package="arviz_plots")

    predictive_dist = process_group_variables_coords(
        dt, group=group, var_names=var_names, filter_vars=filter_vars, coords=coords
    )
    sample_dims = validate_sample_dims(sample_dims, data=predictive_dist)
    pp_dims = [dim for dim in predictive_dist.dims if dim not in sample_dims]

    try:
        observed_dist = process_group_variables_coords(
            dt,
            group="observed_data",
            var_names=var_names,
            filter_vars=filter_vars,
            coords=coords,
        )
    except KeyError as err:
        if require_observed:
            raise err
        observed_dist = None

    warn_if_binary(observed_dist, predictive_dist)
    if warn_discrete_dist:
        warn_if_discrete(observed_dist, predictive_dist, kind)

    if warn_prior_predictive:
        warn_if_prior_predictive(group)

    n_pp_samples = int(
        np.prod([predictive_dist.sizes[dim] for dim in sample_dims if dim in predictive_dist.dims])
    )
    if num_samples > n_pp_samples:
        num_samples = n_pp_samples
        warnings.warn("num_samples is larger than the number of predictive samples.")

    if kind == "dot" and stats is not None:
        stats.setdefault("predictive_dist", {"top_only": True})

    rng = np.random.default_rng(4214)
    pp_sample_ix = rng.choice(n_pp_samples, size=num_samples, replace=False)
    predictive_dist_sub = stack_sample_dims(predictive_dist, sample_dims).isel(sample=pp_sample_ix)

    return plot_bknd, pp_dims, sample_dims, predictive_dist, predictive_dist_sub, observed_dist


def get_suspicious_mask_ds(observed_dist, pit_dt, alpha, gamma, method):
    """Compute most suspicious observations based on PIT uniformity test results."""
    pit_ds = pit_dt["ecdf_pit"].dataset[list(observed_dist.data_vars)]
    p_values, _, shapley_vals = pit_ds.azstats.uniformity_test(dim=pit_ds.dims, method=method)

    highlight = (shapley_vals > gamma) & (p_values < alpha)
    return xr.Dataset(
        {
            var: highlight[var].rename(
                {dim: next(iter(pit_ds[var].dims)) for dim in da.dims if "pit_dim" in dim}
            )
            for var, da in highlight.items()
        }
    )


def get_show_observed_as(group, summary=True):
    """Return how a predictive check plot shows the observed data by default.

    Parameters
    ----------
    group : str
        Predictive group being plotted.
    summary : bool, default True
        Whether the plot can summarize the observed data with a point interval.
        If False, "summary" falls back to "full".

    Returns
    -------
    str
        "full" for groups other than "prior_predictive", otherwise
        ``rcParams["plot.prior_predictive_observed"]``: "none", "summary" or "full".
    """
    if group != "prior_predictive":
        return "full"
    show_observed_as = rcParams["plot.prior_predictive_observed"]
    if show_observed_as == "summary" and not summary:
        return "full"
    return show_observed_as


def plot_observed_summary(
    plot_collection,
    observed_dist,
    *,
    show_observed_as,
    visuals,
    aes_by_visuals,
    stats,
    ci_prob=None,
    point_estimate=None,
    coords=None,
):
    """Plot a point estimate and credible interval of the observed data.

    Draws the "observed_interval" and "observed_point" visuals, reducing all dimensions
    of `observed_dist`. Both default to False unless `show_observed_as` is "summary".

    Parameters
    ----------
    plot_collection : PlotCollection
    observed_dist : Dataset or None
    show_observed_as : {"none", "summary", "full"}
    visuals, aes_by_visuals, stats : mapping
        Read for the "observed_interval" and "observed_point" keys.
    ci_prob : float, optional
        Defaults to ``rcParams["stats.ci_prob"]``. The kind of interval is
        ``rcParams["stats.ci_kind"]``.
    point_estimate : {"mean", "median", "mode"}, optional
        Defaults to ``rcParams["stats.point_estimate"]``.
    coords : mapping, optional
        Set as ``plot_collection.coords`` while plotting.

    Returns
    -------
    PlotCollection
    """
    default = None if show_observed_as == "summary" else False
    ci_kwargs = get_visual_kwargs(visuals, "observed_interval", default)
    pe_kwargs = get_visual_kwargs(visuals, "observed_point", default)
    if observed_dist is None or (ci_kwargs is False and pe_kwargs is False):
        return plot_collection

    ci_prob = validate_ci_prob(ci_prob)
    ci_kind = rcParams["stats.ci_kind"]
    point_estimate = validate_or_use_rcparam(point_estimate, "stats.point_estimate")
    sample_dims = list(observed_dist.dims)

    previous_coords = plot_collection.coords
    if coords is not None:
        plot_collection.coords = coords

    summaries = (
        ("observed_interval", ci_kwargs, getattr(arviz_stats, ci_kind), {"prob": ci_prob}, line_x),
        (
            "observed_point",
            pe_kwargs,
            getattr(arviz_stats, point_estimate),
            {"round_to": "none"},
            scatter_x,
        ),
    )
    for name, vis_kwargs, func, func_kwargs, visual in summaries:
        if vis_kwargs is False:
            continue
        reduce_dims, active_dims, vis_aes, vis_ignore = filter_aes_full(
            plot_collection, aes_by_visuals, name, sample_dims
        )
        stats_value = stats.get(name, {})
        if isinstance(stats_value, xr.Dataset):
            summary = stats_value
        else:
            summary = _compute_func(
                func,
                observed_dist,
                active_dims=active_dims,
                reduce_dims=reduce_dims,
                kwargs={**stats_value, **func_kwargs},
            )
        if "color" not in vis_aes:
            vis_kwargs.setdefault("color", "B1")
        plot_collection.map(visual, name, data=summary, ignore_aes=vis_ignore, **vis_kwargs)

    plot_collection.coords = previous_coords
    return plot_collection
