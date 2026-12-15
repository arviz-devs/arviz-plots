"""Utility functions for PPC distribution and PIT plots."""

import warnings
from importlib import import_module

import numpy as np
import xarray as xr
from arviz_base import rcParams
from arviz_base.validate import validate_or_use_rcparam, validate_sample_dims
from arviz_stats.ppc import warn_if_binary, warn_if_prior_predictive

from arviz_plots.plots.utils import process_group_variables_coords
from arviz_plots.plots.utils_plot_types import warn_if_discrete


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
