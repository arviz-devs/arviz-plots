"""ppc t-stat plot code."""

from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any, Literal

import numpy as np
import xarray as xr
from arviz_base import rcParams
from arviz_base.labels import BaseLabeller
from arviz_base.validate import validate_dict_argument, validate_sample_dims
from arviz_stats.ppc import warn_if_binary

from arviz_plots.plot_collection import PlotCollection
from arviz_plots.plots.dist_plot import plot_dist
from arviz_plots.plots.utils import (
    get_visual_kwargs,
    process_group_variables_coords,
    set_wrap_layout,
)
from arviz_plots.plots.utils_ppc import get_show_observed_as, stack_sample_dims
from arviz_plots.visuals import scatter_x


def plot_ppc_tstat(
    dt,
    *,
    var_names=None,
    filter_vars=None,
    group="posterior_predictive",
    coords=None,
    sample_dims=None,
    t_stat="median",
    kind=None,
    point_estimate=None,
    ci_kind=None,
    ci_prob=None,
    data_pairs=None,
    plot_collection=None,
    backend=None,
    labeller=None,
    aes_by_visuals: Mapping[
        Literal[
            "dist",
            "observed_tstat",
            "credible_interval",
            "point_estimate",
            "point_estimate_text",
            "title",
            "rug",
        ],
        Sequence[str],
    ] = None,
    visuals: Mapping[
        Literal[
            "dist",
            "observed_tstat",
            "credible_interval",
            "point_estimate",
            "point_estimate_text",
            "title",
            "rug",
            "remove_axis",
        ],
        Mapping[str, Any] | bool,
    ] = None,
    stats: Mapping[
        Literal["dist", "credible_interval", "point_estimate"], Mapping[str, Any] | xr.Dataset
    ] = None,
    **pc_kwargs,
):
    """
    Plot Bayesian t-stat for observed data and posterior/prior predictive.

    Parameters
    ----------
    dt : DataTree
        If group is "posterior_predictive", it should contain the ``posterior_predictive`` and
        ``observed_data`` groups. If group is "prior_predictive", it should contain the
        ``prior_predictive`` group.
    var_names : str or list of str, optional
        One or more variables to be plotted.
        Prefix the variables by ~ when you want to exclude them from the plot.
    filter_vars : {None, “like”, “regex”}, default=None
        If None, interpret var_names as the real variables names.
        If “like”, interpret var_names as substrings of the real variables names.
        If “regex”, interpret var_names as regular expressions on the real variables names.
    group : str,
        Group to be plotted. Defaults to "posterior_predictive".
        It could also be "prior_predictive".
    coords : dict, optional
    sample_dims : str or sequence of hashable, optional
        Dimensions to reduce unless mapped to an aesthetic.
        Defaults to ``rcParams["data.sample_dims"]``
    t_stat : str, float, or callable() default "median"
        Test statistics to compute from the observations and predictive distributions.
        Allowed strings are “mean”, “median”, “std”, “var”, “min”, “max”, “iqr”
        (interquartile range) and “mad” (median absolute deviation). Alternative a
        quantile can be passed as a float (or str) in the interval (0, 1). Finally,
        a user defined function is also accepted.
    kind : {"kde", "hist", "ecdf", "dot"}, optional
        How to represent the marginal density.
        Defaults to ``rcParams["plot.density_kind"]``
    point_estimate : {"mean", "median", "mode"}, optional
        Which point estimate to plot. Defaults to rcParam :data:`stats.point_estimate`
    ci_kind : {"eti", "hdi"}, optional
        Which credible interval to use. Defaults to ``rcParams["stats.ci_kind"]``
    ci_prob : float, optional
        Indicates the probability that should be contained within the plotted credible interval.
        Defaults to ``rcParams["stats.ci_prob"]``
    plot_collection : PlotCollection, optional
    backend : {"matplotlib", "bokeh", "plotly"}, optional
    labeller : labeller, optional
    data_pairs : dict, optional
        Dictionary of keys prior/posterior predictive data and values observed data variable names.
        If None, it will assume that the observed data and the predictive data have
        the same variable name.
    aes_by_visuals : mapping of {str : sequence of str}, optional
        Mapping of visuals to aesthetics that should use their mapping in `plot_collection`
        when plotted. Valid keys are the same as for `visuals` exept for "remove_axis"
    visuals : mapping of {str : mapping or bool}, optional
        Valid keys are:

        * dist -> depending on the value of `kind` passed to:

          * "kde" -> passed to :func:`~arviz_plots.visuals.line_xy`
          * "ecdf" -> passed to :func:`~arviz_plots.visuals.ecdf_line`
          * "hist" -> passed to :func: `~arviz_plots.visuals.step_hist`
          * "dot" -> passed to :func:`~arviz_plots.visuals.scatter_xy`

        * observed_tstat -> passed to :func:`~arviz_plots.visuals.scatter_x`.
        * credible_interval -> passed to :func:`~arviz_plots.visuals.line_x`. Defaults to False.
        * point_estimate -> passed to :func:`~arviz_plots.visuals.scatter_x`. Defaults to False.
        * point_estimate_text -> passed to :func:`~arviz_plots.visuals.point_estimate_text`.
          Defaults to False.
        * title -> passed to :func:`~arviz_plots.visuals.labelled_title`
        * rug -> passed to :func:`~arviz_plots.visuals.scatter_x`. Defaults to False.
        * remove_axis -> not passed anywhere, can only be ``False`` to skip calling this function

        If group is "prior_predictive", observed_tstat is plotted unless
        ``rcParams["plot.prior_predictive_observed"]`` is "none". This plot has no summary
        of the observed data, so "summary" shows observed_tstat too.

    stats : mapping, optional
        Valid keys are:

        * dist -> passed to kde, ecdf, ...

    **pc_kwargs
        Passed to :class:`arviz_plots.PlotCollection.wrap`

    Returns
    -------
    PlotCollection


    Examples
    --------
    Use 25th percentile (quantile 0.25) as t-statistic

    .. plot::
        :context: close-figs

        >>> from arviz_plots import plot_ppc_tstat, style
        >>> style.use("arviz-variat")
        >>> from arviz_base import load_arviz_data
        >>> dt = load_arviz_data('radon')
        >>> plot_ppc_tstat(dt, t_stat="0.25")

    Define custom t-statistic function and plot histogram

    .. plot::
        :context: close-figs

        >>> def cv(x):
        >>>     return np.std(x, axis=0) / np.mean(x, axis=0)
        >>> plot_ppc_tstat(dt, t_stat=cv, kind="hist")


    Use median as t-statistic and plot point-interval

    .. plot::
        :context: close-figs

        >>> azp.plot_ppc_tstat(
        >>>     dt,
        >>>     visuals={
        >>>         "dist": False,
        >>>         "credible_interval": {},
        >>>         "point_estimate": {},
        >>>     }
        >>> )


    .. minigallery:: plot_ppc_tstat


    """
    if group not in ("posterior_predictive", "prior_predictive"):
        raise TypeError(
            "`group` argument must be either `posterior_predictive` or `prior_predictive`"
        )
    aes_by_visuals = validate_dict_argument(aes_by_visuals, (plot_ppc_tstat, "aes_by_visuals"))
    visuals = validate_dict_argument(visuals, (plot_ppc_tstat, "visuals"))
    stats = validate_dict_argument(stats, (plot_ppc_tstat, "stats"))

    if labeller is None:
        labeller = BaseLabeller()

    if backend is None:
        if plot_collection is None:
            backend = rcParams["plot.backend"]
        else:
            backend = plot_collection.backend

    plot_bknd = import_module(f".backend.{backend}", package="arviz_plots")

    if data_pairs is None:
        data_pairs = (var_names, var_names)
    else:
        data_pairs = (list(data_pairs.keys()), list(data_pairs.values()))

    predictive_dist = process_group_variables_coords(
        dt, group=group, var_names=data_pairs[0], filter_vars=filter_vars, coords=coords
    )
    sample_dims = validate_sample_dims(sample_dims, data=predictive_dist)

    if "observed_data" in dt:
        observed_dist = process_group_variables_coords(
            dt,
            group="observed_data",
            var_names=data_pairs[1],
            filter_vars=filter_vars,
            coords=coords,
        )
    else:
        observed_dist = None

    warn_if_binary(observed_dist, predictive_dist)

    # we use observed_tstat_kwargs as a flag to indicate if
    # we should compute and plot the observed t-statistics
    observed_tstat_kwargs = get_visual_kwargs(
        visuals,
        "observed_tstat",
        False if get_show_observed_as(group, summary=False) == "none" else None,
    )

    predictive_dist = stack_sample_dims(predictive_dist, sample_dims)
    reduce_dim = [dim for dim in predictive_dist.dims if dim != "sample"]
    if t_stat in ["mean", "median", "std", "var", "min", "max"]:
        predictive_dist = getattr(predictive_dist, t_stat)(dim=reduce_dim)
        if observed_tstat_kwargs is not False:
            observed_dist = getattr(observed_dist, t_stat)()
        visuals.setdefault("title", {"text": t_stat})
    elif t_stat == "iqr":

        def iqr(data, dim):
            q25 = data.quantile(q=0.25, dim=dim)
            q75 = data.quantile(q=0.75, dim=dim)
            return q75 - q25

        predictive_dist = iqr(predictive_dist, dim=reduce_dim)
        if observed_tstat_kwargs is not False:
            observed_dist = iqr(observed_dist, dim=None)
        visuals.setdefault("title", {"text": "IQR"})
    elif t_stat == "mad":

        def mad(data, dim):
            median = data.median(dim=dim)
            return np.abs(data - median).median(dim=dim)

        predictive_dist = mad(predictive_dist, dim=reduce_dim)
        if observed_tstat_kwargs is not False:
            observed_dist = mad(observed_dist, dim=None)
        visuals.setdefault("title", {"text": "MAD"})

    elif hasattr(t_stat, "__call__"):
        predictive_dist = xr.apply_ufunc(
            t_stat,
            predictive_dist,
            input_core_dims=[reduce_dim],
            output_core_dims=[[]],
            vectorize=True,
        )
        if observed_tstat_kwargs is not False:
            observed_dist = xr.apply_ufunc(
                t_stat,
                observed_dist,
                input_core_dims=[list(observed_dist.dims)],
                output_core_dims=[[]],
                vectorize=True,
            )
        visuals.setdefault("title", {"text": t_stat.__name__})
    else:
        try:
            t_stat_float = float(t_stat)
        except ValueError as ve:
            raise ValueError(f"T statistics '{t_stat}' not implemented") from ve
        if 0 < t_stat_float < 1:
            predictive_dist = predictive_dist.quantile(q=t_stat_float, dim=reduce_dim).rename(
                {"quantile": "t_stat"}
            )
            if observed_tstat_kwargs is not False:
                observed_dist = observed_dist.quantile(q=t_stat_float).rename(
                    {"quantile": "t_stat"}
                )
            visuals.setdefault("title", {"text": f"q={t_stat}"})
        else:
            raise ValueError(f"T statistic '{t_stat}' not in valid range (0, 1).")

    if plot_collection is None:
        pc_kwargs["figure_kwargs"] = pc_kwargs.get("figure_kwargs", {}).copy()

        pc_kwargs["aes"] = pc_kwargs.get("aes", {}).copy()
        pc_kwargs.setdefault("cols", "__variable__")

        pc_kwargs = set_wrap_layout(pc_kwargs, plot_bknd, predictive_dist)

        plot_collection = PlotCollection.wrap(
            predictive_dist,
            backend=backend,
            **pc_kwargs,
        )
    # Plot predictive data
    visuals.setdefault("credible_interval", False)
    visuals.setdefault("point_estimate", False)
    visuals.setdefault("point_estimate_text", False)

    plot_dist(
        predictive_dist,
        var_names=None,
        group=None,
        coords=None,
        sample_dims=["sample"],
        kind=kind,
        point_estimate=point_estimate,
        ci_kind=ci_kind,
        ci_prob=ci_prob,
        plot_collection=plot_collection,
        aes_by_visuals={k: v for k, v in aes_by_visuals.items() if k != "observed_tstat"},
        backend=backend,
        labeller=labeller,
        visuals={k: v for k, v in visuals.items() if k != "observed_tstat"},
        stats=stats,
        **pc_kwargs,
    )

    # Plot the observed data
    if observed_tstat_kwargs is not False:
        observed_tstat_kwargs.setdefault("color", "B1")
        plot_collection.map(
            scatter_x, "observed_tstat", data=observed_dist.mean(), **observed_tstat_kwargs
        )

    return plot_collection
