# pylint: disable=no-self-use, redefined-outer-name , too-many-lines
"""Test batteries-included plots using the none backend."""

import arviz_stats  # noqa: F401  # pylint: disable=unused-import
import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from arviz_plots import (
    combine_plots,
    plot_autocorr,
    plot_bf,
    plot_compare,
    plot_convergence_dist,
    plot_dgof,
    plot_dgof_dist,
    plot_dist,
    plot_ecdf_pit,
    plot_energy,
    plot_ess,
    plot_ess_evolution,
    plot_forest,
    plot_khat,
    plot_lm,
    plot_loo_interval,
    plot_loo_pava,
    plot_loo_pit,
    plot_mcse,
    plot_pair,
    plot_pair_focus,
    plot_parallel,
    plot_ppc_censored,
    plot_ppc_dist,
    plot_ppc_dist_pit,
    plot_ppc_interval,
    plot_ppc_pava,
    plot_ppc_pava_residuals,
    plot_ppc_pit,
    plot_ppc_rootogram,
    plot_ppc_tstat,
    plot_prior_posterior,
    plot_psense_dist,
    plot_psense_quantities,
    plot_rank,
    plot_rank_dist,
    plot_ridge,
    plot_trace,
    plot_trace_dist,
)

pytestmark = pytest.mark.usefixtures("no_artist_kwargs")

kind_value = st.sampled_from(("kde", "ecdf", "dot"))
kind_value_no_hist = st.sampled_from(("kde", "hist", "dot"))
ess_kind_value = st.sampled_from(("local", "quantile"))
t_stat_value = st.sampled_from(("mean", "median", "std", "var", "min", "max", "iqr", "0.5", 0.5))
ci_kind_value = st.sampled_from(("eti", "hdi"))
ci_prob_value = st.floats(min_value=0.1, max_value=0.99, allow_nan=False, allow_infinity=False)
envelope_prob_value = st.floats(
    min_value=0.1, max_value=0.99, allow_nan=False, allow_infinity=False
)
rope_value = st.sampled_from((None, (-0.5, 0.91), {"mu": (-0.5, 0.91), "theta": (2.5, 3)}))
point_estimate_value = st.sampled_from(("mean", "median"))
visuals_value = st.sampled_from(({}, False, True, {"color": "red"}))
visuals_value_no_false = st.sampled_from(({}, {"color": "red"}))
focus_var_value = st.sampled_from(("tau", "mu"))
norm_method_value = st.sampled_from(("normal", "minmax", "rank", None))


@st.composite
def labels_shade(draw, elements):
    labels = draw(st.lists(elements, unique=True))
    i = draw(st.integers(min_value=-1, max_value=len(labels) - 1))
    if i == -1:
        return (labels, None)
    return (labels, labels[i])


@st.composite
def compare_df_strategy(draw):
    """Generate a valid comparison DataFrame for plot_compare."""
    n_models = draw(st.integers(min_value=2, max_value=5))
    model_names = [f"model_{i}" for i in range(n_models)]
    stat_name = draw(st.sampled_from(["elpd", "mlpd", "gmpd"]))

    perf_values = sorted(
        draw(
            st.lists(
                st.floats(min_value=-1000, max_value=1000, allow_nan=False, allow_infinity=False),
                min_size=n_models,
                max_size=n_models,
            )
        ),
        reverse=True,
    )

    se_values = draw(
        st.lists(
            st.floats(min_value=0.1, max_value=100, allow_nan=False, allow_infinity=False),
            min_size=n_models,
            max_size=n_models,
        )
    )

    relative_perf_values = [val - perf_values[0] for val in perf_values]

    relative_se_values = draw(
        st.lists(
            st.floats(min_value=0.1, max_value=100, allow_nan=False, allow_infinity=False),
            min_size=n_models,
            max_size=n_models,
        )
    )

    return pd.DataFrame(
        {
            stat_name: perf_values,
            "se": se_values,
            f"{stat_name}_diff": relative_perf_values,
            "dse": relative_se_values,
        },
        index=model_names,
    )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "lines": visuals_value,
            "ref_line": visuals_value,
            "xlabel": visuals_value,
            "title": visuals_value,
        },
    ),
)
def test_plot_autocorr(datatree, visuals):
    pc = plot_autocorr(
        datatree,
        backend="none",
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value_no_false,
            "ref_line": visuals_value_no_false,
            "title": visuals_value,
        },
    ),
    kind=kind_value,
    ref_val=st.floats(min_value=-1, max_value=1, allow_nan=False, allow_infinity=False),
)
def test_plot_bf(datatree, kind, ref_val, visuals):
    pc = plot_bf(
        datatree,
        backend="none",
        var_names="mu",
        kind=kind,
        ref_val=ref_val,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children


@given(
    cmp_df=compare_df_strategy(),
    relative_scale=st.booleans(),
    rotated=st.booleans(),
    hide_top_model=st.booleans(),
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "point_estimate": visuals_value,
            "error_bar": visuals_value,
            "ref_line": visuals_value,
            "ref_band": visuals_value,
            "similar_line": visuals_value,
            "labels": visuals_value,
            "title": visuals_value,
            "ticklabels": visuals_value,
        },
    ),
)
def test_plot_compare(cmp_df, relative_scale, rotated, hide_top_model, visuals):
    pc = plot_compare(
        cmp_df,
        backend="none",
        relative_scale=relative_scale,
        rotated=rotated,
        hide_top_model=hide_top_model,
        visuals=visuals,
    )
    assert "plot" in pc.viz.data_vars
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.data_vars


plot_options = st.sampled_from(
    [
        (plot_dist, {}),
        (plot_autocorr, {}),
    ]
)


@given(
    expand=st.sampled_from(("wrap", "column", "row")),
    random_plots=st.lists(plot_options, min_size=1, max_size=3),
)
def test_combine_plots(datatree, expand, random_plots):
    plot_names = [f"{plot.__name__}_{idx:02d}" for idx, (plot, _) in enumerate(random_plots)]
    pc = combine_plots(
        datatree,
        plots=random_plots,
        backend="none",
        expand=expand,
        var_names=["mu"],
    )
    assert "figure" in pc.viz.data_vars
    if expand == "wrap":
        assert "item" in pc.viz["plot"].dims
        item_coords = [str(value) for value in pc.viz["plot"].coords["item"].values]
        assert len(item_coords) >= len(random_plots)
        for plot_name in plot_names:
            assert any(coord.startswith(f"{plot_name}::") for coord in item_coords)
    else:
        assert expand in pc.viz["plot"].dims
        assert len(pc.viz["plot"].coords[expand]) == len(random_plots)
        assert list(pc.viz["plot"].coords[expand].values) == plot_names
    assert all(
        any(f"_{plot_name}::" in child_name for child_name in pc.viz.children)
        for plot_name in plot_names
    )


# fmt: off
@pytest.mark.filterwarnings("ignore:nquantiles .* must be .*number of data points.*;using")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value,
            "ref_line": visuals_value_no_false,
            "title": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    diagnostics=st.sampled_from(
        [
            None, "rhat", "rhat_rank", "rhat_folded", "rhat_z_scale", "rhat_split",
            "rhat_identity", "ess_bulk", "ess_tail", "ess_mean", "ess_sd",
            "ess_quantile(0.9)", "ess_local(0.1, 0.9)", "ess_median", "ess_mad",
            "ess_z_scale", "ess_folded", "ess_identity",
        ]
    ),
    kind=kind_value,
    ref_line=st.booleans(),
)
# fmt: on
def test_plot_convergence_dist(datatree, diagnostics, kind, ref_line, visuals):
    pc = plot_convergence_dist(
        datatree,
        diagnostics=diagnostics,
        backend="none",
        kind=kind,
        ref_line=ref_line,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    if diagnostics is None:
        diagnostics = ["ess_bulk", "ess_tail", "rhat"]
    if isinstance(diagnostics, str):
        diagnostics = [diagnostics]
    assert all(
        diagnostic in child.data_vars
        for diagnostic in diagnostics
        for child in pc.viz.children.values()
    )
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        elif visual == "ref_line":
            if ref_line:
                assert visual in pc.viz.children
            else:
                assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value,
            "face": visuals_value,
            "credible_interval": visuals_value,
            "point_estimate": visuals_value,
            "point_estimate_text": visuals_value,
            "rope": visuals_value,
            "rope_text": visuals_value,
            "title": visuals_value,
            "rug": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    kind=kind_value,
    ci_kind=ci_kind_value,
    point_estimate=point_estimate_value,
    rope_value=rope_value,
    circ_var_names=st.sampled_from((None, "mu")),
)
def test_plot_dist(datatree, kind, ci_kind, point_estimate, rope_value, visuals, circ_var_names):
    if kind != "kde":
        circ_var_names = None
    pc = plot_dist(
        datatree,
        backend="none",
        kind=kind,
        ci_kind=ci_kind,
        point_estimate=point_estimate,
        rope=rope_value,
        visuals=visuals,
        circ_var_names=circ_var_names,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        elif visual in ("rope", "rope_text"):
            if rope_value is None:
                assert visual not in pc.viz.children
            else:
                assert visual in pc.viz.children
                if isinstance(rope_value, dict):
                    expected_vars = rope_value.keys()
                else:
                    expected_vars = datatree["posterior"].data_vars
                assert all(
                    var_name in pc.viz[visual].data_vars for var_name in expected_vars
                )
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "ecdf_lines": visuals_value,
            "title": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
        },
    ),
    kind=kind_value_no_hist,
    envelope_prob=envelope_prob_value,
)
def test_plot_dgof(datatree, kind, envelope_prob, visuals):
    pc = plot_dgof(
        datatree,
        backend="none",
        kind=kind,
        envelope_prob=envelope_prob,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value,
            "ecdf_lines": visuals_value,
            "title": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
        },
    ),
    kind=kind_value_no_hist,
    envelope_prob=envelope_prob_value,
)
def test_plot_dgof_dist(datatree, kind, envelope_prob, visuals):
    pc = plot_dgof_dist(
        datatree,
        backend="none",
        kind=kind,
        envelope_prob=envelope_prob,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value_no_false,
            "ref_line": visuals_value_no_false,
            "bfmi_points": visuals_value,
            "title": visuals_value,
        },
    ),
    kind=kind_value,
    show_bfmi=st.booleans(),
)
def test_plot_energy(datatree, kind, visuals, show_bfmi):
    pc = plot_energy(
        datatree,
        backend="none",
        kind=kind,
        show_bfmi=show_bfmi,
        visuals=visuals,
    )
    assert "plot" in pc.viz.data_vars
    bfmi_only_visuals = {"bfmi_points", "ref_line", "ylabel"}
    for visual, value in visuals.items():
        if (visual in bfmi_only_visuals) and (not show_bfmi):
            assert visual not in pc.viz.children
            continue
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "ecdf_lines": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    envelope_prob=envelope_prob_value,
)
def test_plot_ecdf_pit(datatree, envelope_prob, visuals):
    pc = plot_ecdf_pit(
        datatree,
        group="prior",
        backend="none",
        envelope_prob=envelope_prob,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["prior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "ess": visuals_value,
            "rug": visuals_value_no_false,
            "xlabel": visuals_value_no_false,
            "ylabel": visuals_value_no_false,
            "mean": visuals_value,
            "mean_text": visuals_value,
            "sd": visuals_value,
            "sd_text": visuals_value,
            "min_ess": visuals_value,
            "title": visuals_value,
        },
    ),
    kind=ess_kind_value,
    relative=st.booleans(),
    rug=st.booleans(),
    n_points=st.integers(min_value=1, max_value=5),
    extra_methods=st.booleans(),
    min_ess=st.integers(min_value=10, max_value=150),
)
def test_plot_ess(datatree, kind, relative, rug, n_points, extra_methods, min_ess, visuals):
    pc = plot_ess(
        datatree,
        backend="none",
        kind=kind,
        relative=relative,
        rug=rug,
        n_points=n_points,
        extra_methods=extra_methods,
        min_ess=min_ess,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        elif visual in ["mean", "sd", "mean_text", "sd_text"]:
            if extra_methods is False:
                assert visual not in pc.viz.children
            else:
                assert visual in pc.viz.children
        elif visual == "rug":
            if rug is False:
                assert visual not in pc.viz.children
            else:
                assert visual in pc.viz.children
        else:
            assert visual in pc.viz.children


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "ess_bulk": visuals_value,
            "ess_bulk_line": visuals_value,
            "ess_tail": visuals_value,
            "ess_tail_line": visuals_value,
            "xlabel": visuals_value_no_false,
            "ylabel": visuals_value_no_false,
            "mean": visuals_value,
            "mean_text": visuals_value,
            "sd": visuals_value,
            "sd_text": visuals_value,
            "min_ess": visuals_value,
            "title": visuals_value,
        },
    ),
    relative=st.booleans(),
    min_ess=st.integers(min_value=10, max_value=150),
    extra_methods=st.booleans(),
    n_points=st.integers(min_value=2, max_value=12),
)
def test_plot_ess_evolution(datatree, relative, n_points, extra_methods, min_ess, visuals):
    pc = plot_ess_evolution(
        datatree,
        backend="none",
        relative=relative,
        n_points=n_points,
        extra_methods=extra_methods,
        min_ess=min_ess,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        elif visual in ["mean", "sd", "mean_text", "sd_text"]:
            if extra_methods is False:
                assert visual not in pc.viz.children
            else:
                assert visual in pc.viz.children
        else:
            assert visual in pc.viz.children


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "trunk": visuals_value,
            "twig": visuals_value,
            "point_estimate": visuals_value,
            "labels": st.sampled_from(({}, {"color": "red"})),
            "shade": st.sampled_from(({}, {"color": "red"})),
            "ticklabels": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    stats=st.fixed_dictionaries(
        {},
        optional={
            "trunk": st.just(True),
            "twig": st.just(True),
            "point_estimate": st.just(True),
        },
    ),
    combined=st.booleans(),
    ci_kind=ci_kind_value,
    point_estimate=point_estimate_value,
    labels_shade_label=labels_shade(st.sampled_from(("__variable__", "hierarchy"))),
)
def test_plot_forest(
    datatree, combined, ci_kind, point_estimate, visuals, stats, labels_shade_label
):
    labels = labels_shade_label[0]
    shade_label = labels_shade_label[1]
    stats = {key: datatree[key].dataset for key in stats}
    pc = plot_forest(
        datatree,
        backend="none",
        combined=combined,
        ci_kind=ci_kind,
        point_estimate=point_estimate,
        labels=labels,
        shade_label=shade_label,
        visuals=visuals,
        stats=stats,
    )
    assert "plot" in pc.viz.data_vars
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        elif visual == "labels":
            assert all(f"{label.strip('_')}_label" in pc.viz.children for label in labels)
        elif visual == "shade":
            if shade_label is None:
                assert visual not in pc.viz.children
            else:
                assert visual in pc.viz.children
        elif visual != "ticklabels":
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "khat": visuals_value,
            "hlines": visuals_value,
            "bin_text": visuals_value,
            "threshold_text": visuals_value,
            "title": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "ticks": visuals_value,
        },
    ),
    threshold=st.one_of(
        st.none(), st.floats(min_value=0.3, max_value=1.5, allow_nan=False, allow_infinity=False)
    ),
)
def test_plot_khat(datatree_with_loo, threshold, visuals):
    pc = plot_khat(
        datatree_with_loo,
        threshold=threshold,
        backend="none",
        visuals=visuals,
    )
    assert "plot" in pc.viz.children or "figure" in pc.viz.data_vars

    for visual, value in visuals.items():
        if value is False:
            if visual == "hlines":
                assert not any(k.startswith("hline_") for k in pc.viz.children)
            elif visual == "bin_text":
                assert not any(k.startswith("bin_") for k in pc.viz.children)
            elif visual == "threshold_text":
                if threshold is not None:
                    assert not any(k.startswith("threshold_") for k in pc.viz.children)
            elif visual != "ticks":
                assert visual not in pc.viz.children
        else:
            if visual == "hlines":
                assert any(k.startswith("hline_") for k in pc.viz.children)
            elif visual not in ["bin_text", "threshold_text", "ticks"]:
                assert visual in pc.viz.children


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "ecdf_lines": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    envelope_prob=envelope_prob_value,
    coverage=st.booleans(),
    circ_var_names=st.sampled_from((None, "y")),
)
def test_plot_loo_pit(datatree, envelope_prob, coverage, visuals, circ_var_names):
    pc = plot_loo_pit(
        datatree,
        backend="none",
        envelope_prob=envelope_prob,
        coverage=coverage,
        visuals=visuals,
        circ_var_names=circ_var_names,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree["posterior_predictive"].data_vars
            )


@pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "trunk": visuals_value,
            "twig": visuals_value,
            "observed_markers": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
        },
    ),
    ci_probs=st.tuples(
        st.floats(min_value=0.1, max_value=0.9), st.floats(min_value=0.1, max_value=0.9)
    ),
)
def test_plot_loo_interval(datatree, ci_probs, visuals):
    pc = plot_loo_interval(
        datatree,
        backend="none",
        ci_probs=ci_probs,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree["posterior_predictive"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "pe_line": visuals_value,
            "ci_bounds": visuals_value,
            "ci_vlines": visuals_value,
            "ci_band": visuals_value,
            "observed_scatter": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
        },
    ),
    ci_kind=ci_kind_value,
    ci_prob=ci_prob_value,
    point_estimate=point_estimate_value,
    smooth=st.booleans(),
)
def test_plot_lm(datatree_regression, ci_kind, ci_prob, point_estimate, smooth, visuals):
    pc = plot_lm(
        datatree_regression,
        backend="none",
        ci_kind=ci_kind,
        ci_prob=ci_prob,
        point_estimate=point_estimate,
        smooth=smooth,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if visual == "ci_bounds":
            if value is False:
                assert "ci_bounds_upper" not in pc.viz.children
                assert "ci_bounds_lower" not in pc.viz.children
            else:
                assert "ci_bounds_upper" in pc.viz.children
                assert "ci_bounds_lower" in pc.viz.children
        elif value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "mcse": visuals_value,
            "rug": visuals_value_no_false,
            "xlabel": visuals_value_no_false,
            "ylabel": visuals_value_no_false,
            "mean": visuals_value,
            "mean_text": visuals_value,
            "sd": visuals_value,
            "sd_text": visuals_value,
            "title": visuals_value,
        },
    ),
    rug=st.booleans(),
    n_points=st.integers(min_value=1, max_value=5),
    extra_methods=st.booleans(),
)
def test_plot_mcse(datatree, rug, n_points, extra_methods, visuals):
    pc = plot_mcse(
        datatree,
        backend="none",
        rug=rug,
        n_points=n_points,
        extra_methods=extra_methods,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        elif visual in ["mean", "sd", "mean_text", "sd_text"]:
            if extra_methods is False:
                assert visual not in pc.viz.children
            else:
                assert visual in pc.viz.children
        elif visual == "rug":
            if rug is False:
                assert visual not in pc.viz.children
            else:
                assert visual in pc.viz.children
        else:
            assert visual in pc.viz.children


@settings(deadline=5000)
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "scatter": visuals_value_no_false,
            "divergence": visuals_value,
            "contour": visuals_value,
            "contourf": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "credible_interval": visuals_value,
            "point_estimate": visuals_value,
            "point_estimate_text": visuals_value,
            "dist": visuals_value,
        },
    ),
)
def test_plot_pair(datatree, visuals):
    pc = plot_pair(
        datatree,
        backend="none",
        var_names=["mu", "theta", "tau"],
        coords={"hierarchy": [0, 1]},
        marginal=True,
        marginal_kind="kde",
        triangle="both",
        visuals=visuals,
    )
    assert "plot" in pc.viz.data_vars
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.data_vars
        else:
            assert visual in pc.viz.data_vars
            assert all(
                var_name in pc.viz.coords["var_name_x"].values
                for var_name in datatree["posterior"].data_vars
            )
            assert all(
                var_name in pc.viz.coords["var_name_y"].values
                for var_name in datatree["posterior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "scatter": visuals_value_no_false,
            "divergence": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
        },
    ),
    focus_var=focus_var_value,
)
def test_plot_pair_focus(datatree, visuals, focus_var):
    pc = plot_pair_focus(
        datatree,
        backend="none",
        focus_var=focus_var,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "line": visuals_value_no_false,
            "xticks": st.sampled_from(({}, False, {"rotation": 45})),
        },
    ),
    norm_method=norm_method_value,
)
def test_plot_parallel(datatree, visuals, norm_method):
    pc = plot_parallel(
        datatree,
        var_names=["theta", "tau", "mu"],
        backend="none",
        norm_method=norm_method,
        visuals=visuals,
    )
    assert "plot" in pc.viz.data_vars
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children


@pytest.mark.filterwarnings("ignore:nquantiles .* must be .*number of data points.*;using")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "predictive_dist": visuals_value_no_false,
            "observed_dist": visuals_value,
            "observed_interval": visuals_value,
            "observed_point": visuals_value,
            "title": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    kind=kind_value,
)
def test_plot_ppc_dist(datatree, kind, visuals):
    pc = plot_ppc_dist(
        datatree,
        backend="none",
        kind=kind,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree["posterior_predictive"].data_vars
            )


@pytest.mark.filterwarnings("ignore:nquantiles .* must be .*number of data points.*;using")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "predictive_dist": visuals_value_no_false,
            "observed_dist": visuals_value,
            "observed_interval": visuals_value,
            "observed_point": visuals_value,
            "suspicious_points": visuals_value,
            "title": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    kind=kind_value,
)
def test_plot_ppc_dist_pit(datatree, kind, visuals):
    pc = plot_ppc_dist_pit(
        datatree,
        backend="none",
        kind=kind,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree["posterior_predictive"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "observed_km": visuals_value_no_false,
            "predictive": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
        },
    ),
)
def test_plot_ppc_censored(datatree_censored, visuals):
    pc = plot_ppc_censored(
        datatree_censored,
        var_names="time",
        backend="none",
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree_censored["posterior_predictive"].data_vars
            )
            assert "plot" in pc.viz.children
            for visual, value in visuals.items():
                if value is False:
                    assert visual not in pc.viz.children
                else:
                    assert visual in pc.viz.children
                    assert all(
                        var_name in pc.viz[visual].data_vars
                        for var_name in datatree_censored["posterior_predictive"].data_vars
                    )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "lines": visuals_value,
            "markers": visuals_value,
            "reference_line": visuals_value,
            "credible_interval": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
        },
    ),
    ci_prob=ci_prob_value,
)
def test_plot_ppc_pava(datatree_binary, ci_prob, visuals):
    pc = plot_ppc_pava(
        datatree_binary,
        backend="none",
        ci_prob=ci_prob,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree_binary["posterior_predictive"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "lines": visuals_value,
            "markers": visuals_value,
            "reference_line": visuals_value,
            "credible_interval": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
        },
    ),
    ci_prob=ci_prob_value,
)
def test_plot_loo_pava(datatree_binary, ci_prob, visuals):
    pc = plot_loo_pava(
        datatree_binary,
        backend="none",
        ci_prob=ci_prob,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree_binary["posterior_predictive"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "markers": visuals_value,
            "reference_line": visuals_value,
            "credible_interval": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
        },
    ),
    ci_prob=ci_prob_value,
)
def test_plot_ppc_pava_residuals(datatree_binary, ci_prob, visuals):
    pc = plot_ppc_pava_residuals(
        datatree_binary,
        x_var=np.linspace(0, 1, 100),
        backend="none",
        ci_prob=ci_prob,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree_binary["posterior_predictive"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "predictive_markers": visuals_value,
            "observed_markers": visuals_value,
            "observed_interval": visuals_value,
            "observed_point": visuals_value,
            "credible_interval": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "grid": visuals_value,
            "title": visuals_value,
        },
    ),
    ci_prob=ci_prob_value,
)
def test_plot_ppc_rootogram(datatree3, ci_prob, visuals):
    pc = plot_ppc_rootogram(
        datatree3,
        backend="none",
        ci_prob=ci_prob,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree3["posterior_predictive"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "ecdf_lines": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
        },
    ),
    coverage=st.booleans(),
    envelope_prob=envelope_prob_value,
    circ_var_names=st.sampled_from((None, "y")),
)
def test_plot_ppc_pit(datatree, coverage, envelope_prob, visuals, circ_var_names):
    pc = plot_ppc_pit(
        datatree,
        backend="none",
        coverage=coverage,
        envelope_prob=envelope_prob,
        visuals=visuals,
        circ_var_names=circ_var_names,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree["posterior_predictive"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value_no_false,
            "observed_tstat": visuals_value,
            "point_estimate": visuals_value,
            "point_estimate_text": visuals_value,
            "title": visuals_value,
            "rug": st.booleans(),
            "remove_axis": st.just(False),
        },
    ),
    kind=kind_value,
    t_stat=t_stat_value,
)
def test_plot_ppc_tstat(datatree, kind, t_stat, visuals):
    pc = plot_ppc_tstat(
        datatree,
        backend="none",
        kind=kind,
        t_stat=t_stat,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree["posterior_predictive"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value_no_false,
            "title": visuals_value,
        },
    ),
    kind=kind_value,
)
def test_plot_prior_posterior(datatree, kind, visuals):
    pc = plot_prior_posterior(
        datatree,
        backend="none",
        kind=kind,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value,
            "credible_interval": visuals_value,
            "point_estimate": visuals_value,
            "point_estimate_text": visuals_value,
            "title": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    alphas=st.sampled_from(((0.9, 1.1), None)),
    kind=kind_value,
    point_estimate=point_estimate_value,
    ci_kind=ci_kind_value,
)
def test_plot_psense(datatree, alphas, kind, point_estimate, ci_kind, visuals):
    pc = plot_psense_dist(
        datatree,
        alphas=alphas,
        backend="none",
        kind=kind,
        ci_kind=ci_kind,
        point_estimate=point_estimate,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "prior_markers": visuals_value,
            "prior_lines": visuals_value,
            "likelihood_markers": visuals_value,
            "likelihood_lines": visuals_value,
            "mcse": visuals_value,
            # "ticks": visuals_value,
            "title": visuals_value,
        },
    ),
    quantities=st.sampled_from(
        (
            "mean",
            "sd",
            "median",
        )
    ),
    mcse=st.booleans(),
)
def test_plot_psense_quantities(datatree, quantities, mcse, visuals):
    pc = plot_psense_quantities(
        datatree,
        backend="none",
        quantities=quantities,
        mcse=mcse,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        elif mcse is False and visual == "mcse":
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "ecdf_lines": visuals_value,
            "xlabel": visuals_value,
            "title": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    envelope_prob=envelope_prob_value,
    circ_var_names=st.sampled_from((None, "mu", ["mu", "theta"])),
)
def test_plot_rank(datatree, envelope_prob, visuals, circ_var_names):
    pc = plot_rank(
        datatree,
        backend="none",
        method="mtc_c",
        envelope_prob=envelope_prob,
        visuals=visuals,
        circ_var_names=circ_var_names,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
@pytest.mark.filterwarnings("ignore:nquantiles .* must be .*number of data points.*;using")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "dist": visuals_value_no_false,
        },
    ),
    kind=kind_value,
    compact=st.booleans(),
    combined=st.booleans(),
    circ_var_names=st.sampled_from((None, "mu")),
)
def test_plot_rank_dist(datatree, kind, compact, combined, visuals, circ_var_names):
    if kind != "kde":
        circ_var_names = None
    pc = plot_rank_dist(
        datatree,
        var_names=["mu"],
        backend="none",
        kind=kind,
        compact=compact,
        combined=combined,
        visuals=visuals,
        circ_var_names=circ_var_names,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "edge": visuals_value,
            "face": visuals_value,
            "labels": st.sampled_from(({}, {"color": "red"})),
            "shade": st.sampled_from(({}, {"color": "red"})),
            "ticklabels": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    combined=st.booleans(),
    labels_shade_label=labels_shade(st.sampled_from(("__variable__", "hierarchy"))),
)
def test_plot_ridge(datatree, combined, visuals, labels_shade_label):
    labels = labels_shade_label[0]
    shade_label = labels_shade_label[1]
    pc = plot_ridge(
        datatree,
        backend="none",
        combined=combined,
        labels=labels,
        shade_label=shade_label,
        visuals=visuals,
    )
    assert "plot" in pc.viz.data_vars
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        elif visual == "labels":
            assert all(f"{label.strip('_')}_label" in pc.viz.children for label in labels)
        elif visual == "shade":
            if shade_label is None:
                assert visual not in pc.viz.children
            else:
                assert visual in pc.viz.children
        elif visual != "ticklabels":
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "trace": visuals_value,
            "divergence": visuals_value,
            "xlabel": visuals_value,
            "ticklabels": visuals_value,
            "title": visuals_value,
        },
    ),
)
def test_plot_trace(datatree, visuals):
    pc = plot_trace(
        datatree,
        backend="none",
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "trace": visuals_value,
            # "divergence": visuals_value,
            # "label": visuals_value,
            "ticklabels": visuals_value,
            "xlabel_trace": visuals_value,
            "remove_axis": st.just(False),
        },
    ),
    compact=st.booleans(),
    combined=st.booleans(),
)
def test_plot_trace_dist(datatree, compact, combined, visuals):
    pc = plot_trace_dist(
        datatree,
        backend="none",
        compact=compact,
        combined=combined,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars for var_name in datatree["posterior"].data_vars
            )


@given(
    visuals=st.fixed_dictionaries(
        {},
        optional={
            "trunk": visuals_value,
            "twig": visuals_value,
            "observed_markers": visuals_value,
            "xlabel": visuals_value,
            "ylabel": visuals_value,
            "title": visuals_value,
        },
    ),
    group=st.sampled_from(("prior_predictive", "posterior_predictive")),
    ci_probs=st.tuples(
        st.floats(min_value=0.1, max_value=0.9), st.floats(min_value=0.1, max_value=0.9)
    ),
)
def test_plot_ppc_interval(datatree, group, ci_probs, visuals):
    pc = plot_ppc_interval(
        datatree,
        backend="none",
        group=group,
        ci_probs=ci_probs,
        visuals=visuals,
    )
    assert "plot" in pc.viz.children
    for visual, value in visuals.items():
        if value is False:
            assert visual not in pc.viz.children
        else:
            assert visual in pc.viz.children
            assert all(
                var_name in pc.viz[visual].data_vars
                for var_name in datatree["posterior_predictive"].data_vars
            )
