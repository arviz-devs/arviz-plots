# pylint: disable=no-self-use, redefined-outer-name, too-many-lines
"""Test batteries-included plots."""

import numpy as np
import pytest
import xarray as xr
from arviz_base import extract, from_dict, rc_context
from arviz_base.labels import MapLabeller
from arviz_stats import summary
from scipy.stats import circmean

from arviz_plots import (
    PlotCollection,
    add_bands,
    add_lines,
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
    visuals,
)

pytestmark = [
    pytest.mark.usefixtures("clean_plots"),
    pytest.mark.usefixtures("check_skips"),
    pytest.mark.usefixtures("no_artist_kwargs"),
]


def test_plot_dist_kind_auto(datatree):
    data = datatree.posterior.to_dataset()
    data["mu"] = data["mu"].astype(int)
    pc = plot_dist(data, backend="none", kind="auto")
    assert pc.get_viz("dist", "mu")["function"] == "step"
    assert pc.get_viz("dist", "tau")["function"] == "line"


@pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
def test_plot_rank_multc(datatree):
    pc = plot_rank(datatree, backend="none")
    assert "figure" in pc.viz.data_vars
    assert "plot" not in pc.viz.data_vars
    assert "plot" in pc.viz.children
    assert "title" in pc.viz.children
    assert "credible_interval" not in pc.viz.children
    assert "suspicious_points" in pc.viz.children


@pytest.mark.parametrize(
    ("visual", "stat_kwargs", "message"),
    [
        ("histogram2d", {"bins": 0}, "bins"),
        ("histogram2d", {"range": ((1, 0), (0, 1))}, "max must be larger than min"),
        ("hexbin", {"gridsize": 0}, "gridsize"),
        ("hexbin", {"extent": (1, 0, 0, 1)}, "Extent upper bounds"),
    ],
)
def test_plot_pair_bivariate_histogram_stat_errors(visual, stat_kwargs, message):
    data = xr.Dataset(
        {
            "x": (("chain", "draw"), [[0.0, 0.5, 1.0]]),
            "y": (("chain", "draw"), [[0.0, 0.5, 1.0]]),
        }
    )

    with pytest.raises(ValueError, match=message):
        plot_pair(
            data,
            marginal=False,
            visuals={"scatter": False, visual: True},
            stats={visual: stat_kwargs},
            backend="none",
        )


@pytest.mark.parametrize("plot", ["pair", "focus"])
@pytest.mark.parametrize("visual", ["histogram2d", "hexbin"])
def test_bivariate_histogram_rejects_precomputed_dataset(plot, visual):
    data = xr.Dataset(
        {
            "x": ("draw", [0.0, 0.5, 1.0]),
            "y": ("draw", [0.0, 0.5, 1.0]),
        }
    )
    kwargs = {
        "visuals": {"scatter": False, visual: True},
        "stats": {visual: xr.Dataset()},
        "sample_dims": ["draw"],
        "backend": "none",
    }

    with pytest.raises(TypeError, match=rf"stats\['{visual}'\] must be a mapping"):
        if plot == "pair":
            plot_pair(data, marginal=False, **kwargs)
        else:
            plot_pair_focus(data, focus_var="y", var_names=["x"], **kwargs)


@pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
def test_plot_trace_axes(datatree):
    import matplotlib.pyplot as plt

    fig, (ax_trace, ax_custom) = plt.subplots(1, 2, figsize=(8, 2))
    pc = plot_trace(datatree, var_names=["mu"], axes=ax_trace)
    assert pc.viz["figure"].item() is fig
    assert ax_trace.get_title() == "mu"
    assert len(ax_trace.get_lines()) == 4
    assert not ax_custom.get_lines()
    plt.close(fig)


@pytest.mark.parametrize(
    ("plot", "visual", "data"),
    [
        (plot_ppc_dist, "predictive_dist", "datatree"),
        (plot_ppc_tstat, "dist", "datatree"),
        (plot_ppc_dist_pit, "ecdf_lines", "datatree"),
        (plot_ppc_pit, "ecdf_lines", "datatree"),
        (plot_ppc_rootogram, "predictive_markers", "datatree3"),
        (plot_ppc_pava, "lines", "datatree_binary"),
        (plot_ppc_censored, "predictive", "datatree_censored"),
    ],
)
def test_plot_ppc_stacked_sample_dim(request, plot, visual, data):
    # e.g. the output of arviz_base.extract or arviz_stats.weight_predictions
    datatree = request.getfixturevalue(data)
    stacked = datatree.copy()
    stacked["posterior_predictive"] = extract(
        datatree, group="posterior_predictive", keep_dataset=True
    )
    pc = plot(stacked, sample_dims=["sample"], backend="none")
    var_name = list(datatree.observed_data.data_vars)[0]
    assert var_name in pc.viz[visual]


@pytest.mark.parametrize("backend", ["matplotlib", "bokeh", "plotly", "none"])
class TestPlots:  # pylint: disable=too-many-public-methods
    def test_autocorr(self, datatree, backend):
        pc = plot_autocorr(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "hierarchy" not in pc.viz["lines"]["mu"].dims
        assert "hierarchy" in pc.viz["lines"]["theta"].dims

    def test_plot_bf(self, datatree, backend):
        pc = plot_bf(datatree, var_names="mu", backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "group" in pc.viz["dist"].coords
        assert "/color" in pc.aes.groups
        assert "ref_value_text" in pc.viz.children

    def test_plot_compare(self, cmp, backend):
        pc = plot_compare(cmp, backend=backend)
        assert "plot" in pc.viz.data_vars

    def test_plot_compare_kwargs(self, cmp, backend):
        pc = plot_compare(
            cmp,
            visuals={
                "error_bar": {"color": "gray"},
                "point_estimate": {"color": "red", "marker": "|"},
                "ref_band": {"color": "blue", "alpha": 0.2},
                "similar_line": {"color": "black"},
            },
            figure_kwargs={"figsize": (1000, 200), "figsize_units": "dots"},
            backend=backend,
        )
        assert "plot" in pc.viz.data_vars

    def test_combine_plots(self, datatree, backend):
        pc = combine_plots(
            datatree,
            plots=[
                (plot_dist, {}),
                (plot_autocorr, {}),
            ],
            var_names=["mu"],
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert "item" in pc.viz["plot"].dims
        assert len(pc.viz["plot"].coords["item"]) == 2

    def test_combine_plots_dict_input(self, datatree, backend):
        pc = combine_plots(
            {"m1": datatree, "m2": datatree},
            plots=[(plot_dist, {})],
            var_names=["mu"],
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert "item" in pc.viz["plot"].dims

    def test_combine_plots_col_wrap(self, datatree, backend):
        pc = combine_plots(
            datatree,
            plots=[
                (plot_dist, {}),
                (plot_autocorr, {}),
            ],
            expand="wrap",
            col_wrap=1,
            var_names=["mu", "tau"],
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert len(pc.viz["plot"].coords["item"]) == 4

    def test_combine_plots_expand_column(self, datatree, backend):
        pc = combine_plots(
            datatree,
            plots=[
                (plot_dist, {}),
                (plot_autocorr, {}),
            ],
            expand="column",
            plot_names=["distribution", "autocorrelation"],
            var_names=["mu"],
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert "column" in pc.viz["plot"].dims
        assert list(pc.viz["plot"].coords["column"].values) == [
            "distribution",
            "autocorrelation",
        ]

    def test_combine_plots_expand_row(self, datatree, backend):
        pc = combine_plots(
            datatree,
            plots=[
                (plot_dist, {}),
                (plot_autocorr, {}),
            ],
            expand="row",
            plot_names=["distribution", "autocorrelation"],
            var_names=["mu"],
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert "row" in pc.viz["plot"].dims
        assert list(pc.viz["plot"].coords["row"].values) == [
            "distribution",
            "autocorrelation",
        ]

    def test_combine_plots_invalid_expand(self, datatree, backend):
        with pytest.raises(ValueError, match="must be 'wrap', 'column' or 'row'"):
            combine_plots(datatree, plots=[(plot_dist, {})], backend=backend, expand="diagonal")

    def test_combine_plots_duplicate_plot_names(self, datatree, backend):
        with pytest.raises(ValueError, match="`plot_names` must be unique"):
            combine_plots(
                datatree,
                plots=[(plot_dist, {}), (plot_autocorr, {})],
                plot_names=["same", "same"],
                backend=backend,
            )

    def test_plot_convergence_dist(self, datatree, backend):
        pc = plot_convergence_dist(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "rhat" in pc.viz["dist"]
        assert "ess_bulk" in pc.viz["title"]

    @pytest.mark.parametrize("kind", ["kde", "hist", "dot"])
    def test_plot_dgof(self, datatree, backend, kind):
        pc = plot_dgof(datatree, backend=backend, kind=kind)
        assert not pc.aes
        assert "mu" in pc.viz["ecdf_lines"].data_vars
        visuals = ("plot", "ecdf_lines")
        assert "ecdf_lines" in pc.viz.children
        assert all("hierarchy" not in pc.viz[visual]["mu"].dims for visual in visuals)
        assert all("hierarchy" in pc.viz[visual]["theta"].dims for visual in visuals)

    @pytest.mark.parametrize("kind", ["kde", "hist", "dot"])
    def test_plot_dgof_dist(self, datatree, backend, kind):
        pc = plot_dgof_dist(datatree, backend=backend, kind=kind)
        assert not pc.aes
        assert "mu" in pc.viz["dist"].data_vars
        visuals = ("plot", "dist", "ecdf_lines")
        assert "dist" in pc.viz.children
        assert all("hierarchy" not in pc.viz[visual]["mu"].dims for visual in visuals)
        assert all("hierarchy" in pc.viz[visual]["theta"].dims for visual in visuals)

    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf"])
    def test_plot_dist(self, datatree, backend, kind):
        pc = plot_dist(datatree, backend=backend, kind=kind)
        assert not pc.aes
        assert "mu" in pc.viz["dist"].data_vars
        visuals = ("plot", "dist", "credible_interval", "point_estimate")
        assert "face" not in pc.viz.children
        assert "dist" in pc.viz.children
        assert all("hierarchy" not in pc.viz[visual]["mu"].dims for visual in visuals)
        assert all("hierarchy" in pc.viz[visual]["theta"].dims for visual in visuals)

    def test_plot_dist_marker_legend(self, datatree, backend):
        pc = plot_dist(
            datatree,
            backend=backend,
            cols=["__variable__"],
            aes={"linestyle": ["hierarchy"], "marker": ["hierarchy"], "y": ["hierarchy"]},
            aes_by_visuals={
                "dist": ["linestyle"],
                "point_estimate": ["marker", "y"],
                "point_estimate_text": ["y"],
                "credible_interval": ["y"],
            },
        )
        pc.add_legend("hierarchy")
        legend = pc.viz["legend"]["hierarchy"].item()
        expected = [
            pc.get_aes_kwargs(["marker"], "theta", {"hierarchy": h})["marker"]
            for h in datatree.posterior.hierarchy.values
        ]
        assert len(set(expected)) > 1
        if backend == "matplotlib":
            markers = [handle.get_marker() for handle in legend.legend_handles]
        elif backend == "bokeh":
            markers = [item.renderers[1].glyph.marker for item in legend.items]
        elif backend == "plotly":
            figure = pc.viz["figure"].item()
            markers = [trace.marker.symbol for trace in figure.data if trace.showlegend]
        else:
            pytest.skip("Backend has no rendered legend")
        assert markers[-len(expected) :] == expected

    def test_plot_dist_circular(self, backend):
        rng = np.random.default_rng(0)
        theta = rng.vonmises(np.pi, 4, size=(4, 500))
        dt = from_dict({"posterior": {"theta": theta, "mu": rng.normal(size=(4, 500))}})
        pc = plot_dist(dt, backend=backend, circ_var_names="theta")
        assert "theta" in pc.viz["credible_interval"].data_vars
        if backend == "none":
            # circular mean, compared with scipy; the linear mean is near 0
            point = pc.viz["point_estimate"]["theta"].item()["x"][0]
            assert np.cos(point - circmean(theta, low=-np.pi, high=np.pi)) > 1 - 1e-8
            # the interval goes through ±π, so it is drawn as two segments
            ci = pc.viz["credible_interval"]["theta"].item()["x"]
            assert np.isnan(ci).sum() == 1
            assert ci[1] == np.pi and ci[3] == -np.pi
            # same ETI as summary
            eti = summary(dt, circ_var_names="theta", kind="stats", round_to="none")
            np.testing.assert_allclose(ci[[0, 4]], eti.loc["theta", ["eti89_lb", "eti89_ub"]])
            # the polar outline closes across ±π
            dist = pc.viz["dist"]["theta"].item()
            assert dist["x"][-1] == pytest.approx(dist["x"][0] + 2 * np.pi)
            dens = dist["y"]
            assert dens[0] == dens[-1]
            np.testing.assert_array_equal(pc.viz["figure"].item()["polar"], [[True, False]])
            dens_max = dens.max() / 1.5
            assert dens.min() >= 0.5 * dens_max
            ring = 1.6 * dens_max
            np.testing.assert_allclose(pc.viz["credible_interval"]["theta"].item()["y"], ring)
            np.testing.assert_allclose(pc.viz["point_estimate"]["theta"].item()["y"], ring)
            np.testing.assert_allclose(pc.viz["credible_interval"]["mu"].item()["y"], 0)

    def test_plot_dist_circular_kde_bw(self, backend):
        rng = np.random.default_rng(0)
        # modes π apart, which Taylor's rule smooths into a flat density
        theta = np.concatenate((rng.vonmises(0, 8, (4, 250)), rng.vonmises(np.pi, 8, (4, 250))), 1)
        dt = from_dict({"posterior": {"theta": theta}})
        pc = plot_dist(
            dt,
            backend=backend,
            kind="kde",
            circ_var_names="theta",
            stats={"dist": {"bw": "taylor"}},
        )
        if backend == "none":
            dens = pc.viz["dist"]["theta"].item()["y"]
            assert dens.min() > 0.99 * dens.max()

    def test_plot_dist_circular_hist(self, backend):
        rng = np.random.default_rng(0)
        # the same posterior centred at π and at 0
        theta = rng.vonmises(np.pi, 4, size=(4, 500)) % (2 * np.pi)
        psi = rng.uniform(-np.pi, np.pi, size=(4, 500))
        dt = from_dict({"posterior": {"theta": theta, "phi": theta - np.pi, "psi": psi}})
        pc = plot_dist(dt, backend=backend, kind="hist", circ_var_names=["theta", "phi", "psi"])
        if backend == "none":
            # outlines close: across the gap at the base circle, or joining the bins
            for var_name in ("theta", "psi"):
                dist = pc.viz["dist"][var_name].item()
                assert dist["x"][-1] == pytest.approx(dist["x"][0] + 2 * np.pi)
                assert dist["y"][-1] == dist["y"][0]
                base = dist["y"].max() / 3
                assert (dist["y"][0] == pytest.approx(base)) == (var_name == "theta")
            dist = pc.viz["dist"]["theta"].item()
            # the bins do not depend on where the posterior sits
            phi = pc.viz["dist"]["phi"].item()
            np.testing.assert_allclose(dist["y"], phi["y"])
            np.testing.assert_allclose(np.mod(dist["x"] - phi["x"], 2 * np.pi), np.pi)
            ring = 1.6 * dist["y"].max() / 1.5
            np.testing.assert_allclose(pc.viz["credible_interval"]["theta"].item()["y"], ring)

    def test_plot_dist_circular_dot(self, backend):
        rng = np.random.default_rng(0)
        theta = rng.vonmises(np.pi, 4, size=(4, 500)) % (2 * np.pi)
        dt = from_dict({"posterior": {"theta": theta}})
        pc = plot_dist(dt, backend=backend, kind="dot", circ_var_names="theta")
        if backend == "none":
            dots = pc.viz["dist"]["theta"].item()
            assert dots["x"].min() < -3 and dots["x"].max() > 3
            mean = np.angle(np.exp(1j * dots["x"]).mean())
            assert np.cos(mean - circmean(theta)) > 0.999
            assert dots["y"].min() > dots["y"].max() / 3

    def test_plot_dist_circular_degrees(self, backend):
        rng = np.random.default_rng(0)
        dt = from_dict({"posterior": {"theta": rng.vonmises(np.pi / 2, 4, size=(4, 500))}})
        with rc_context({"plot.angle_unit": "degrees"}):
            pc = plot_dist(dt, backend=backend, circ_var_names="theta")
        if backend == "none":
            text = pc.viz["point_estimate_text"]["theta"].item()["string"]
            assert text == "90.0 mean"

    def test_plot_dist_circular_unsupported(self, backend):
        rng = np.random.default_rng(0)
        dt = from_dict({"posterior": {"theta": rng.vonmises(0, 4, size=(4, 100))}})
        with pytest.raises(ValueError, match="kind='kde'"):
            plot_dist(dt, backend=backend, kind="ecdf", circ_var_names="theta")
        with pytest.raises(KeyError, match="circ_var_names"):
            plot_dist(dt, backend=backend, circ_var_names="phi")

    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf"])
    def test_plot_dist_dataarray(self, datatree, backend, kind):
        pc = plot_dist(datatree.posterior["mu"], backend=backend, kind=kind)
        assert not pc.aes
        assert "mu" in pc.viz["dist"].data_vars

    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf"])
    def test_plot_dist_filled(self, datatree, backend, kind):
        visuals = {"face": {}}
        pc = plot_dist(datatree, backend=backend, kind=kind, visuals=visuals)
        assert not pc.aes
        assert "mu" in pc.viz["dist"].data_vars
        visuals = ("plot", "dist", "face", "credible_interval", "point_estimate")
        assert "face" in pc.viz.children
        assert "dist" in pc.viz.children
        assert all("hierarchy" not in pc.viz[visual]["mu"].dims for visual in visuals)
        assert all("hierarchy" in pc.viz[visual]["theta"].dims for visual in visuals)

    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf", "dot"])
    def test_plot_dist_sample(self, datatree_sample, backend, kind):
        pc = plot_dist(datatree_sample, backend=backend, sample_dims="sample", kind=kind)
        assert not pc.aes
        assert "mu" in pc.viz["dist"].data_vars
        visuals = ("plot", "dist", "credible_interval", "point_estimate")
        assert "face" not in pc.viz.children
        assert "dist" in pc.viz.children
        assert all("hierarchy" not in pc.viz[visual]["mu"].dims for visual in visuals)
        assert all("hierarchy" in pc.viz[visual]["theta"].dims for visual in visuals)

    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf"])
    def test_plot_dist_sample_filled(self, datatree_sample, backend, kind):
        visuals = {"face": {}}
        pc = plot_dist(
            datatree_sample, backend=backend, sample_dims="sample", kind=kind, visuals=visuals
        )
        assert not pc.aes
        assert "mu" in pc.viz["dist"].data_vars
        visuals = ("plot", "dist", "face", "credible_interval", "point_estimate")
        assert "face" in pc.viz.children
        assert "dist" in pc.viz.children
        assert all("hierarchy" not in pc.viz[visual]["mu"].dims for visual in visuals)
        assert all("hierarchy" in pc.viz[visual]["theta"].dims for visual in visuals)

    @pytest.mark.filterwarnings("ignore:nquantiles .* must be .*number of data points.*;using")
    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf", "dot"])
    def test_plot_dist_models(self, datatree, datatree2, backend, kind):
        pc = plot_dist({"c": datatree, "n": datatree2}, backend=backend, kind=kind)
        assert "/color" in pc.aes.groups
        assert tuple(pc.aes["color"].dims) == ("model",)
        assert "dist" in pc.viz.children
        assert "mu" in pc.viz["dist"].data_vars
        assert "hierarchy" not in pc.viz["dist"]["mu"].dims
        assert "model" in pc.viz["dist"]["mu"].dims

    # TODO: add hist kind back once groubpy computation for histogram is working properly
    @pytest.mark.parametrize("kind", ["kde", "ecdf", "dot"])
    def test_plot_dist_groupby(self, datatree, backend, kind):
        coords = ["a", "a", "b", "b", "b", "b", "c"]
        data = datatree.posterior.to_dataset().assign_coords(hierarchy=coords)
        pc = plot_dist(data, backend=backend, kind=kind)
        visuals = ("plot", "dist", "credible_interval", "point_estimate")
        assert all("hierarchy" not in pc.viz[visual]["mu"].dims for visual in visuals)
        assert all("hierarchy" in pc.viz[visual]["theta"].dims for visual in visuals)
        assert all(
            set(pc.viz[visual]["theta"]["hierarchy"].values) == set(coords) for visual in visuals
        )

    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf", "dot"])
    def test_plot_dist_rope(self, datatree, backend, kind):
        pc = plot_dist(datatree, backend=backend, kind=kind, rope=(-0.5, 0.91))
        assert not pc.aes
        assert "mu" in pc.viz["dist"].data_vars
        visuals = ("plot", "dist", "credible_interval", "point_estimate", "rope", "rope_text")
        assert "dist" in pc.viz.children
        assert "rope" in pc.viz.children
        assert "rope_text" in pc.viz.children
        assert all("hierarchy" not in pc.viz[visual]["mu"].dims for visual in visuals)
        assert all("hierarchy" in pc.viz[visual]["theta"].dims for visual in visuals)

    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf"])
    def test_plot_dist_rope_dict(self, datatree, backend, kind):
        rope = {"mu": (-0.5, 0.91), "theta": (2.5, 3)}
        pc = plot_dist(datatree, backend=backend, kind=kind, rope=rope)
        assert not pc.aes
        assert "rope" in pc.viz.children
        assert "rope_text" in pc.viz.children
        assert "mu" in pc.viz["rope"].data_vars
        assert "theta" in pc.viz["rope"].data_vars
        assert "mu" in pc.viz["rope_text"].data_vars
        assert "theta" in pc.viz["rope_text"].data_vars
        assert "tau" not in pc.viz["rope"].data_vars
        assert "tau" not in pc.viz["rope_text"].data_vars

    @pytest.mark.parametrize("kind", ["kde", "hist", "ecdf"])
    def test_plot_dist_rope_disabled(self, datatree, backend, kind):
        visuals = {"rope": False, "rope_text": False}
        pc = plot_dist(datatree, backend=backend, kind=kind, rope=(-0.5, 0.91), visuals=visuals)
        assert "rope" not in pc.viz.children
        assert "rope_text" not in pc.viz.children

    def test_plot_ecdf_pit(self, datatree, backend):
        pc = plot_ecdf_pit(datatree, backend=backend, group="prior")
        assert "figure" in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "mu" in pc.viz["ecdf_lines"].data_vars
        assert "hierarchy" not in pc.viz["ecdf_lines"]["mu"].dims
        assert "hierarchy" in pc.viz["ecdf_lines"]["theta"].dims

    def test_plot_energy_dist(self, datatree, backend):
        pc = plot_energy(datatree, backend=backend)
        assert pc is not None
        assert hasattr(pc, "viz")
        assert "/dist" in pc.viz.groups
        assert "energy" in pc.viz["dist"]
        assert "energy" in pc.viz["dist"].coords
        kde_values = pc.viz["dist"]["Energy"].values
        assert kde_values.size > 0
        assert "component_group" not in pc.viz["dist"]["Energy"].dims
        assert "alpha" not in pc.viz["dist"]["Energy"].dims
        energy_coords = pc.viz["dist"]["Energy"].coords["energy"].values
        assert "marginal" in energy_coords
        assert "transition" in energy_coords

    def test_plot_energy_dist_bfmi_false(self, datatree, backend):
        pc = plot_energy(datatree, backend=backend, show_bfmi=False)
        assert "plot" in pc.viz.data_vars
        assert "column" in pc.viz["plot"].coords
        assert list(pc.viz["plot"].coords["column"].values) == ["energy"]
        assert "bfmi_points" not in pc.viz.children
        assert "ref_line" not in pc.viz.children
        assert "ylabel" not in pc.viz.children

    def test_plot_ess(self, datatree, backend):
        pc = plot_ess(datatree, backend=backend, rug=True)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "mu" in pc.viz["ess"]
        assert "mu" in pc.viz["min_ess"]
        assert "mu" in pc.viz["title"]
        assert "mu" in pc.viz["rug"]
        assert all("hierarchy" not in child["mu"].dims for child in pc.viz.children.values())
        assert all("hierarchy" in child["theta"].dims for child in pc.viz.children.values())
        assert "chain" in pc.viz["rug"]["mu"].dims  # checking rug visual overlay
        # checking aesthetics
        assert "mapping" in pc.aes["overlay"]
        assert "chain" in pc.aes["overlay"]["mapping"].dims

    def test_plot_ess_sample(self, datatree_sample, backend):
        pc = plot_ess(datatree_sample, backend=backend, rug=True, sample_dims="sample")
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "mu" in pc.viz["ess"]
        assert "mu" in pc.viz["min_ess"]
        assert "mu" in pc.viz["title"]
        assert "mu" in pc.viz["rug"]
        assert all("hierarchy" not in child["mu"].dims for child in pc.viz.children.values())
        assert all("hierarchy" in child["theta"].dims for child in pc.viz.children.values())
        assert pc.viz["rug"]["mu"].shape == ()  # 0 chains here, so no overlay

    def test_plot_ess_models(self, datatree, datatree2, backend):
        pc = plot_ess({"c": datatree, "n": datatree2}, backend=backend, rug=False)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "mu" in pc.viz["ess"]
        assert "mu" in pc.viz["min_ess"]
        assert "mu" in pc.viz["title"]
        assert "rug" not in pc.viz.children
        child_list = [viz_ds for visual, viz_ds in pc.viz.children.items() if visual != "legend"]
        assert all("hierarchy" not in child["mu"].dims for child in child_list)
        assert all("hierarchy" in child["theta"].dims for child in child_list)
        assert "model" in pc.viz["ess"]["mu"].dims
        # checking aesthetics
        assert "/color" in pc.aes.groups
        assert "model" in pc.aes["color"].dims
        assert "/x" in pc.aes.groups

    def test_plot_ess_evolution(self, datatree, backend):
        pc = plot_ess_evolution(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "mu" in pc.viz["ess_bulk"]
        assert "mu" in pc.viz["ess_tail"]
        assert "mu" in pc.viz["ess_bulk_line"]
        assert "mu" in pc.viz["ess_tail_line"]
        assert "mu" in pc.viz["min_ess"]
        assert "mu" in pc.viz["title"]
        assert all("hierarchy" not in child["mu"].dims for child in pc.viz.children.values())
        assert all("hierarchy" in child["theta"].dims for child in pc.viz.children.values())

    def test_plot_ess_evolution_sample(self, datatree_sample, backend):
        pc = plot_ess_evolution(datatree_sample, sample_dims="sample", backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "mu" in pc.viz["ess_bulk"]
        assert "mu" in pc.viz["ess_tail"]
        assert "mu" in pc.viz["ess_bulk_line"]
        assert "mu" in pc.viz["ess_tail_line"]
        assert "mu" in pc.viz["min_ess"]
        assert "mu" in pc.viz["title"]
        assert all("hierarchy" not in child["mu"].dims for child in pc.viz.children.values())
        assert all("hierarchy" in child["theta"].dims for child in pc.viz.children.values())

    @pytest.mark.parametrize("combined", (True, False))
    def test_plot_forest(self, datatree, backend, combined):
        pc = plot_forest(datatree, backend=backend, combined=combined)
        assert "plot" in pc.viz.data_vars
        assert "/y" in pc.aes.groups
        assert all(var_name in pc.aes["y"].data_vars for var_name in datatree.posterior.data_vars)

    def test_plot_forest_sample(self, datatree_sample, backend):
        pc = plot_forest(datatree_sample, backend=backend, sample_dims="sample")
        assert "plot" in pc.viz.data_vars

    def test_plot_forest_models(self, datatree, datatree2, backend):
        pc = plot_forest({"c": datatree, "n": datatree2}, backend=backend)
        assert "plot" in pc.viz.data_vars

    def test_plot_forest_extendable(self, datatree, backend):
        dt_aux = (
            datatree["posterior"]
            .dataset.expand_dims(column=3)
            .assign_coords(column=["labels", "forest", "ess"])
        )
        pc = plot_forest(dt_aux, combined=True, backend=backend)
        mock_ess = datatree["posterior"].dataset.mean(("chain", "draw"))
        pc.map(visuals.scatter_x, "ess", data=mock_ess, coords={"column": "ess"}, color="blue")
        assert "plot" in pc.viz.data_vars
        assert pc.viz["plot"].sizes["column"] == 3
        assert "ess" in pc.viz.children

    @pytest.mark.parametrize("pseudo_dim", ("__variable__", "hierarchy", "group"))
    def test_plot_forest_aes_labels_shading(self, backend, datatree_4d, pseudo_dim):
        pc = plot_forest(
            datatree_4d,
            aes={"color": [pseudo_dim]},
            aes_by_visuals={"labels": ["color"]},
            shade_label=pseudo_dim,
            backend=backend,
        )
        assert "plot" in pc.viz.data_vars
        assert "shade" in pc.viz.children
        if pseudo_dim != "__variable__":
            assert pc.aes["alpha"]["neutral_element"].item() == 0
            assert 0 in pc.aes["alpha"]["mapping"].values
            assert pseudo_dim in pc.viz["shade"].dims

    def test_plot_forest_forwards_labeller(self, datatree, backend):
        def _get_label_text(artist, backend):
            if backend == "matplotlib":
                return artist.get_text()
            if backend == "plotly":
                return artist.text[0]
            if backend == "none":
                return artist["string"]
            if backend == "bokeh":
                return artist.data_source.data["text"][0]
            raise ValueError(f"Unknown backend: {backend}")

        labeller = MapLabeller(var_name_map={"mu": "MY_MU"})
        pc = plot_forest(
            datatree,
            var_names=["mu"],
            labels=["__variable__"],
            labeller=labeller,
            backend=backend,
        )

        label_artist = pc.viz["variable_label"]["mu"].item()
        assert "variable_label" in pc.viz.children
        assert "mu" in pc.viz["variable_label"]
        assert _get_label_text(label_artist, backend) == "MY_MU"

    @pytest.mark.parametrize(
        "visuals,expected_children,unexpected_children",
        [
            ({}, ["khat"], ["hline_0", "hline_1", "hline_2", "bin_0"]),
            ({"hlines": True}, ["khat", "hline_0", "hline_1", "hline_2"], ["bin_0"]),
            ({"bin_text": True}, ["khat", "bin_0"], ["hline_0", "hline_1", "hline_2"]),
        ],
    )
    def test_plot_khat_visuals(
        self, datatree_with_loo, backend, visuals, expected_children, unexpected_children
    ):
        pc = plot_khat(datatree_with_loo, backend=backend, visuals=visuals)
        assert "figure" in pc.viz.data_vars
        assert "plot" in pc.viz.data_vars
        assert "pareto_k" in pc.viz["khat"]
        for child in expected_children:
            assert child in pc.viz.children
        for child in unexpected_children:
            assert child not in pc.viz.children

    def test_plot_khat_missing_pareto_k(self, backend):
        from arviz_stats.utils import ELPDDataLOO

        mock_elpd = ELPDDataLOO(
            elpd=100.0,
            se=10.0,
            p=5.0,
            n_samples=1000,
            n_data_points=100,
            scale="log",
            warning=False,
            good_k=0.7,
        )
        with pytest.raises(ValueError, match="Could not find 'pareto_k'"):
            plot_khat(mock_elpd, backend=backend)

    @pytest.mark.parametrize(
        "rows,cols,expected_in_facet,unexpected_in_facet",
        [
            (["group"], None, ["group"], ["year"]),
            (None, ["year"], ["year"], ["group"]),
            (["group"], ["year"], ["group", "year"], []),
        ],
    )
    def test_plot_khat_faceting(
        self, datatree_with_loo_facets, backend, rows, cols, expected_in_facet, unexpected_in_facet
    ):
        kwargs = {"backend": backend}
        if rows is not None:
            kwargs["rows"] = rows
        if cols is not None:
            kwargs["cols"] = cols
        pc = plot_khat(datatree_with_loo_facets, **kwargs)
        assert "figure" in pc.viz.data_vars
        assert "plot" in pc.viz.data_vars
        assert "khat" in pc.viz.children
        for dim in expected_in_facet:
            assert dim in pc.facet_dims
        for dim in unexpected_in_facet:
            assert dim not in pc.facet_dims

    def test_plot_khat_hover(self, datatree_with_loo_facets, backend):
        if backend != "matplotlib":
            pytest.skip("hover labels rely on matplotlib backends")
        pc = plot_khat(
            datatree_with_loo_facets,
            backend=backend,
            rows=["group"],
            color="year",
            legend=False,
            visuals={"hover": True},
        )
        assert "figure" in pc.viz.data_vars

    def test_plot_lm(self, datatree_regression, backend):
        pc = plot_lm(datatree_regression, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "ci_band" in pc.viz.children
        assert "pe_line" in pc.viz.children
        assert "observed_scatter" in pc.viz.children
        assert "x" in pc.viz["pe_line"]

    def test_plot_lm_group_posterior(self, datatree_regression, backend):
        pc = plot_lm(datatree_regression, group="posterior", y="mu", y_obs="y", backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "ci_band" in pc.viz.children
        assert "pe_line" in pc.viz.children
        assert "x" in pc.viz["pe_line"]

    @pytest.mark.parametrize("coverage", (True, False))
    def test_plot_loo_pit(self, datatree, coverage, backend):
        pc = plot_loo_pit(datatree, coverage=coverage, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "y" in pc.viz["plot"].data_vars
        assert "ecdf_lines" in pc.viz.children

    @pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto")
    def test_plot_loo_interval(self, datatree, backend):
        pc = plot_loo_interval(datatree, backend=backend)
        assert isinstance(pc, PlotCollection)

        children_keys = list(pc.viz.children.keys())
        assert any("observed_markers" in key for key in children_keys)
        assert any("twig" in key for key in children_keys)
        assert any("trunk" in key for key in children_keys)

    def test_plot_mcse(self, datatree, backend):
        pc = plot_mcse(datatree, backend=backend, rug=True)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "mu" in pc.viz["mcse"]
        assert "mu" in pc.viz["title"]
        assert "mu" in pc.viz["rug"]
        assert "hierarchy" not in pc.viz["mcse"]["mu"].dims
        assert "hierarchy" in pc.viz["mcse"]["theta"].dims
        assert "chain" in pc.viz["rug"]["mu"].dims  # checking rug visual overlay
        # checking aesthetics
        assert "/overlay" in pc.aes.groups  # overlay of chains

    def test_plot_mcse_sample(self, datatree_sample, backend):
        pc = plot_mcse(datatree_sample, backend=backend, rug=True, sample_dims="sample")
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "mu" in pc.viz["mcse"]
        assert "mu" in pc.viz["title"]
        assert "mu" in pc.viz["rug"]
        assert "hierarchy" not in pc.viz["mcse"]["mu"].dims
        assert "hierarchy" in pc.viz["mcse"]["theta"].dims
        assert pc.viz["rug"]["mu"].shape == ()  # 0 chains here, so no overlay

    def test_plot_mcse_models(self, datatree, datatree2, backend):
        pc = plot_mcse({"c": datatree, "n": datatree2}, backend=backend, rug=False)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "mu" in pc.viz["mcse"]
        assert "mu" in pc.viz["title"]
        assert "rug" not in pc.viz.children
        assert "hierarchy" not in pc.viz["mcse"]["mu"].dims
        assert "hierarchy" in pc.viz["mcse"]["theta"].dims
        assert "model" in pc.viz["mcse"]["mu"].dims
        # checking aesthetics
        assert "/color" in pc.aes.groups
        assert "model" in pc.aes["color"].dims
        assert "/x" in pc.aes.groups

    def test_plot_pair(self, datatree, backend):
        visuals = {"divergence": True}
        pc = plot_pair(
            datatree,
            var_names=["mu", "tau", "theta"],
            coords={"hierarchy": 0},
            triangle="both",
            visuals=visuals,
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert "divergence" in pc.viz.data_vars
        assert "scatter" in pc.viz.data_vars
        assert "histogram2d" not in pc.viz.data_vars
        assert "hexbin" not in pc.viz.data_vars
        assert "xlabel" in pc.viz.data_vars
        assert "ylabel" in pc.viz.data_vars
        assert "chain" in pc.viz["scatter"].dims
        assert "chain" in pc.viz["divergence"].dims
        assert "chain" not in pc.viz["xlabel"].dims
        assert "chain" not in pc.viz["ylabel"].dims
        assert "col_index" in pc.viz["xlabel"].dims
        assert "row_index" in pc.viz["ylabel"].dims
        assert pc.viz["scatter"].dims == ("row_index", "col_index", "chain")

    @pytest.mark.parametrize("triangle", ("both", "upper", "lower"))
    @pytest.mark.parametrize("marginal", (True, False))
    def test_plot_pair_triangle(self, datatree, marginal, triangle, backend):
        visuals = {"divergence": True}
        pc = plot_pair(
            datatree,
            var_names=["mu", "tau", "theta"],
            coords={"hierarchy": 0},
            marginal=marginal,
            triangle=triangle,
            visuals=visuals,
            backend=backend,
        )
        rows = pc.viz.row_index.values
        cols = pc.viz.col_index.values
        for row_no in rows:
            for col_no in cols:
                if row_no == col_no:
                    assert pc.viz.scatter[row_no, col_no].values[0] is None
                elif row_no > col_no:
                    if triangle in ("lower", "both"):
                        assert pc.viz.scatter[row_no, col_no].values[0] is not None
                    else:
                        assert pc.viz.scatter[row_no, col_no].values[0] is None
                else:
                    if triangle in ("upper", "both"):
                        assert pc.viz.scatter[row_no, col_no].values[0] is not None
                    else:
                        assert pc.viz.scatter[row_no, col_no].values[0] is None

    @pytest.mark.parametrize("levels", (10, [0.1, 0.5, 0.9]))
    def test_plot_pair_levels(self, datatree, levels, backend):
        visuals = {"contour": True, "contourf": True}
        pc = plot_pair(
            datatree,
            var_names=["mu", "tau", "theta"],
            coords={"hierarchy": 0},
            marginal=True,
            marginal_kind="kde",
            triangle="both",
            levels=levels,
            visuals=visuals,
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert "contour" in pc.viz.data_vars
        assert "contourf" in pc.viz.data_vars
        assert "scatter" in pc.viz.data_vars
        assert "xlabel" in pc.viz.data_vars
        assert "ylabel" in pc.viz.data_vars
        assert "chain" in pc.viz["scatter"].dims
        assert "chain" not in pc.viz["xlabel"].dims
        assert "chain" not in pc.viz["ylabel"].dims
        assert "col_index" in pc.viz["xlabel"].dims
        assert "row_index" in pc.viz["ylabel"].dims
        assert pc.viz["contour"].dims == ("row_index", "col_index")
        assert pc.viz["contourf"].dims == ("row_index", "col_index")
        assert pc.viz["scatter"].dims == ("row_index", "col_index", "chain")

    @pytest.mark.parametrize("visual", ["histogram2d", "hexbin"])
    def test_plot_pair_bivariate_histograms(self, datatree, backend, visual):
        stats = {
            "histogram2d": {"bins": (4, 3), "density": False},
            "hexbin": {"gridsize": (4, 3), "density": False},
        }
        pc = plot_pair(
            datatree,
            var_names=["mu", "tau", "theta"],
            coords={"hierarchy": 0},
            marginal=False,
            visuals={
                "scatter": False,
                visual: {"alpha": 0.4, "cmap": "magma", "vmin": 0, "vmax": 25},
            },
            stats={visual: stats[visual]},
            backend=backend,
        )

        assert visual in pc.viz.data_vars
        assert pc.viz[visual].dims == ("row_index", "col_index")
        rendered = pc.get_viz(visual, sel={"row_index": 1, "col_index": 0})
        if backend == "none":
            assert rendered["function"] == visual
            assert rendered["alpha"] == 0.4
            assert rendered["cmap"] == "magma"
            assert rendered["vmin"] == 0
            assert rendered["vmax"] == 25
            if visual == "histogram2d":
                assert rendered["values"].shape == (4, 3)
            else:
                assert rendered["values"].shape == (32,)
            assert rendered["values"].sum() == 400

    @pytest.mark.parametrize("visual", ["histogram2d", "hexbin"])
    def test_plot_pair_bivariate_histograms_with_mapped_sample_dim(self, datatree, backend, visual):
        stats = {
            "histogram2d": {"bins": (4, 3), "density": False},
            "hexbin": {"gridsize": (4, 3), "density": False},
        }
        pc = plot_pair(
            datatree,
            var_names=["mu", "tau"],
            marginal=False,
            visuals={"scatter": False, visual: True},
            aes_by_visuals={visual: ["overlay"]},
            stats={visual: stats[visual]},
            backend=backend,
        )

        assert pc.viz[visual].dims == ("row_index", "col_index", "chain")
        if backend == "none":
            for chain in range(4):
                rendered = pc.get_viz(visual, sel={"row_index": 1, "col_index": 0, "chain": chain})
                assert rendered["values"].sum() == 100

    def test_plot_pair_bivariate_histograms_can_overlay(self, datatree, backend):
        pc = plot_pair(
            datatree,
            var_names=["mu", "tau"],
            marginal=False,
            visuals={"histogram2d": {"alpha": 0.4}, "hexbin": {"alpha": 0.4}},
            stats={
                "histogram2d": {"bins": 4, "density": False},
                "hexbin": {"gridsize": (4, 3), "density": False},
            },
            backend=backend,
        )

        assert "histogram2d" in pc.viz.data_vars
        assert "hexbin" in pc.viz.data_vars
        assert "scatter" in pc.viz.data_vars
        if backend == "none":
            target = pc.viz["plot"].isel(row_index=1, col_index=0).item()
            functions = [artist["function"] for artist in target]
            assert functions[:3] == ["histogram2d", "hexbin", "scatter"]

    @pytest.mark.parametrize("visual", ["histogram2d", "hexbin"])
    def test_plot_pair_bivariate_histograms_keep_diagonal_marginals(
        self, datatree, backend, visual
    ):
        stat_kwargs = {"bins": 4} if visual == "histogram2d" else {"gridsize": 4}
        pc = plot_pair(
            datatree,
            var_names=["mu", "tau", "theta"],
            coords={"hierarchy": 0},
            marginal=True,
            visuals={"scatter": False, visual: True},
            stats={visual: stat_kwargs},
            backend=backend,
        )

        assert "dist" in pc.viz.data_vars
        assert pc.viz["dist"].dims == ("row_index", "col_index")
        assert pc.get_viz("dist", sel={"row_index": 0, "col_index": 0}) is not None

    @pytest.mark.parametrize("visual", ["histogram2d", "hexbin"])
    def test_plot_pair_focus_bivariate_histograms(self, datatree, backend, visual):
        stat_kwargs = (
            {"bins": 4, "density": False}
            if visual == "histogram2d"
            else {
                "gridsize": 4,
                "density": False,
            }
        )
        pc = plot_pair_focus(
            datatree,
            focus_var=datatree.posterior["theta"].sel(hierarchy=0),
            var_names=["mu", "tau"],
            visuals={"scatter": False, visual: True},
            stats={visual: stat_kwargs},
            backend=backend,
        )

        assert visual in pc.viz.children
        assert pc.viz[visual]["mu"].dims == ()

    @pytest.mark.parametrize("visual", ["histogram2d", "hexbin"])
    def test_plot_pair_bivariate_histograms_subset_mapped_weights(self, backend, visual):
        rng = np.random.default_rng(0)
        data = xr.Dataset(
            {
                "x": (("group", "chain", "draw"), rng.normal(size=(2, 2, 20))),
                "y": (("group", "chain", "draw"), rng.normal(size=(2, 2, 20))),
            },
            coords={"group": [0, 1]},
        )
        weights = xr.DataArray(
            np.stack([np.ones((2, 20)), np.full((2, 20), 2.0)]),
            dims=("group", "chain", "draw"),
            coords={"group": [0, 1]},
        )
        stat_kwargs = {"bins": 4} if visual == "histogram2d" else {"gridsize": 4}

        pc = plot_pair(
            data,
            var_names=["x", "y"],
            marginal=False,
            visuals={"scatter": False, visual: True},
            aes_by_visuals={visual: ["group"]},
            stats={visual: {**stat_kwargs, "density": False, "weights": weights}},
            backend=backend,
        )

        assert pc.viz[visual].dims == ("row_index", "col_index")
        if backend == "none":
            for row, col, expected in ((2, 0, 40), (3, 1, 80)):
                rendered = pc.get_viz(visual, sel={"row_index": row, "col_index": col})
                assert rendered["values"].sum() == expected

    def test_plot_pair_sample(self, datatree_sample, backend):
        visuals = {"divergence": True}
        sample_dims = ["sample"]
        pc = plot_pair(
            datatree_sample,
            var_names=["mu", "tau", "theta"],
            coords={"hierarchy": 0},
            marginal=True,
            marginal_kind="kde",
            triangle="both",
            sample_dims=sample_dims,
            visuals=visuals,
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert "divergence" in pc.viz.data_vars
        assert "scatter" in pc.viz.data_vars
        assert "xlabel" in pc.viz.data_vars
        assert "ylabel" in pc.viz.data_vars
        assert "chain" not in pc.viz["scatter"].dims
        assert "chain" not in pc.viz["divergence"].dims
        assert "chain" not in pc.viz["xlabel"].dims
        assert "chain" not in pc.viz["ylabel"].dims
        assert "col_index" in pc.viz["xlabel"].dims
        assert "row_index" in pc.viz["ylabel"].dims
        assert pc.viz["divergence"].dims == ("row_index", "col_index")
        assert pc.viz["scatter"].dims == ("row_index", "col_index")

    def test_plot_pair_focus(self, datatree, backend):
        visuals = {"divergence": True}
        pc = plot_pair_focus(
            datatree,
            focus_var=datatree.posterior["theta"].sel(hierarchy=0),
            backend=backend,
            visuals=visuals,
        )
        assert "figure" in pc.viz.data_vars
        assert "scatter" in pc.viz.children
        assert "divergence" in pc.viz.children
        assert "chain" in pc.viz["scatter"]["mu"].dims
        assert "chain" in pc.viz["divergence"]["mu"].dims
        assert "hierarchy" not in pc.viz["scatter"]["mu"].dims
        assert "hierarchy" in pc.viz["scatter"]["theta"].dims
        assert pc.viz["xlabel"]["mu"].dims == ()
        assert pc.viz["xlabel"]["theta"].dims == ("hierarchy",)

    def test_plot_pair_focus_sample(self, datatree_sample, backend):
        visuals = {"divergence": True}
        sample_dims = ["sample"]
        pc = plot_pair_focus(
            datatree_sample,
            focus_var=datatree_sample.posterior["theta"].sel(hierarchy=0),
            sample_dims=sample_dims,
            backend=backend,
            visuals=visuals,
        )
        assert "figure" in pc.viz.data_vars
        assert "scatter" in pc.viz.children
        assert "divergence" in pc.viz.children
        assert "chain" not in pc.viz["scatter"]["mu"].dims
        assert "chain" not in pc.viz["divergence"]["mu"].dims
        assert "hierarchy" not in pc.viz["scatter"]["mu"].dims
        assert "hierarchy" in pc.viz["scatter"]["theta"].dims
        assert pc.viz["xlabel"]["mu"].dims == ()
        assert pc.viz["xlabel"]["theta"].dims == ("hierarchy",)

    @pytest.mark.parametrize("divergences", ["none", "one", "two", "all_but_one", "all"])
    @pytest.mark.parametrize("norm_method", (None, "normal", "minmax", "rank"))
    def test_plot_parallel(self, datatree, norm_method, backend, divergences):
        diverging = xr.zeros_like(datatree.sample_stats["diverging"], dtype=bool)
        total = diverging.size
        count = {
            "none": 0,
            "one": 1,
            "two": 2,
            "all_but_one": total - 1,
            "all": total,
        }[divergences]
        diverging.values.flat[:count] = True

        dt = datatree.copy()
        dt["sample_stats"] = dt["sample_stats"].to_dataset().assign(diverging=diverging)

        pc = plot_parallel(
            dt,
            var_names=["theta", "tau", "mu"],
            norm_method=norm_method,
            label_type="vert",
            visuals={"xticks": {"rotation": 30}},
            backend=backend,
        )

        assert "figure" in pc.viz.data_vars
        assert "line" in pc.viz.children
        assert "diverging" in pc.viz["line"].dims
        assert "xticks" in pc.viz.children
        assert "diverging" not in pc.viz["xticks"].dims
        assert "labels" in pc.viz["xticks"].dims

        expected_counts = {False: total - count, True: count}
        assert set(pc.viz["line"].coords["diverging"].values.tolist()) == {
            value for value, n in expected_counts.items() if n
        }

        if backend == "none":
            for value, n in expected_counts.items():
                if n:
                    line = pc.get_viz("line", diverging=value)
                    assert line["y"].shape == (len(line["x"]), n)

    @pytest.mark.parametrize("norm_method", (None, "normal", "minmax", "rank"))
    def test_plot_parallel_sample(self, datatree_sample, norm_method, backend):
        visuals = {"xticks": {"rotation": 30}}
        pc = plot_parallel(
            datatree_sample,
            var_names=["theta", "tau", "mu"],
            norm_method=norm_method,
            label_type="vert",
            visuals=visuals,
            sample_dims="sample",
            backend=backend,
        )
        assert "figure" in pc.viz.data_vars
        assert "line" in pc.viz.children
        assert "diverging" in pc.viz["line"].dims
        assert "xticks" in pc.viz.children
        assert "diverging" not in pc.viz["xticks"].dims
        assert "labels" in pc.viz["xticks"].dims

    @pytest.mark.parametrize("extrapolation_factor", [1.5, None])
    def test_plot_ppc_censored(self, datatree_censored, backend, extrapolation_factor):
        pc = plot_ppc_censored(
            datatree_censored,
            var_names="time",
            backend=backend,
            extrapolation_factor=extrapolation_factor,
        )

        assert "figure" in pc.viz.data_vars
        assert "predictive" in pc.viz.children
        assert "observed_km" in pc.viz.children
        assert "time" in pc.viz["predictive"]
        assert "time" in pc.viz["observed_km"]

    @pytest.mark.parametrize("kind", ["kde", "ecdf", "hist", "dot"])
    def test_plot_ppc_dist(self, datatree, kind, backend):
        pc = plot_ppc_dist(datatree, kind=kind, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "/overlay_ppc" in pc.aes.groups
        assert "y" in pc.viz["predictive_dist"]
        assert "y" in pc.viz["observed_dist"]

    @pytest.mark.filterwarnings("ignore:This diagnostic uses the `observed_data` group")
    @pytest.mark.parametrize("show_observed_as", ["none", "summary", "full"])
    @pytest.mark.parametrize(
        "plot_func, fixture, kwargs, full_visual, has_summary",
        [
            (plot_ppc_dist, "datatree", {}, "observed_dist", True),
            (plot_ppc_dist_pit, "datatree", {}, "observed_dist", True),
            (plot_ppc_rootogram, "datatree3", {}, "observed_markers", True),
            (plot_ppc_interval, "datatree", {}, "observed_markers", False),
            (plot_ppc_tstat, "datatree", {}, "observed_tstat", False),
            (plot_ppc_censored, "datatree_censored", {"var_names": "time"}, "observed_km", False),
        ],
    )
    def test_plot_ppc_prior_observed(
        self,
        request,
        plot_func,
        fixture,
        kwargs,
        full_visual,
        has_summary,
        show_observed_as,
        backend,
    ):
        dt = request.getfixturevalue(fixture).copy()
        if "prior_predictive" not in dt.children:
            dt["prior_predictive"] = dt["posterior_predictive"]
        with rc_context({"plot.prior_predictive_observed": show_observed_as}):
            pc = plot_func(dt, group="prior_predictive", backend=backend, **kwargs)
        summary_visuals = {"observed_interval", "observed_point"}
        if show_observed_as == "none":
            expected = set()
        elif show_observed_as == "summary" and has_summary:
            expected = summary_visuals
        else:
            expected = {full_visual}
        assert summary_visuals.union({full_visual}).intersection(pc.viz.children) == expected

    @pytest.mark.parametrize("kind", ["kde", "ecdf"])
    def test_plot_ppc_dist_groupby(self, datatree, kind, backend):
        rng = np.random.default_rng(3)
        datatree = datatree.map_over_datasets(
            lambda ds: (
                ds.assign_coords(region=(["obs_dim"], rng.choice(["a", "b"], size=29)))
                if "obs_dim" in ds.dims
                else ds
            )
        )
        pc = plot_ppc_dist(datatree, kind=kind, backend=backend, cols=["region"])
        assert "figure" in pc.viz.data_vars
        assert "/overlay_ppc" in pc.aes.groups
        assert "y" in pc.viz["predictive_dist"]
        assert "y" in pc.viz["observed_dist"]
        assert len(pc.get_viz("plot")) == 2

    @pytest.mark.parametrize("kind", ["kde", "ecdf", "hist", "dot"])
    def test_plot_ppc_dist_pit(self, datatree, kind, backend):
        datatree = datatree.map_over_datasets(
            lambda ds: ds.assign(y2=ds["y"]) if "y" in ds.data_vars else ds
        )
        pc = plot_ppc_dist_pit(datatree, kind=kind, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "/overlay_ppc" in pc.aes.groups
        assert "y" in pc.viz["predictive_dist"]
        assert "y" in pc.viz["observed_dist"]
        assert "y2" in pc.viz["predictive_dist"]
        assert "y2" in pc.viz["observed_dist"]

    def test_plot_ppc_interval(self, datatree, backend):
        pc = plot_ppc_interval(datatree, backend=backend)
        assert isinstance(pc, PlotCollection)

        children_keys = list(pc.viz.children.keys())
        assert any("observed_markers" in key for key in children_keys)
        assert any("twig" in key for key in children_keys)
        assert any("trunk" in key for key in children_keys)

    def test_plot_ppc_pava(self, datatree_binary, backend):
        pc = plot_ppc_pava(datatree_binary, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "lines" in pc.viz.children
        assert "y" in pc.viz["plot"]

    def test_plot_ppc_pava_residuals(self, datatree_binary, backend):
        pc = plot_ppc_pava_residuals(datatree_binary, x_var=np.linspace(0, 1, 100), backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "markers" in pc.viz.children
        assert "y" in pc.viz["plot"]

    def test_plot_loo_pava(self, datatree_binary, backend):
        pc = plot_loo_pava(datatree_binary, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "lines" in pc.viz.children
        assert "y" in pc.viz["plot"]

    @pytest.mark.parametrize("coverage", [False, True])
    def test_plot_ppc_pit(self, datatree, coverage, backend):
        pc = plot_ppc_pit(datatree, coverage=coverage, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "y" in pc.viz["plot"]
        assert "ecdf_lines" in pc.viz.children

    def test_plot_ppc_pit_multiple_vars(self, datatree, backend):
        datatree = datatree.map_over_datasets(
            lambda ds: ds.assign(y2=ds["y"]) if "y" in ds.data_vars else ds
        )
        pc = plot_ppc_pit(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "y" in pc.viz["plot"].data_vars
        assert "y2" in pc.viz["plot"].data_vars
        assert "ecdf_lines" in pc.viz.children

    def test_plot_ppc_rootogram(self, datatree3, backend):
        pc = plot_ppc_rootogram(datatree3, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "predictive_markers" in pc.viz.children
        assert "y" in pc.viz["plot"]

    def test_plot_ppc_rootogram_continuous_error(self, datatree, backend):
        with pytest.raises(ValueError, match="This function only works for discrete data"):
            plot_ppc_rootogram(datatree, backend=backend)

    @pytest.mark.parametrize("kind", ["kde", "ecdf", "hist", "dot"])
    def test_plot_ppc_tstat(self, datatree, kind, backend):
        pc = plot_ppc_tstat(datatree, kind=kind, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "dist" in pc.viz.children
        assert "observed_tstat" in pc.viz.children
        assert "y" in pc.viz["plot"]

    def test_plot_prior_posterior(self, datatree, backend):
        pc = plot_prior_posterior(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "group" not in pc.viz["plot"].coords
        assert "group" in pc.viz["dist"].coords
        assert set(pc.viz["legend"].data_vars) == {"group"}

    def test_plot_prior_posterior_dict(self, datatree, backend):
        models = {"m1": datatree, "m2": datatree}
        pc = plot_prior_posterior(models, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "group" not in pc.viz["plot"].coords
        assert "group" in pc.viz["dist"].coords
        assert "model" in pc.viz["dist"].coords
        assert set(pc.viz["legend"].data_vars) == {"group", "model"}

    def test_plot_prior_posterior_model_legend(self, datatree, backend):
        if backend == "none":
            pytest.skip("Backend has no rendered legend")
        pc = plot_prior_posterior(
            {"m1": datatree, "m2": datatree}, var_names=["mu"], backend=backend
        )
        if backend == "matplotlib":
            legend = pc.viz["legend"]["model"].item()
            labels = [text.get_text() for text in legend.get_texts()]
            colors = [handle.get_color() for handle in legend.legend_handles]
        elif backend == "bokeh":
            legend = pc.viz["legend"]["model"].item()
            labels = [item.label.value for item in legend.items]
            colors = [item.renderers[0].glyph.line_color for item in legend.items]
        else:
            figure = pc.get_viz("figure")
            assert figure.layout.legend2.title.text == "model"
            assert pc.viz["legend"]["model"].item() is figure.layout.legend2
            entries = [
                trace for trace in figure.data if trace.showlegend and trace.legend == "legend2"
            ]
            labels = [trace.name for trace in entries]
            colors = [trace.line.color for trace in entries]
        assert labels == ["m1", "m2"]
        assert colors == [
            pc.get_aes_kwargs(["color"], "mu", {"model": model})["color"] for model in ["m1", "m2"]
        ]

    @pytest.mark.parametrize("legend", [False, {"dim": "group"}])
    def test_plot_prior_posterior_custom_legend(self, datatree, legend, backend):
        pc = plot_prior_posterior(
            {"m1": datatree, "m2": datatree}, backend=backend, visuals={"legend": legend}
        )
        if legend is False:
            assert "legend" not in pc.viz.children
        else:
            assert set(pc.viz["legend"].data_vars) == {"group"}

    def test_plot_prior_posterior_color_override(self, datatree, backend):
        pc = plot_prior_posterior(
            {"m1": datatree, "m2": datatree},
            backend=backend,
            aes={"color": ["group"], "linestyle": ["model"]},
        )
        assert set(pc.viz["legend"].data_vars) == {"group"}

    @pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto")
    def test_plot_psense_dist(self, datatree, backend):
        pc = plot_psense_dist(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "component_group" in pc.viz["plot"]["mu"].dims
        assert "alpha" not in pc.viz["plot"]["mu"].dims
        assert "mu" in pc.viz["credible_interval"]
        assert "component_group" in pc.viz["credible_interval"]["mu"].dims
        assert "alpha" in pc.viz["credible_interval"]["mu"].dims
        assert "hierarchy" in pc.viz["credible_interval"]["theta"].dims

    @pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto")
    @pytest.mark.parametrize("plot", [plot_prior_posterior, plot_psense_dist])
    def test_legend_visuals(self, datatree, backend, plot):
        pc = plot(datatree, backend=backend, visuals={"legend": {"title": "Custom"}})
        assert "legend" in pc.viz.children
        pc = plot(datatree, backend=backend, visuals={"legend": False})
        assert "legend" not in pc.viz.children

    @pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto")
    def test_plot_psense_dist_sample(self, datatree_sample, backend):
        pc = plot_psense_dist(datatree_sample, backend=backend, sample_dims="sample")
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "component_group" in pc.viz["plot"]["mu"].dims
        assert "alpha" not in pc.viz["plot"]["mu"].dims
        assert "mu" in pc.viz["credible_interval"]
        assert "component_group" in pc.viz["credible_interval"]["mu"].dims
        assert "alpha" in pc.viz["credible_interval"]["mu"].dims
        assert "hierarchy" in pc.viz["credible_interval"]["theta"].dims

    @pytest.mark.parametrize("kind, aes_key", [("kde", "linestyle"), ("dot", "marker")])
    def test_plot_psense_dist_pareto_k_highlight(
        self, datatree, backend, monkeypatch, kind, aes_key
    ):
        weights = datatree.posterior["mu"]
        k_values = {"prior": (0.9, 0.1), "likelihood": (0.2, 0.3)}
        monkeypatch.setattr(
            "arviz_plots.plots.psense_dist_plot._get_power_scale_weights",
            lambda *args, group, **kwargs: (weights, weights, *k_values[group]),
        )
        with pytest.warns(UserWarning, match="Estimated shape parameter of Pareto"):
            pc = plot_psense_dist(datatree, var_names=["mu"], kind=kind, backend=backend)
        mapping = pc.aes[aes_key]["mapping"]
        default = mapping.sel(component_group="prior", alpha=1).item()
        highlighted = (mapping != default).transpose("component_group", "alpha")
        assert highlighted.sel(component_group="prior").values.tolist() == [True, False, False]
        assert not highlighted.sel(component_group="likelihood").any()
        if backend == "none":
            dist = pc.viz["dist"]["mu"]
            for group in ("prior", "likelihood"):
                for alpha in mapping.alpha.values:
                    sel = {"component_group": group, "alpha": alpha}
                    assert dist.sel(sel).item()[aes_key] == mapping.sel(sel).item()

    @pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto")
    @pytest.mark.parametrize("kind", ["kde", "dot"])
    def test_plot_psense_dist_custom_aes(self, datatree, backend, kind):
        pc = plot_psense_dist(
            datatree,
            var_names=["mu"],
            kind=kind,
            backend=backend,
            aes={"alpha": ["component_group"]},
            alpha=[0.2, 0.9],
        )
        assert "dist" in pc.viz.children
        if backend == "none":
            dist = pc.viz["dist"]["mu"]
            for group, alpha in (("prior", 0.2), ("likelihood", 0.9)):
                for visual in dist.sel(component_group=group).values.flatten():
                    assert visual["alpha"] == alpha

    @pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto")
    def test_plot_psense_dist_hist(self, datatree, backend):
        pc = plot_psense_dist(datatree, var_names=["mu"], kind="hist", backend=backend)
        assert "dist" in pc.viz.children
        assert "alpha" in pc.viz["dist"]["mu"].dims

    def test_plot_psense_quantities(self, datatree, backend):
        pc = plot_psense_quantities(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "quantities" in pc.viz["plot"]["mu"].dims
        assert "mean" in pc.viz["plot"]["quantities"]

    @pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
    def test_plot_rank(self, datatree, backend):
        pc = plot_rank(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "hierarchy" not in pc.viz["plot"]["mu"].dims
        assert "hierarchy" in pc.viz["plot"]["theta"].dims
        assert "/color" in pc.aes.groups
        assert "mapping" in pc.aes["overlay"]
        assert "chain" in pc.aes["overlay"]["mapping"].dims

    @pytest.mark.parametrize("compact", (True, False))
    @pytest.mark.parametrize("combined", (True, False))
    @pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
    def test_plot_rank_dist(self, datatree, backend, compact, combined):
        pc = plot_rank_dist(datatree, backend=backend, compact=compact, combined=combined)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        if combined:
            assert "chain" not in pc.viz["dist"]["theta"].dims
        else:
            assert "chain" in pc.viz["dist"]["theta"].dims
        if compact:
            assert "hierarchy" not in pc.viz["plot"]["theta"].dims
        else:
            assert "hierarchy" in pc.viz["plot"]["theta"].dims

    @pytest.mark.parametrize("combined", (True, False))
    def test_plot_ridge(self, datatree, backend, combined):
        pc = plot_ridge(datatree, backend=backend, combined=combined)
        assert "plot" in pc.viz.data_vars
        assert "/y" in pc.aes.groups
        assert all(var_name in pc.aes["y"].data_vars for var_name in datatree.posterior.data_vars)
        assert "edge" in pc.viz.children
        assert "mu" in pc.viz["edge"]
        assert "hierarchy" not in pc.viz["edge"]["mu"].dims
        assert "hierarchy" in pc.viz["edge"]["theta"].dims

    def test_plot_ridge_sample(self, datatree_sample, backend):
        pc = plot_ridge(datatree_sample, backend=backend, sample_dims="sample")
        assert "plot" in pc.viz.data_vars
        assert "edge" in pc.viz.children
        assert "mu" in pc.viz["edge"]
        assert "hierarchy" not in pc.viz["edge"]["mu"].dims
        assert "hierarchy" in pc.viz["edge"]["theta"].dims

    def test_plot_ridge_models(self, datatree, datatree2, backend):
        pc = plot_ridge({"c": datatree, "n": datatree2}, backend=backend)
        assert "plot" in pc.viz.data_vars
        assert "/color" in pc.aes.groups
        assert "/edge" in pc.viz.groups
        assert "mu" in pc.viz["edge"].data_vars
        assert "hierarchy" not in pc.viz["edge"]["mu"].dims
        assert "hierarchy" in pc.viz["edge"]["theta"].dims
        assert "model" in pc.viz["edge"]["mu"].dims

    def test_plot_ridge_extendable(self, datatree, backend):
        dt_aux = (
            datatree["posterior"]
            .dataset.expand_dims(column=3)
            .assign_coords(column=["labels", "ridge", "ess"])
        )
        pc = plot_ridge(dt_aux, combined=True, backend=backend)
        mock_ess = datatree["posterior"].dataset.mean(("chain", "draw"))
        pc.map(visuals.scatter_x, "ess", data=mock_ess, coords={"column": "ess"}, color="blue")
        assert "plot" in pc.viz.data_vars
        assert pc.viz["plot"].sizes["column"] == 3
        assert "ess" in pc.viz.children

    @pytest.mark.parametrize("pseudo_dim", ("__variable__", "hierarchy", "group"))
    def test_plot_ridge_aes_labels_shading(self, backend, datatree_4d, pseudo_dim):
        pc = plot_forest(
            datatree_4d,
            aes={"color": [pseudo_dim]},
            aes_by_visuals={"labels": ["color"]},
            shade_label=pseudo_dim,
            backend=backend,
        )
        assert "plot" in pc.viz.data_vars
        assert "shade" in pc.viz.children
        if pseudo_dim != "__variable__":
            assert pc.aes["alpha"]["neutral_element"].item() == 0
            assert 0 in pc.aes["alpha"]["mapping"].values
            assert pseudo_dim in pc.viz["shade"].dims

    def test_plot_ridge_forwards_labeller(self, datatree, backend):
        def _get_label_text(artist, backend):
            if backend == "matplotlib":
                return artist.get_text()
            if backend == "plotly":
                return artist.text[0]
            if backend == "none":
                return artist["string"]
            if backend == "bokeh":
                return artist.data_source.data["text"][0]
            raise ValueError(f"Unknown backend: {backend}")

        labeller = MapLabeller(var_name_map={"mu": "MY_MU"})
        pc = plot_ridge(
            datatree,
            var_names=["mu"],
            labels=["__variable__"],
            labeller=labeller,
            backend=backend,
        )
        label_artist = pc.viz["variable_label"]["mu"].item()
        assert "variable_label" in pc.viz.children
        assert "mu" in pc.viz["variable_label"]
        assert _get_label_text(label_artist, backend) == "MY_MU"

    @pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
    def test_plot_trace(self, datatree, backend):
        pc = plot_trace(datatree, backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert pc.viz["trace"]["mu"].shape == (4,)

    def test_plot_trace_sample(self, datatree_sample, backend):
        pc = plot_trace(datatree_sample, sample_dims="sample", backend=backend)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert pc.viz["trace"]["mu"].shape == ()

    @pytest.mark.parametrize("compact", (True, False))
    @pytest.mark.parametrize("combined", (True, False))
    @pytest.mark.filterwarnings("ignore:At least one parameter has an ESS below ")
    def test_plot_trace_dist(self, datatree, backend, compact, combined):
        pc = plot_trace_dist(datatree, backend=backend, compact=compact, combined=combined)
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        assert "chain" in pc.viz["trace"]["theta"].dims
        if combined:
            assert "chain" not in pc.viz["dist"]["theta"].dims
        else:
            assert "chain" in pc.viz["dist"]["theta"].dims
        if compact:
            assert "hierarchy" not in pc.viz["plot"]["theta"].dims
        else:
            assert "hierarchy" in pc.viz["plot"]["theta"].dims

    @pytest.mark.parametrize("compact", (True, False))
    def test_plot_trace_dist_sample(self, datatree_sample, backend, compact):
        pc = plot_trace_dist(
            datatree_sample, backend=backend, sample_dims="sample", compact=compact
        )
        assert "figure" in pc.viz.data_vars
        assert "plot" not in pc.viz.data_vars
        assert "plot" in pc.viz.children
        if compact:
            assert "hierarchy" not in pc.viz["plot"]["theta"].dims
        else:
            assert "hierarchy" in pc.viz["plot"]["theta"].dims

    def test_add_references_scalar(self, datatree, backend):
        pc = plot_dist(datatree, backend=backend)
        add_lines(pc, 0)
        assert "mu" in pc.viz["ref_line"]
        assert "ref_dim" not in pc.viz["ref_line"]["mu"].dims

    def test_add_references_array(self, datatree, backend):
        pc = plot_dist(datatree, backend=backend)
        add_lines(pc, [0, 1])
        assert "mu" in pc.viz["ref_line"]
        assert "ref_dim" in pc.viz["ref_line"]["mu"].dims

    def test_add_references_dict(self, datatree, backend):
        pc = plot_dist(datatree, backend=backend)
        add_lines(pc, {"mu": [0, 1]})
        assert "mu" in pc.viz["ref_line"]
        assert "theta" not in pc.viz["ref_line"]
        assert "ref_dim" in pc.viz["ref_line"]["mu"].dims

    def test_add_references_ds(self, datatree, backend):
        pc = plot_dist(datatree, backend=backend)
        add_lines(
            pc,
            datatree.posterior.dataset.quantile((0.1, 0.5, 0.9), dim=["chain", "draw"]),
            ref_dim="quantile",
        )
        assert "mu" in pc.viz["ref_line"]
        assert "theta" in pc.viz["ref_line"]
        assert "ref_dim" not in pc.viz["ref_line"].dims
        assert "quantile" in pc.viz["ref_line"].dims

    def test_add_references_aes(self, datatree, backend):
        pc = plot_dist(datatree, backend=backend)
        add_lines(pc, [0, 1], aes_by_visuals={"ref_line": ["color"]})
        assert "mu" in pc.viz["ref_line"].data_vars
        assert "ref_dim" in pc.viz["ref_line"]["mu"].dims
        assert "/color" in pc.aes.groups
        assert "ref_dim" in pc.aes["color"].dims

    def test_add_bands_array(self, datatree, backend):
        pc = plot_dist(datatree, backend=backend)
        add_bands(pc, [(0, 1), (2, 4)])
        assert "mu" in pc.viz["ref_band"]
        assert "ref_dim" in pc.viz["ref_band"]["mu"].dims

    def test_add_bands_dict(self, datatree, backend):
        pc = plot_dist(datatree, backend=backend)
        add_bands(pc, {"mu": [(0, 1)]})
        assert "mu" in pc.viz["ref_band"]
        assert "theta" not in pc.viz["ref_band"]
        assert "ref_dim" in pc.viz["ref_band"]["mu"].dims

    def test_add_bands_aes(self, datatree, backend):
        pc = plot_dist(datatree, backend=backend)
        add_bands(pc, [(0, 1), (2, 5)], aes_by_visuals={"ref_band": ["color"]})
        assert "mu" in pc.viz["ref_band"].data_vars
        assert "ref_dim" in pc.viz["ref_band"]["mu"].dims
        assert "/color" in pc.aes.groups
        assert "ref_dim" in pc.aes["color"].dims
