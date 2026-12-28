# pylint: disable=no-self-use, redefined-outer-name
"""Test PlotCollection."""

import numpy as np
import pytest
import xarray.testing as xrt
from arviz_base import dict_to_dataset, load_arviz_data
from xarray import DataArray, Dataset, DataTree, concat, full_like

from arviz_plots import PlotCollection


@pytest.fixture(scope="module")
def dataset(seed=31):
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=(3, 10))
    theta = rng.normal(size=(3, 10, 7))
    eta = rng.normal(size=(3, 10, 4, 7))

    return dict_to_dataset(
        {"mu": mu, "theta": theta, "eta": eta},
        dims={"theta": ["hierarchy"], "eta": ["group", "hierarchy"]},
    )


@pytest.mark.parametrize("backend", ["matplotlib", "bokeh", "plotly"])
@pytest.mark.usefixtures("clean_plots")
@pytest.mark.usefixtures("check_skips")
class TestFaceting:
    def test_wrap(self, dataset, backend):
        pc = PlotCollection.wrap(
            dataset[["theta", "eta"]], backend=backend, cols=["hierarchy"], col_wrap=4
        )
        assert "plot" in pc.viz.data_vars
        assert pc.viz["plot"].shape == (7,)
        assert pc.viz["row_index"].max() == 1
        assert pc.viz["col_index"].max() == 3

    def test_wrap_col_wrap_none(self, dataset, backend):
        pc = PlotCollection.wrap(
            dataset[["theta", "eta"]],
            backend=backend,
            cols=["hierarchy"],
            col_wrap=None,
        )
        assert pc.viz["col_index"].max() == 2
        assert pc.viz["row_index"].max() == 2

    def test_wrap_variable(self, dataset, backend):
        pc = PlotCollection.wrap(dataset, backend=backend, cols=["__variable__", "group"])
        assert "plot" not in pc.viz.data_vars
        assert "/plot" in pc.viz.groups
        assert all(var_name in pc.viz["plot"].data_vars for var_name in ("mu", "theta", "eta"))
        assert pc.viz["plot"]["mu"].size == 1
        assert pc.viz["plot"]["theta"].size == 1
        assert pc.viz["plot"]["eta"].size == 4

    def test_wrap_only_variable(self, dataset, backend):
        pc = PlotCollection.wrap(dataset, backend=backend, cols=["__variable__"])
        assert "plot" not in pc.viz.data_vars
        assert "/plot" in pc.viz.groups
        assert all(var_name in pc.viz["plot"].data_vars for var_name in ("mu", "theta", "eta"))
        assert pc.viz["plot"]["mu"].size == 1
        assert pc.viz["plot"]["theta"].size == 1
        assert pc.viz["plot"]["eta"].size == 1

    def test_grid(self, dataset, backend):
        pc = PlotCollection.grid(
            dataset[["theta", "eta"]], backend=backend, cols=["chain"], rows=["hierarchy"]
        )
        assert "plot" in pc.viz.data_vars
        assert not pc.viz.children
        assert "chain" in pc.viz["plot"].dims
        assert pc.viz["plot"].sizes["chain"] == 3
        assert "hierarchy" in pc.viz["plot"].dims
        assert pc.viz["plot"].sizes["hierarchy"] == 7
        assert "group" not in pc.viz["plot"].dims

    def test_grid_scalar(self, dataset, backend):
        pc = PlotCollection.grid(dataset, backend=backend)
        assert "plot" in pc.viz.data_vars
        assert not pc.viz.children
        assert pc.viz["plot"].size == 1

    @pytest.mark.parametrize("axis", ["rows", "cols"])
    def test_grid_rows_cols(self, dataset, backend, axis):
        pc = PlotCollection.grid(dataset[["theta", "eta"]], backend=backend, **{axis: ["chain"]})
        assert "plot" in pc.viz.data_vars
        assert not pc.viz.children
        assert "chain" in pc.viz["plot"].dims
        assert pc.viz["plot"].sizes["chain"] == 3
        assert "hierarchy" not in pc.viz["plot"].dims
        assert "group" not in pc.viz["plot"].dims
        assert pc.viz["row_index" if axis == "cols" else "col_index"].max() == 0
        assert pc.viz["col_index" if axis == "cols" else "row_index"].max() == 2

    def test_grid_variable(self, dataset, backend):
        pc = PlotCollection.grid(
            dataset[["theta", "eta"]], backend=backend, cols=["hierarchy"], rows=["__variable__"]
        )
        assert "plot" not in pc.viz.data_vars
        assert "/plot" in pc.viz.groups
        assert all(var_name in pc.viz["plot"].data_vars for var_name in ("theta", "eta"))


class TestAutoFigsize:
    """Tests automatic figsize scaling in PlotCollection.wrap and .grid."""

    @pytest.mark.parametrize(
        "method,kwargs,expected_shape",
        [
            ("wrap", {"cols": ["hierarchy"], "col_wrap": 4}, (2, 4)),
            ("wrap", {"cols": ["hierarchy"], "col_wrap": None}, (3, 3)),
            ("grid", {"rows": ["hierarchy"], "cols": ["chain"]}, (7, 3)),
        ],
    )
    def test_auto_scale_figsize(self, dataset, method, kwargs, expected_shape):
        import matplotlib.pyplot as plt

        from arviz_plots.backend.matplotlib import scale_fig_size

        try:
            pc = getattr(PlotCollection, method)(
                dataset[["theta", "eta"]], backend="matplotlib", **kwargs
            )
            fig = pc.viz["figure"].item()
            n_rows, n_cols = expected_shape
            expected_dots = scale_fig_size(None, rows=n_rows, cols=n_cols, figsize_units="inches")
            assert np.allclose(fig.get_size_inches(), np.asarray(expected_dots) / fig.dpi)
        finally:
            plt.close("all")

    @pytest.mark.parametrize(
        "method,kwargs",
        [("wrap", {"cols": ["hierarchy"]}), ("grid", {"cols": ["chain"]})],
    )
    def test_explicit_figsize_preserved(self, dataset, method, kwargs):
        import matplotlib.pyplot as plt

        figure_kwargs = {"figsize": (6, 3)}
        try:
            pc = getattr(PlotCollection, method)(
                dataset[["theta", "eta"]],
                backend="matplotlib",
                figure_kwargs=figure_kwargs,
                **kwargs,
            )
            fig = pc.viz["figure"].item()
            assert np.allclose(fig.get_size_inches(), (6, 3))
            assert figure_kwargs == {"figsize": (6, 3)}
        finally:
            plt.close("all")


class TestProvidedTargets:
    """Tests binding PlotCollection facets to preexisting plot objects."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_grid_axes(self, dataset):
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 3)
        pc = PlotCollection.grid(dataset[["theta"]], cols=["chain"], axes=axs)
        assert pc.backend == "matplotlib"
        assert pc.viz["figure"].item() is fig
        assert all(
            plot is ax for plot, ax in zip(pc.viz["plot"].values.ravel(), axs.ravel(), strict=True)
        )

    def test_wrap_axes_single(self, dataset):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        pc = PlotCollection.wrap(dataset[["mu"]], cols=["__variable__"], axes=ax)
        assert pc.viz["figure"].item() is fig
        assert pc.viz["plot"]["mu"].item() is ax
        assert pc.viz["row_index"]["mu"].item() == 0
        assert pc.viz["col_index"]["mu"].item() == 0

    def test_axes_too_few(self, dataset):
        import matplotlib.pyplot as plt

        _, axs = plt.subplots(1, 2)
        with pytest.raises(ValueError, match="plots are required"):
            PlotCollection.grid(dataset[["theta"]], cols=["chain"], axes=axs)

    def test_axes_as_list(self, dataset):
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 3)
        pc = PlotCollection.grid(dataset[["theta"]], cols=["chain"], axes=list(axs))
        assert pc.viz["figure"].item() is fig
        assert all(
            plot is ax for plot, ax in zip(pc.viz["plot"].values.ravel(), axs.ravel(), strict=True)
        )

    @pytest.mark.parametrize("backend", ["bokeh", "plotly"])
    def test_axes_not_supported(self, dataset, backend):
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
        with pytest.raises(NotImplementedError, match="only supported for the matplotlib"):
            PlotCollection.wrap(dataset[["mu"]], cols=["__variable__"], axes=[ax], backend=backend)


def test_wrap_missing_dim(dataset):
    with pytest.raises(ValueError, match="missing"):
        PlotCollection.wrap(dataset, cols=["hierarchy"])


def test_grid_repeated_dim(dataset):
    with pytest.raises(ValueError, match="same dimension"):
        PlotCollection.grid(dataset[["theta", "eta"]], cols=["hierarchy"], rows=["hierarchy"])


class TestAesthetics:
    def test_no_aes(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        aes_dt = pc.aes
        assert isinstance(aes_dt, DataTree)
        assert not aes_dt

    def test_single_1d_aes_neutral(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        colors = np.arange(8)
        aes_dt = pc.generate_aes_dt(aes={"color": ["hierarchy"]}, color=colors)
        assert "/color" in aes_dt.groups
        assert "mapping" in aes_dt["color"].data_vars
        assert "neutral_element" in aes_dt["color"].data_vars
        assert aes_dt["color"]["neutral_element"].item() == 0
        assert aes_dt["color"]["mapping"].size == 7
        assert all(aes_dt["color"]["mapping"].to_numpy() == colors[1:])

    def test_single_1d_aes_no_neutral(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        colors = np.arange(3)
        aes_dt = pc.generate_aes_dt(aes={"color": ["chain"]}, color=colors)
        assert "/color" in aes_dt.groups
        assert "mapping" in aes_dt["color"].data_vars
        assert "neutral_element" not in aes_dt["color"].data_vars
        assert aes_dt["color"]["mapping"].size == 3
        assert all(aes_dt["color"]["mapping"].to_numpy() == colors)

    def test_single_1d_aes_cycle(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        aes_dt = pc.generate_aes_dt(aes={"color": ["hierarchy"]}, color=list(range(3)))
        color_cycle = np.array([1, 2, 1, 2, 1, 2, 1])
        assert "/color" in aes_dt.groups
        assert "mapping" in aes_dt["color"].data_vars
        assert "neutral_element" in aes_dt["color"].data_vars
        assert aes_dt["color"]["neutral_element"].item() == 0
        assert aes_dt["color"]["mapping"].size == 7
        assert all(aes_dt["color"]["mapping"].to_numpy() == color_cycle)

    def test_single_1d_aes_neutral_element_in_cycle(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        aes_dt = pc.generate_aes_dt(aes={"color": ["hierarchy"]}, color=[0, 0, 1, 2])
        color_cycle = np.array([0, 1, 2, 0, 1, 2, 0])
        assert "/color" in aes_dt.groups
        assert "mapping" in aes_dt["color"].data_vars
        assert "neutral_element" in aes_dt["color"].data_vars
        assert aes_dt["color"]["neutral_element"].item() == 0
        assert aes_dt["color"]["mapping"].size == 7
        assert all(aes_dt["color"]["mapping"].to_numpy() == color_cycle)

    def test_single_1d_aes_variable(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        aes_dt = pc.generate_aes_dt(aes={"color": ["__variable__"]}, color=list(range(3)))
        assert "/color" in aes_dt.groups
        assert all(var_name in aes_dt["color"].data_vars for var_name in ("mu", "theta", "eta"))
        assert all(aes_dt["color"][var_name].size == 1 for var_name in ("mu", "theta", "eta"))
        assert aes_dt["color"]["mu"].item() == 0
        assert aes_dt["color"]["theta"].item() == 1
        assert aes_dt["color"]["eta"].item() == 2

    def test_multiple_1d_aes(self, dataset):
        aes_list = ("color", "linestyle", "y")
        pc = PlotCollection(dataset, DataTree())
        aes_dt = pc.generate_aes_dt(
            aes={
                "color": ["hierarchy"],
                "linestyle": ["group"],
                "y": ["__variable__", "hierarchy"],
            },
            color=[f"C{i}" for i in range(7)],
            y=np.arange(1 + 7 + 7),
            linestyle=["-", "-.", ":", "--"],
        )
        assert all(f"/{aes}" in aes_dt.groups for aes in aes_list)
        assert all(var_name in aes_dt["y"].data_vars for var_name in ("mu", "theta", "eta"))
        assert aes_dt["color"]["mapping"].size == 7
        assert aes_dt["color"]["neutral_element"].size == 1
        assert aes_dt["y"]["mu"] == 0
        assert aes_dt["y"]["theta"].size == 7
        assert aes_dt["y"]["theta"].min() == 1
        assert aes_dt["y"]["theta"].max() == 7
        assert aes_dt["y"]["eta"].size == 7
        assert aes_dt["y"]["eta"].min() == 8
        assert aes_dt["y"]["eta"].max() == 14
        assert aes_dt["linestyle"]["mapping"].size == 4
        assert aes_dt["linestyle"]["neutral_element"].size == 1

    def test_single_2d_aes(self, dataset):
        pc = PlotCollection(
            dataset,
            DataTree(),
            aes={"color": ["group", "hierarchy"]},
            color=np.arange(7 * 4 + 1),
        )
        aes_dt = pc.aes
        assert "/color" in aes_dt.groups
        assert "mapping" in aes_dt["color"]
        assert "neutral_element" in aes_dt["color"]
        assert aes_dt["color"]["neutral_element"].size == 1
        assert aes_dt["color"]["mapping"].dims == ("group", "hierarchy")
        assert aes_dt["color"]["mapping"].sizes["group"] == 4
        assert aes_dt["color"]["mapping"].sizes["hierarchy"] == 7
        assert aes_dt["color"]["mapping"].min() == 1

    def test_single_3d_aes(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        aes_dt = pc.generate_aes_dt(
            aes={"color": ["group", "chain", "hierarchy"]},
            color=np.arange(7 * 4 * 3 + 1),
        )
        assert "/color" in aes_dt.groups
        assert "mapping" in aes_dt["color"]
        assert "neutral_element" in aes_dt["color"]
        assert aes_dt["color"]["mapping"].dims == ("group", "chain", "hierarchy")
        assert aes_dt["color"]["mapping"].sizes["group"] == 4
        assert aes_dt["color"]["mapping"].sizes["chain"] == 3
        assert aes_dt["color"]["mapping"].sizes["hierarchy"] == 7
        assert aes_dt["color"]["mapping"].min() == 1

    def test_multiple_aes_mix(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        aes_dt = pc.generate_aes_dt(
            aes={
                "color": ["group", "chain", "hierarchy"],
                "linestyle": ["chain", "hierarchy"],
                "y": False,
            },
            color=np.arange(7 * 4 * 3 + 1),
            linestyle=["-", "--", ":"],
        )
        assert "/y" not in aes_dt.groups
        assert all(f"/{aes}" in aes_dt.groups for aes in ("color", "linestyle"))
        assert all("mapping" in aes_dt[aes].data_vars for aes in ("color", "linestyle"))
        assert all("neutral_element" in aes_dt[aes].data_vars for aes in ("color", "linestyle"))
        assert aes_dt["color"]["mapping"].dims == ("group", "chain", "hierarchy")
        assert aes_dt["linestyle"]["mapping"].dims == ("chain", "hierarchy")

    def test_aes_variable_all_dims(self, dataset):
        pc = PlotCollection(dataset, DataTree())
        aes_dt = pc.generate_aes_dt(
            aes={"y": ["__variable__", "chain", "group", "hierarchy"]},
            y=np.arange(3 + 3 * 7 + 3 * 7 * 4),
        )
        assert "/y" in aes_dt.groups
        assert all(var_name in aes_dt["y"].data_vars for var_name in ("mu", "theta", "eta"))
        assert aes_dt["y"]["mu"].dims == ("chain",)
        assert aes_dt["y"]["mu"].min() == 0
        assert aes_dt["y"]["mu"].max() == 2
        assert aes_dt["y"]["theta"].dims == ("chain", "hierarchy")
        assert aes_dt["y"]["theta"].min() == 3
        assert aes_dt["y"]["theta"].max() == (3 + 3 * 7 - 1)
        assert aes_dt["y"]["eta"].dims == ("chain", "group", "hierarchy")
        assert aes_dt["y"]["eta"].min() == (3 + 3 * 7)
        assert aes_dt["y"]["eta"].max() == (3 + 3 * 7 + 3 * 7 * 4 - 1)


class TestSaveFigures:
    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param("matplotlib", id="matplotlib"),
            # See https://github.com/plotly/Kaleido/issues/194
            pytest.param(
                "plotly",
                marks=pytest.mark.skip(reason="plotly savefig is not working with pytest"),
                id="plotly",
            ),
            pytest.param("bokeh", id="bokeh"),
            pytest.param("none", id="none"),
        ],
    )
    def test_save_figures(self, dataset, backend, tmp_path):
        pc = PlotCollection.grid(dataset, backend=backend)
        if backend == "bokeh":
            ext = "html"
        else:
            ext = "png"
        file_path = tmp_path / f"test_savefig_{backend}.{ext}"

        if backend == "none":
            with pytest.raises(TypeError):
                pc.savefig(file_path)
        else:
            pc.savefig(file_path)
            assert file_path.exists()
            assert file_path.stat().st_size > 0


def map_auxiliar(da, target, da_list=None, target_list=None, kwarg_list=None, **kwargs):
    if da_list is not None:
        da_list.append(da)
    if target_list is not None:
        target_list.append(target)
    if kwarg_list is not None:
        kwarg_list.append(kwargs)
    try:
        return da.mean()
    except (TypeError, ValueError):
        return "non-numerical-da"


def generate_plot_collection1(data):
    viz_dt = DataTree.from_dict(
        {
            "/": Dataset({"figure": "figure"}),
            "plot": Dataset({"mu": "mu_plot", "theta": "theta_plot", "eta": "eta_plot"}),
        }
    )
    theta_color = [f"theta_C{i}" for i in range(7)]
    eta_color = [f"eta_C{i}" for i in range(7)]
    aes_dt = DataTree.from_dict(
        {
            "color": Dataset(
                {
                    "mu": "mu_C0",
                    "theta": (("hierarchy",), theta_color),
                    "eta": (("hierarchy",), eta_color),
                }
            )
        }
    )
    return PlotCollection(data, viz_dt=viz_dt, aes_dt=aes_dt, backend="backend")


def generate_plot_collection2():
    centered = load_arviz_data("centered_eight")
    non_centered = load_arviz_data("non_centered_eight")
    data = {"centered": centered.posterior.dataset, "non_centered": non_centered.posterior.dataset}
    coords = {"model": list(data), "school": centered.posterior.school}
    data = concat(data.values(), dim="model").assign_coords(coords)
    theta_plot = [f"theta_plot{i}" for i in range(8)]
    theta_t_plot = [f"theta_t_plot{i}" for i in range(8)]
    viz_dt = DataTree.from_dict(
        {
            "/": Dataset({"figure": "figure"}),
            "plot": Dataset(
                {
                    "mu": "mu_plot",
                    "tau": "tau_plot",
                    "theta": (("school",), theta_plot),
                    "theta_t": (("school",), theta_t_plot),
                },
                coords=coords,
            ),
        }
    )
    theta_color = [f"theta_C{i}" for i in range(8)]
    theta_t_color = [f"theta_t_C{i}" for i in range(8)]
    aes_dt = DataTree.from_dict(
        {
            "y": Dataset({"mapping": (("model",), [0, 1])}, coords=coords),
            "color": Dataset(
                {
                    "mu": "mu_C0",
                    "tau": "tau_C0",
                    "theta": (("school",), theta_color),
                    "theta_t": (("school",), theta_t_color),
                },
                coords=coords,
            ),
        }
    )
    return PlotCollection(data, viz_dt=viz_dt, aes_dt=aes_dt, backend="backend")


def test_aes_dataset_manipulation(dataset):
    pc = generate_plot_collection1(dataset)
    color_ds = pc.get_aes_as_dataset("color")
    assert isinstance(color_ds, Dataset)
    assert list(color_ds.data_vars) == ["mu", "theta", "eta"]
    color_ds["mu"] = "C0"
    color_ds["theta"] = "C1"
    color_ds["eta"] = full_like(color_ds["eta"], "C2")
    pc.update_aes_from_dataset("color", color_ds)
    aes_dt = pc.aes
    assert isinstance(aes_dt, DataTree)
    assert "/color" in aes_dt.groups
    assert all(var_name in aes_dt["color"].data_vars for var_name in ("mu", "theta", "eta"))
    assert aes_dt["color"]["mu"].item() == "C0"
    assert "hierarchy" not in aes_dt["color"]["theta"].dims
    assert aes_dt["color"]["theta"].item() == "C1"
    assert "hierarchy" in aes_dt["color"]["eta"].dims
    assert np.all(aes_dt["color"]["eta"] == "C2")


class TestMap:
    def test_map(self, dataset):
        pc = generate_plot_collection1(dataset)
        assert "color" in pc.aes_set
        theta_color = list(pc.aes["color"]["theta"].values)
        eta_color = list(pc.aes["color"]["eta"].values)
        da_list = []
        target_list = []
        kwarg_list = []
        pc.map(
            map_auxiliar,
            "mean",
            da_list=da_list,
            target_list=target_list,
            kwarg_list=kwarg_list,
        )
        assert all(len(aux_list) == 15 for aux_list in (da_list, target_list, kwarg_list))
        assert target_list == ["mu_plot"] + ["theta_plot"] * 7 + ["eta_plot"] * 7
        assert all("color" in kwargs for kwargs in kwarg_list)
        assert [kwargs["color"] for kwargs in kwarg_list] == ["mu_C0"] + theta_color + eta_color
        assert all("chain" in da.dims for da in da_list)
        assert "group" in da_list[-1].dims
        assert all(var_name in pc.viz["mean"].data_vars for var_name in dataset.data_vars)
        assert pc.viz["mean"]["mu"].dims == ()
        assert pc.viz["mean"]["theta"].dims == ("hierarchy",)
        assert pc.viz["mean"]["eta"].dims == ("hierarchy",)

    def test_map_ignore_aes(self, dataset):
        pc = generate_plot_collection1(dataset)
        assert "color" in pc.aes_set
        da_list = []
        target_list = []
        kwarg_list = []
        pc.map(
            map_auxiliar,
            "mean",
            ignore_aes={"color"},
            da_list=da_list,
            target_list=target_list,
            kwarg_list=kwarg_list,
        )
        assert all(len(aux_list) == 3 for aux_list in (da_list, target_list, kwarg_list))
        assert target_list == ["mu_plot", "theta_plot", "eta_plot"]
        assert all("color" not in kwargs for kwargs in kwarg_list)
        assert da_list[0].dims == ("chain", "draw")
        assert da_list[1].dims == ("chain", "draw", "hierarchy")
        assert da_list[2].dims == ("chain", "draw", "group", "hierarchy")
        assert all(var_name in pc.viz["mean"].data_vars for var_name in dataset.data_vars)
        assert all(pc.viz["mean"][var_name].size == 1 for var_name in dataset.data_vars)

    def test_map_updates_stored_artist(self, dataset):
        pc = generate_plot_collection1(dataset)
        pc.map(map_auxiliar, "mean")
        first = pc.get_viz("mean", "mu")
        pc.map(map_auxiliar, "mean", data=dataset * 2)
        assert pc.get_viz("mean", "mu") == first * 2

    def test_get_viz_after_viz_modification(self, dataset):
        pc = generate_plot_collection1(dataset)
        pc.map(map_auxiliar, "mean")
        means = pc.viz["mean"]
        assert pc.get_viz("mean", "theta", hierarchy=0) != "new"
        means["theta"] = means["theta"].copy(data=np.full(7, "new", dtype=object))
        assert pc.get_viz("mean", "theta", hierarchy=0) == "new"

    def test_map_after_aes_modification(self, dataset):
        pc = generate_plot_collection1(dataset)
        colors = pc.aes["color"]
        pc.map(lambda da, target, color: color, "before")
        assert pc.get_aes_kwargs(["color"], "theta", {"hierarchy": 0}) == {"color": "theta_C0"}

        colors["theta"] = colors["theta"].copy(data=[f"new_C{i}" for i in range(7)])
        assert pc.get_aes_kwargs(["color"], "theta", {"hierarchy": 0}) == {"color": "new_C0"}
        pc.map(lambda da, target, color: color, "after")
        assert pc.get_viz("before", "theta", hierarchy=0) == "theta_C0"
        assert pc.get_viz("after", "theta", hierarchy=0) == "new_C0"

    def test_map_subset_nostore(self, dataset):
        pc = generate_plot_collection1(dataset)
        da_list = []
        target_list = []
        kwarg_list = []
        pc.map(
            map_auxiliar,
            "mean",
            da_list=da_list,
            target_list=target_list,
            kwarg_list=kwarg_list,
            subset_info=True,
            store_artist=False,
        )
        assert all(len(aux_list) == 15 for aux_list in (da_list, target_list, kwarg_list))
        assert all(
            all(key in kwargs for key in ("var_name", "sel", "isel")) for kwargs in kwarg_list
        )
        assert "/mean" not in pc.viz.groups

    def test_map_nan(self):
        pc = generate_plot_collection2()
        da_list = []
        target_list = []
        kwarg_list = []
        pc.map(
            map_auxiliar,
            "mean",
            da_list=da_list,
            target_list=target_list,
            kwarg_list=kwarg_list,
        )
        assert all(len(aux_list) == 28 for aux_list in (da_list, target_list, kwarg_list))
        theta_t_line = pc.viz["mean"]["theta_t"]
        assert "model" in theta_t_line.dims
        assert "school" in theta_t_line.dims
        assert all(value is None for value in theta_t_line.sel(model="centered").values.flatten())

    def test_map_xarray_kwargs(self, dataset):
        pc = generate_plot_collection1(dataset)
        ds = dataset.copy()
        da_scalar = dataset["mu"].copy()
        da_hierarchy = dataset["eta"].copy()
        assert "color" in pc.aes_set
        da_list = []
        target_list = []
        kwarg_list = []
        pc.map(
            map_auxiliar,
            "mean",
            da_list=da_list,
            target_list=target_list,
            kwarg_list=kwarg_list,
            ds=ds,
            da_scalar=da_scalar,
            da_hierarchy=da_hierarchy,
        )
        assert all(len(aux_list) == 15 for aux_list in (da_list, target_list, kwarg_list))
        assert all(
            all(key in kwargs for key in ("da_scalar", "da_hierarchy", "ds"))
            for kwargs in kwarg_list
        )
        xrt.assert_equal(kwarg_list[0]["ds"], ds["mu"])
        xrt.assert_equal(kwarg_list[-1]["ds"], ds["eta"].isel(hierarchy=-1))
        for kwargs in kwarg_list:
            xrt.assert_equal(kwargs["da_scalar"], da_scalar)
            assert isinstance(kwargs["ds"], DataArray)
            assert "school" not in kwargs["ds"].dims
            assert "school" not in kwargs["da_hierarchy"].dims


class TestFacetMap:
    def test_returns_self(self, dataset):
        """`facet_map` documents returning self to allow method chaining."""
        pc = PlotCollection.wrap(dataset, cols=["__variable__"], backend="none")
        assert pc.facet_map("set_xlim", limits=(-10, 10)) is pc

    def test_string_function(self, dataset):
        pc = PlotCollection.wrap(dataset, cols=["__variable__"], backend="none")
        pc.facet_map("set_xlim", limits=(-10, 10))
        assert "set_xlim" in pc.viz.children

    @pytest.mark.parametrize("var_name", ("mu", "theta", "eta", ["mu", "theta"]))
    def test_var_names(self, dataset, var_name):
        pc = generate_plot_collection1(dataset)
        target_list = []
        kwarg_list = []
        pc.facet_map(
            map_auxiliar,
            var_names=var_name,
            target_list=target_list,
            kwarg_list=kwarg_list,
        )
        if isinstance(var_name, str):
            var_name = [var_name]
        assert target_list == [f"{var}_plot" for var in var_name]
        assert kwarg_list == [{} for _ in var_name]

    def test_coords(self):
        pc = generate_plot_collection2()
        target_list = []
        kwarg_list = []
        pc.facet_map(
            map_auxiliar,
            target_list=target_list,
            kwarg_list=kwarg_list,
            coords={"school": ["Choate", "Deerfield"]},
        )
        expected_targets = [
            "mu_plot",
            "tau_plot",
            "theta_plot0",
            "theta_plot1",
            "theta_t_plot0",
            "theta_t_plot1",
        ]
        assert target_list == expected_targets
        assert kwarg_list == [{}] * 6

    def test_aes(self):
        pc = generate_plot_collection2()
        target_list = []
        kwarg_list = []
        pc.facet_map(
            map_auxiliar,
            target_list=target_list,
            kwarg_list=kwarg_list,
            var_names=["theta", "theta_t"],
            ignore_aes={"y"},
        )
        expected_targets = [f"{var}_plot{i}" for var in ("theta", "theta_t") for i in range(8)]
        assert target_list == expected_targets
        expected_kwargs = [
            {"color": f"{var}_C{i}"} for var in ("theta", "theta_t") for i in range(8)
        ]
        assert kwarg_list == expected_kwargs

    def test_only_dim_faceting(self, dataset):
        pc = PlotCollection.wrap(dataset[["theta", "eta"]], cols=["hierarchy"], backend="none")
        target_list = []
        pc.facet_map(
            map_auxiliar,
            target_list=target_list,
        )
        # .map with ignore_aes="all" would call the function 14 times because
        # of the two variables in the input data
        assert len(target_list) == 7

    def test_invalid_function(self):
        pc = generate_plot_collection1(dataset)
        with pytest.raises(ValueError, match="not found in visuals module"):
            pc.facet_map("this_doesnt_exist")


class TestAddTitle:
    """Test PlotCollection.add_title() method."""

    def test_add_title_stores_in_viz(self, dataset):
        """Test that add_title stores the title in viz DataTree."""
        pc = PlotCollection.grid(
            dataset,
            cols=["__variable__"],
            backend="none",
        )
        pc.add_title("Test Title")
        assert "figure_title" in pc.viz.data_vars

    def test_add_title_without_figure_raises(self, dataset):
        """Test that add_title raises ValueError when no figure exists."""
        pc = PlotCollection(dataset, DataTree(), backend="none")
        with pytest.raises(ValueError, match="No figure found"):
            pc.add_title("Test Title")
