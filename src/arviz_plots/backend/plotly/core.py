# pylint: disable=too-many-lines
"""Plotly interface layer.

Notes
-----
:term:`visuals` are returned, but it seems modifying them won't modify the figure.
"""

import inspect
import math
import re
import warnings

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from webcolors import hex_to_rgb, name_to_hex, name_to_rgb

from arviz_plots.backend.alias_utils import create_aesthetic_handlers
from arviz_plots.backend.none import get_default_aes as get_agnostic_default_aes
from arviz_plots.backend.utils import color_limits, interpolate_segments, step_vertices


class UnsetDefault:
    """Specific class to indicate an aesthetic hasn't been set."""


unset = UnsetDefault()
pat = re.compile(r"^(row|col)\s?:")


def is_shared_x(fig):
    """Check if all x-axes are shared in the given figure."""
    x_axes = [fig.layout[key] for key in fig.layout if key.startswith("xaxis")]

    if len(x_axes) <= 1:
        return True

    master_axis = None
    for axis in x_axes:
        if hasattr(axis, "matches"):
            if master_axis is None:
                master_axis = axis.matches
            elif axis.matches is not None and axis.matches != master_axis:
                return False
        else:
            if master_axis is not None and f"xaxis{axis.anchor[1:]}" != master_axis:
                return False
    if master_axis is None:
        return False
    return True


def apply_square_root_scale(plotly_plot, axis):
    """Apply a square root scale to the x or y axis of a PlotlyPlot."""
    figure = plotly_plot.figure
    row = plotly_plot.row
    col = plotly_plot.col

    transformed_all = []
    original_all = []

    for trace in figure.select_traces(row=row, col=col):
        if hasattr(trace, axis) and getattr(trace, axis) is not None:
            data = np.array(getattr(trace, axis), dtype=float)
            data = np.maximum(data, 0.0)
            transformed = np.sqrt(data)
            trace.customdata = data.tolist()
            setattr(trace, axis, transformed.tolist())
            if axis == "y":
                trace.hovertemplate = "x: %{x:.2~g}<br>y: %{customdata:.2~g}<extra></extra>"
            else:
                trace.hovertemplate = "x: %{customdata:.2~g}<br>y: %{y:.2~g}<extra></extra>"
            transformed_all.extend(transformed)
            original_all.extend(data)

    if not transformed_all:
        return

    min_val = min(transformed_all)
    max_val = max(transformed_all)

    # Compute ticks in original space, then sqrt-transform
    orig_min = min(original_all)
    orig_max = max(original_all)
    num_ticks = min(5, math.ceil((orig_max - orig_min) / 2))
    step_size = math.ceil((orig_max - orig_min) / num_ticks)
    start_tick = math.ceil(orig_min)
    end_tick = step_size * num_ticks
    tickvals_transformed = [i**0.5 for i in range(start_tick, end_tick + 1, step_size)]

    if not tickvals_transformed:
        tickvals_transformed = [min_val, max_val]

    ticktext_original = [f"{round(tv**2)}" for tv in tickvals_transformed]

    axis_kwargs = {
        "tickvals": tickvals_transformed,
        "ticktext": ticktext_original,
        "range": [min_val, max_val + 0.5],
    }
    if axis == "y":
        plotly_plot.update_yaxes(**axis_kwargs)
    else:
        plotly_plot.update_xaxes(**axis_kwargs)


def str_to_plotly_html(string):
    """Convert input string to html subset used by plotly."""
    return string.replace("\n", "<br>")


def combine_color_alpha(color, alpha=1):
    """Combine a color and alpha value into the equivalent rgba."""
    if color is unset or alpha is unset:
        return color
    if isinstance(color, str):
        if color.startswith("rgba("):
            warnings.warn("Found rgba color, value for `alpha` is ignored.")
            return color
        if color.startswith("#"):
            color = hex_to_rgb(color)
        elif color.startswith("rgb("):
            color = color.strip("rgb()").split(",")
        else:
            color = name_to_rgb(color)
    if len(color) != 3:
        raise ValueError("Invalid color")
    return f"rgba({color[0]}, {color[1]}, {color[2]}, {alpha:.3f})"


def get_background_color():
    """Get the background color of the current plotly template."""
    try:
        bg_color = pio.templates[pio.templates.default].layout.paper_bgcolor
        hex_code = name_to_hex(bg_color)
        return hex_code
    except ValueError:
        return "#ffffff"


# generation of default values for aesthetics
def get_default_aes(aes_key, n, kwargs=None):
    """Generate `n` *plotly valid* default values for a given aesthetics keyword."""
    if kwargs is None:
        kwargs = {}
    if aes_key not in kwargs:
        if "color" in aes_key:
            # fmt: off
            vals = [
                '#3f90da', '#ffa90e', '#bd1f01', '#94a4a2', '#832db6',
                '#a96b59', '#e76300', '#b9ac70', '#717581', '#92dadd'
            ]
            # fmt: on
            template_colors = pio.templates[pio.templates.default].layout.colorway
            vals = vals if template_colors is None else template_colors
        elif aes_key in {"linestyle", "dash"}:
            vals = ["solid", "dash", "dot", "dashdot"]
        elif aes_key in {"marker", "style"}:
            # plotly does not have "dot" using "circle-open" instead
            vals = ["circle", "cross", "triangle-up", "x", "diamond", "square", "circle-open"]
        else:
            return get_agnostic_default_aes(aes_key, n, {})
        return get_agnostic_default_aes(aes_key, n, {aes_key: vals})
    return get_agnostic_default_aes(aes_key, n, kwargs)


# Create aesthetic alias handling functions using the factory
expand_aesthetic_aliases = create_aesthetic_handlers(get_default_aes, get_background_color)


def scale_fig_size(figsize, rows=1, cols=1, figsize_units=None):
    """Scale figure properties according to figsize, rows and cols.

    Parameters
    ----------
    figsize : (float, float) or None
        Size of figure in `figsize_units`
    rows : int
        Number of rows
    cols : int
        Number of columns
    figsize_units : {"inches", "dots"}
        Ignored if `figsize` is ``None``

    Returns
    -------
    figsize : (float, float) or None
        Size of figure in dots
    labelsize : float
        fontsize for labels
    linewidth : float
        linewidth
    """
    if figsize_units is None:
        figsize_units = "dots"
    if figsize is None:
        width = cols * (400 if cols < 4 else 250)
        height = 100 * (rows + 1) ** 1.1
        figsize_units = "dots"
    else:
        width, height = figsize
    if figsize_units == "inches":
        warnings.warn(
            f"Assuming dpi=100. Use figsize_units='dots' and figsize={figsize} "
            "to stop seeing this warning"
        )
        width *= 100
        height *= 100
    elif figsize_units != "dots":
        raise ValueError(f"figsize_units must be 'dots' or 'inches', but got {figsize_units}")

    return (float(width), float(height))


def get_figsize(plot_collection):
    """Get the size of the :term:`figure` element and its units."""
    figure = plot_collection.viz["figure"].item()
    if figure is None:
        figure = plot_collection.viz["plot"].item()
    height = figure.layout.height
    width = figure.layout.width
    return (800 if width is None else width, 800 if height is None else height), "dots"


def remove_row_col_from_doc(docstring):
    """Remove the row and col parameters and their description from a docstring."""
    doc_lines = docstring.split("\n")
    for doc_line in doc_lines:
        if doc_line:
            first_line = doc_line
            break
    idx = np.argmin([c == " " for c in first_line])
    doc_lines = [line[idx:] for line in doc_lines]
    in_row_col = False
    new_lines = []
    for doc_line in doc_lines:
        if in_row_col:
            if doc_line.startswith(" "):
                continue
            in_row_col = False
        if pat.match(doc_line):
            in_row_col = True
            continue
        new_lines.append(doc_line)
    return "\n".join(new_lines)


class PlotlyPlot:
    """Custom class to represent a :term:`plot` in Plotly.

    Plotly supports :term:`faceting` but it doesn't have any object that represents
    a :term:`plot`, instead, plotting happens only though the Plotly figure
    (which represents the :term:`figure`) indicating the row and column indexes
    in case plotting should happen to a single :term:`plot`.

    This class is initialized with the plotly figure and the row and col indexes,
    then it exposes all methods of the plotly figure object with the row and col
    arguments already set.
    """

    def __init__(self, figure, row, col):
        self.row = row
        self.col = col
        self.figure = figure

    def __getattr__(self, name):
        """Expose all methods of the plotly figure with row and col arguments set."""
        if hasattr(self.figure, name):
            original_attr = getattr(self.figure, name)
            if not callable(original_attr):
                return original_attr
            fun_params = inspect.signature(original_attr).parameters
            if ("row" not in fun_params) or ("col" not in fun_params):
                return original_attr

            def aux_fun(*args, **kwargs):
                return original_attr(*args, **kwargs, row=self.row, col=self.col)

            aux_fun.__doc__ = remove_row_col_from_doc(original_attr.__doc__)
            return aux_fun
        raise AttributeError(f"Attribute {name} not available")


# object creation and i/o
def show(figure):
    """Show the provided plotly layout."""
    figure.show()


def savefig(figure, path, **kwargs):
    """Save the figure to a file.

    Parameters
    ----------
    figure : `~plotly.graph_objects.Figure`
        Plotly figure to save.
    path : pathlib.Path
        Path to save the figure to.
    **kwargs: dict, optional
        Additional arguments passed to `plotly.io.write_image` or
        `plotly.io.write_html` depending on the file extension.
    """
    if path.suffix == ".html":
        figure.write_html(path, **kwargs)
    else:
        figure.write_image(path, **kwargs)


@expand_aesthetic_aliases
def set_figure_title(figure, string, *, color=unset, size=unset, **artist_kws):
    """Set a title for the entire figure.

    Parameters
    ----------
    figure : `~plotly.graph_objects.Figure`
        The figure to add the title to.
    string : str
        The title text.
    color : optional
        Color of the title text.
    size : optional
        Font size of the title.
    **artist_kws : dict, optional
        Additional keyword arguments passed to :meth:`~plotly.graph_objects.Figure.update_layout`.

    Returns
    -------
    `~plotly.graph_objects.Figure`
        The figure object (unchanged).
    plotly title object
        The title layout object from the figure.
    """
    title_kwargs = _filter_kwargs(
        {"font_color": color, "font_size": size, "text": string},
        {"x": 0.5, "xanchor": "center"} | artist_kws,
    )
    figure.update_layout(title=title_kwargs)
    return figure, figure.layout.title


def create_plotting_grid(
    number,  # pylint: disable=unused-argument
    rows=1,
    cols=1,
    *,
    figsize=None,
    figsize_units="inches",
    squeeze=True,
    sharex=False,
    sharey=False,
    polar=False,
    width_ratios=None,
    height_ratios=None,
    plot_hspace=None,
    subplot_kws=None,  # pylint: disable=unused-argument
    **kwargs,
):
    """Create a figure with a grid of plotting targets in it.

    Parameters
    ----------
    number : int
        Number of axes required
    rows, cols : int, default 1
        Number of rows and columns.
    figsize : (float, float), optional
        Size of the figure in `figsize_units`. It overwrites the values for "width" and "height"
        in `subplot_kws` if any.
    figsize_units : {"inches", "dots"}, default "inches"
        Units in which `figsize` is given.
    squeeze : bool, default True
    sharex, sharey : bool, default False
    polar : bool or array-like of bool, default False
        Whether to create polar subplots, for all plots or per plot with shape ``(rows, cols)``.
        On these plots ``x`` is the angle in radians and ``y`` the radius.
    width_ratios : list, optional
    height_ratios : list, optional
    plot_hspace : float, optional
    subplot_kws : dict, optional
        Ignored
    **kwargs: dict, optional
        Passed to :func:`~plotly.subplots.make_subplots`

    Returns
    -------
    `~plotly.graph_object.Figure` or None
    `~arviz_plots.backend.plotly.PlotlyPlot` or ndarray of `~arviz_plots.backend.plotly.PlotlyPlot`
    """
    plots = np.empty((rows, cols), dtype=object)
    layout_kwargs = {}  # {"legend": {"visible": False}}

    if figsize is not None:
        if figsize_units == "inches":
            figsize = (figsize[0] * 100, figsize[1] * 100)
            warnings.warn(
                f"Assuming dpi=100. Use figsize_units='dots' and figsize={figsize} "
                "to stop seeing this warning"
            )
        elif figsize_units != "dots":
            raise ValueError(f"figsize_units must be 'dots' or 'inches', but got {figsize_units}")
        layout_kwargs["width"] = figsize[0]
        layout_kwargs["height"] = figsize[1]

    kwargs["figure"] = go.Figure(layout=layout_kwargs)
    share_lookup = {True: "all", "col": "columns", "row": "rows"}
    sharex = share_lookup.get(sharex, sharex)
    sharey = share_lookup.get(sharey, sharey)
    polar = np.broadcast_to(polar, (rows, cols))
    if polar.any():
        kwargs.setdefault(
            "specs",
            [[{"type": "polar" if is_polar else "xy"} for is_polar in row] for row in polar],
        )

    figure = make_subplots(
        rows=int(rows),
        cols=int(cols),
        shared_xaxes=sharex,
        shared_yaxes=sharey,
        start_cell="top-left",
        horizontal_spacing=plot_hspace,
        subplot_titles=[" " for i in range(int(rows) * int(cols))],
        column_widths=width_ratios if width_ratios is None else list(width_ratios),
        row_heights=height_ratios if height_ratios is None else list(height_ratios),
        **kwargs,
    )

    for row in range(rows):
        for col in range(cols):
            plots[row, col] = PlotlyPlot(figure, row + 1, col + 1)

    if squeeze and plots.size == 1:
        return figure, plots[0, 0]
    return figure, plots.squeeze() if squeeze else plots


# helper functions
def _is_polar(target):
    """Whether `target` is a polar subplot."""
    return isinstance(target.figure.get_subplot(target.row, target.col), go.layout.Polar)


def _scatter_trace(x, y, target, **kwargs):
    """Create a scatter trace, a polar one with `x` as angle in radians on polar subplots."""
    if _is_polar(target):
        kwargs.pop("cliponaxis", None)
        return go.Scatterpolar(
            theta=np.atleast_1d(x), r=np.atleast_1d(y), thetaunit="radians", **kwargs
        )
    return go.Scatter(x=np.atleast_1d(x), y=np.atleast_1d(y), **kwargs)


def _filter_kwargs(kwargs, artist_kws):
    """Filter a dictionary to remove all keys whose values are ``unset``."""
    kwargs = {key: value for key, value in kwargs.items() if value is not unset}
    return {**artist_kws, **kwargs}


# "geoms"
@expand_aesthetic_aliases
def hist(
    y,
    l_e,
    r_e,
    target,
    *,
    bottom=0,
    color=unset,
    facecolor=unset,
    edgecolor=unset,
    alpha=unset,
    **artist_kws,
):
    """Interface to Plotly for a histogram plot."""
    artist_kws.setdefault("showlegend", False)
    widths = np.asarray(r_e) - np.asarray(l_e)
    if color is not unset:
        if facecolor is unset:
            facecolor = color
        if edgecolor is unset:
            edgecolor = color

    marker_artist_kws = artist_kws.pop("marker", {}).copy()
    line_kwargs = {"color": edgecolor}
    line_artist_kws = marker_artist_kws.pop("line", {}).copy()
    marker_kwargs = _filter_kwargs({"color": facecolor}, marker_artist_kws)
    marker_kwargs["line"] = _filter_kwargs(line_kwargs, line_artist_kws)
    if _is_polar(target):
        hist_object = go.Barpolar(
            theta=(l_e + r_e) / 2,
            r=y,
            base=bottom,
            width=widths,
            thetaunit="radians",
            marker=marker_kwargs,
            **_filter_kwargs({"opacity": alpha}, artist_kws),
        )
    else:
        hist_object = go.Bar(
            x=(l_e + r_e) / 2,
            y=y,
            base=bottom,
            width=widths,
            marker=marker_kwargs,
            **_filter_kwargs({"opacity": alpha}, artist_kws),
        )

    target.add_trace(hist_object)
    return hist_object


@expand_aesthetic_aliases
def histogram2d(
    x_edges,
    y_edges,
    values,
    target,
    *,
    cmap="viridis",
    alpha=unset,
    vmin=None,
    vmax=None,
    **artist_kws,
):
    """Interface to Plotly for a two-dimensional histogram."""
    artist_kws.setdefault("showscale", False)
    vmin, vmax = color_limits(values, vmin, vmax)
    trace = go.Heatmap(
        x=np.asarray(x_edges),
        y=np.asarray(y_edges),
        z=np.asarray(values).T,
        colorscale=cmap,
        zmin=vmin,
        zmax=vmax,
        **_filter_kwargs({"opacity": alpha}, artist_kws),
    )
    target.add_trace(trace)
    return trace


@expand_aesthetic_aliases
def hexbin(
    x_vertices,
    y_vertices,
    values,
    target,
    *,
    cmap="viridis",
    alpha=unset,
    vmin=None,
    vmax=None,
    **artist_kws,
):
    """Interface to Plotly for a precomputed hexagonal histogram."""
    x_vertices = np.asarray(x_vertices)
    y_vertices = np.asarray(y_vertices)
    values = np.asarray(values)
    artist_kws.setdefault("showlegend", False)
    line_artist_kws = artist_kws.pop("line", {}).copy()
    vmin, vmax = color_limits(values, vmin, vmax)
    color_count = 256
    colors = pc.sample_colorscale(cmap, np.linspace(0, 1, color_count))
    finite = np.isfinite(values)
    color_indices = np.full(values.shape, -1, dtype=int)
    normalized = np.clip((values[finite] - vmin) / (vmax - vmin), 0, 1)
    color_indices[finite] = np.rint(normalized * (color_count - 1)).astype(int)

    traces = []
    for color_index in np.unique(color_indices):
        selected = color_indices == color_index
        selected_x = x_vertices[selected]
        selected_y = y_vertices[selected]
        separators = np.full((selected_x.shape[0], 1), np.nan)
        x = np.concatenate((selected_x, selected_x[:, :1], separators), axis=1).ravel()
        y = np.concatenate((selected_y, selected_y[:, :1], separators), axis=1).ravel()
        color = "rgba(0, 0, 0, 0)" if color_index == -1 else colors[color_index]
        line_kwargs = {"color": color, "width": 1, **line_artist_kws}
        trace = go.Scatter(
            x=x,
            y=y,
            mode="lines",
            fill="toself",
            fillcolor=color,
            line=line_kwargs,
            **_filter_kwargs({"opacity": alpha}, artist_kws),
        )
        target.add_trace(trace)
        traces.append(trace)

    return traces[-1]


@expand_aesthetic_aliases
def line(x, y, target, *, color=unset, alpha=unset, width=unset, linestyle=unset, **artist_kws):
    """Interface to plotly for a line plot."""
    artist_kws.setdefault("showlegend", False)
    line_kwargs = {"color": color, "width": width, "dash": linestyle}
    line_artist_kws = artist_kws.pop("line", {}).copy()
    kwargs = {"opacity": alpha}
    if _is_polar(target):
        x, y = interpolate_segments(x, y)
    line_object = _scatter_trace(
        x,
        y,
        target,
        mode="lines",
        line=_filter_kwargs(line_kwargs, line_artist_kws),
        **_filter_kwargs(kwargs, artist_kws),
    )
    target.add_trace(line_object)
    return line_object


@expand_aesthetic_aliases
def multiple_lines(
    x, y, target, *, color=unset, alpha=unset, width=unset, linestyle=unset, **artist_kws
):
    """Plot multiple lines on a single Plotly target using shared x-values.

    Parameters
    ----------
    x : (N,) array-like
        Shared x-axis values for all lines.
    y : (N, M) array-like
        Each of the `m` columns represents the y-values for one line.
    target : PlotlyPlot
        The target :term:`plot` to draw on.
    color, alpha, width, linestyle : Any, optional
        See {ref}`backend_interface_arguments` for their description
    **artist_kws
        Extra keyword arguments. Passed to :class:`plotly.graph_objects.Scatter`

    Returns
    -------
    plotly.graph_object.Scatter
        Plotly trace representing all lines.

    Notes
    -----
    This function uses a high-performance method by concatenating all line data
    into single `x` and `y` arrays, separated by `np.nan`. This allows
    Plotly to draw all lines in a single trace object.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    if x.ndim != 1:
        raise ValueError("x must be 1-dimensional.")
    if y.ndim != 2:
        raise ValueError("y must be 2-dimensional (n, m).")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"x and y must have same length along axis 0. Got x={x.shape}, y={y.shape}"
        )

    n_lines = y.shape[1]
    x_stitched = np.tile(np.append(x, np.nan), n_lines)
    y_stitched = np.vstack([y, np.full(n_lines, np.nan)]).flatten("F")
    if color is unset:
        color = get_default_aes("color", n_lines)[0]
    final_color = combine_color_alpha(color, alpha)
    line_kwargs = {"color": final_color, "width": width, "dash": linestyle}
    line_artist_kws = artist_kws.pop("line", {}).copy()
    artist_kws.setdefault("showlegend", False)
    line_object = go.Scatter(
        x=x_stitched,
        y=y_stitched,
        mode="lines",
        line=_filter_kwargs(line_kwargs, line_artist_kws),
        **artist_kws,
    )
    target.add_trace(line_object)

    return line_object


@expand_aesthetic_aliases
def scatter(
    x,
    y,
    target,
    *,
    size=unset,
    marker=unset,
    alpha=unset,
    color=unset,
    facecolor=unset,
    edgecolor=unset,
    width=unset,
    **artist_kws,
):
    """Interface to plotly for a scatter plot."""
    artist_kws.setdefault("showlegend", False)
    if color is not unset:
        if facecolor is unset and edgecolor is unset:
            facecolor = color
            edgecolor = color
        elif facecolor is unset:
            facecolor = color
        elif edgecolor is unset:
            edgecolor = color
    marker_artist_kws = artist_kws.pop("marker", {}).copy()
    edgeline_artist_kws = marker_artist_kws.pop("line", {}).copy()
    line_kwargs = _filter_kwargs({"color": edgecolor, "width": width}, edgeline_artist_kws)
    scatter_kwargs = {
        "size": size if size is unset else size**0.5,
        "symbol": marker,
        "opacity": alpha,
        "color": facecolor,
        "line": line_kwargs if line_kwargs else unset,
    }
    if marker == "|":
        scatter_kwargs["symbol"] = "line-ns-open"
    scatter_object = _scatter_trace(
        x,
        y,
        target,
        mode="markers",
        marker=_filter_kwargs(scatter_kwargs, marker_artist_kws),
        **artist_kws,
    )
    target.add_trace(scatter_object)
    return scatter_object


@expand_aesthetic_aliases
def step(
    x,
    y,
    target,
    *,
    color=unset,
    alpha=unset,
    width=unset,
    linestyle=unset,
    step_mode=unset,
    **artist_kws,
):
    """Interface to plotly for a step line.

    On polar plots the line always steps after each point, as for histograms.
    """
    if _is_polar(target):
        x, y = step_vertices(x, y)
        return line(
            x, y, target, color=color, alpha=alpha, width=width, linestyle=linestyle, **artist_kws
        )
    artist_kws.setdefault("showlegend", False)
    line_kwargs = {"color": color, "width": width, "dash": linestyle}
    if step_mode is not unset:
        if step_mode == "before":
            line_kwargs["shape"] = "vh"
        elif step_mode == "after":
            line_kwargs["shape"] = "hv"
        else:
            line_kwargs["shape"] = "hvh"
    line_artist_kws = artist_kws.pop("line", {}).copy()
    kwargs = {"opacity": alpha}
    line_object = go.Scatter(
        x=np.atleast_1d(x),
        y=np.atleast_1d(y),
        mode="lines",
        line=_filter_kwargs(line_kwargs, line_artist_kws),
        **_filter_kwargs(kwargs, artist_kws),
    )
    target.add_trace(line_object)
    return line_object


@expand_aesthetic_aliases
def text(
    x,
    y,
    string,
    target,
    *,
    size=unset,
    alpha=unset,
    color=unset,
    vertical_align="middle",
    horizontal_align="center",
    **artist_kws,
):
    """Interface to plotly for adding text to a plot."""
    artist_kws.setdefault("showlegend", False)
    # plotly inverts the meaning of alignment with respect to matplotlib and bokeh
    vertical_align = {"top": "bottom", "bottom": "top"}.get(vertical_align, vertical_align)
    horizontal_align = {"right": "left", "left": "right"}.get(horizontal_align, horizontal_align)

    textfont_artist_kws = artist_kws.pop("textfont", {}).copy()
    text_kwargs = {"color": color, "size": size}
    kwargs = {"opacity": alpha}
    text_object = _scatter_trace(
        x,
        y,
        target,
        text=np.vectorize(str_to_plotly_html)(np.atleast_1d(string)),
        mode="text",
        textfont=_filter_kwargs(text_kwargs, textfont_artist_kws),
        textposition=f"{vertical_align} {horizontal_align}",
        cliponaxis=False,
        **_filter_kwargs(kwargs, artist_kws),
    )
    target.add_trace(text_object)
    return text_object


@expand_aesthetic_aliases
def fill_between_y(x, y_bottom, y_top, target, *, color=unset, alpha=unset, **artist_kws):
    """Interface to plotly for plotting a filled area between two curves."""
    artist_kws.setdefault("showlegend", False)
    kwargs = {"fillcolor": combine_color_alpha(color, alpha)}
    if _is_polar(target):
        x = np.atleast_1d(x)
        theta_top, r_top = interpolate_segments(x, np.broadcast_to(y_top, x.shape))
        theta_bottom, r_bottom = interpolate_segments(
            x[::-1], np.broadcast_to(y_bottom, x.shape)[::-1]
        )
        fill_object = _scatter_trace(
            np.r_[theta_top, theta_bottom],
            np.r_[r_top, r_bottom],
            target,
            fill="toself",
            mode="none",
            **_filter_kwargs(kwargs, artist_kws),
        )
        target.add_trace(fill_object)
        return fill_object
    first_line = go.Scatter(
        x=np.atleast_1d(x),
        y=np.atleast_1d(y_bottom),
        mode="lines",
        line={"width": 0},
        fill=None,
        showlegend=False,
    )
    target.add_trace(first_line)
    second_line_with_fill = go.Scatter(
        x=np.atleast_1d(x),
        y=np.atleast_1d(y_top),
        fill="tonexty",
        mode="none",
        **_filter_kwargs(kwargs, artist_kws),
    )
    target.add_trace(second_line_with_fill)
    return second_line_with_fill


@expand_aesthetic_aliases
def vline(x, target, *, color=unset, alpha=unset, width=unset, linestyle=unset, **artist_kws):
    """Interface to plotly for a vertical line spanning the whole axes."""
    artist_kws.setdefault("showlegend", False)
    line_kwargs = {"color": color, "width": width, "dash": linestyle}
    line_artist_kws = artist_kws.pop("line", {}).copy()
    kwargs = {"opacity": alpha}
    return target.add_vline(
        x, line=_filter_kwargs(line_kwargs, line_artist_kws), **_filter_kwargs(kwargs, artist_kws)
    )


@expand_aesthetic_aliases
def hline(y, target, *, color=unset, alpha=unset, width=unset, linestyle=unset, **artist_kws):
    """Interface to plotly for a horizontal line spanning the whole axes."""
    artist_kws.setdefault("showlegend", False)
    line_kwargs = {"color": color, "width": width, "dash": linestyle}
    line_artist_kws = artist_kws.pop("line", {}).copy()
    kwargs = {"opacity": alpha}
    return target.add_hline(
        y, line=_filter_kwargs(line_kwargs, line_artist_kws), **_filter_kwargs(kwargs, artist_kws)
    )


@expand_aesthetic_aliases
def vspan(xmin, xmax, target, *, color=unset, alpha=unset, **artist_kws):
    """Interface to plotly for a vertical shaded region spanning the whole axes."""
    kwargs = {"fillcolor": color, "opacity": alpha}
    vbox = go.layout.Shape(
        type="rect",
        xref="x",
        yref="y domain",
        x0=xmin,
        x1=xmax,
        y0=0,
        y1=1,
        line={"width": 0},
        **_filter_kwargs(kwargs, artist_kws),
    )
    target.add_shape(vbox)
    return vbox


@expand_aesthetic_aliases
def hspan(ymin, ymax, target, *, color=unset, alpha=unset, **artist_kws):
    """Interface to plotly for a horizontal shaded region spanning the whole axes."""
    kwargs = {"fillcolor": color, "opacity": alpha}
    hbox = go.layout.Shape(
        type="rect",
        xref="x domain",
        yref="y",
        y0=ymin,
        y1=ymax,
        x0=0,
        x1=1,
        line={"width": 0},
        **_filter_kwargs(kwargs, artist_kws),
    )
    target.add_shape(hbox)
    return hbox


@expand_aesthetic_aliases
def ciliney(
    x,
    y_bottom,
    y_top,
    target,
    *,
    color=unset,
    alpha=unset,
    width=unset,
    linestyle=unset,
    **artist_kws,
):
    """Interface to plotly for a line from y_bottom to y_top at given value of x."""
    artist_kws.setdefault("showlegend", False)
    line_kwargs = {"color": color, "width": width, "dash": linestyle}
    line_artist_kws = artist_kws.pop("line", {}).copy()
    kwargs = {"opacity": alpha}

    # I was not able to figure it out how to do this withouth a loop
    # all solutions I tried did not plot the lines or the lines were connected
    for x_i, y_t, y_b in zip(x, y_top, y_bottom):
        line_object = go.Scatter(
            x=[x_i, x_i],
            y=[y_b, y_t],
            mode="lines",
            line=_filter_kwargs(line_kwargs, line_artist_kws),
            **_filter_kwargs(kwargs, artist_kws),
        )
        target.add_trace(line_object)
    return line_object


# general plot appeareance
@expand_aesthetic_aliases
def title(string, target, *, size=unset, color=unset, **artist_kws):
    """Interface to plotly for adding a title to a plot."""
    kwargs = {"size": size, "color": color}
    font_kws = artist_kws.pop("font", {}).copy()
    if _is_polar(target):
        # annotations can't refer to polar subplots, place it above the subplot domain
        domain = target.figure.get_subplot(target.row, target.col).domain
        position = {
            "xref": "paper",
            "yref": "paper",
            "x": sum(domain.x) / 2,
            "y": domain.y[1],
            "yshift": 20,
        }
    else:
        position = {"xref": "x domain", "yref": "y domain", "x": 0.5, "y": 1.01}
    title_object = go.layout.Annotation(
        **position,
        showarrow=False,
        xanchor="center",
        yanchor="bottom",
        text=str_to_plotly_html(string),
        font=_filter_kwargs(kwargs, font_kws),
        **artist_kws,
    )
    if _is_polar(target):
        target.figure.add_annotation(title_object)
    else:
        target.add_annotation(title_object)
    return title_object


@expand_aesthetic_aliases
def ylabel(string, target, *, size=unset, color=unset, **artist_kws):
    """Interface to plotly for adding a label to the y axis."""
    kwargs = {"size": size, "color": color}
    target.update_yaxes(
        title={"text": str_to_plotly_html(string), "font": _filter_kwargs(kwargs, artist_kws)}
    )


@expand_aesthetic_aliases
def xlabel(string, target, *, size=unset, color=unset, **artist_kws):
    """Interface to plotly for adding a label to the y axis."""
    kwargs = {"size": size, "color": color}
    target.update_xaxes(
        title={"text": str_to_plotly_html(string), "font": _filter_kwargs(kwargs, artist_kws)}
    )


@expand_aesthetic_aliases
def xticks(ticks, labels, target, *, rotation=unset, color=unset, size=unset, **artist_kws):
    """Interface to plotly for setting ticks and labels of the x axis.

    On polar plots `ticks` are angles in radians.
    """
    if labels is None:
        labels = [str(label) for label in labels]
    polar = _is_polar(target)
    kwargs = {
        "tickmode": "array",
        "tickvals": np.mod(np.degrees(ticks), 360) if polar else ticks,
        "ticktext": labels,
    }
    if rotation is not unset:
        kwargs["tickangle"] = -rotation
    font_kwargs = _filter_kwargs({"color": color, "size": size}, {})
    if font_kwargs:
        kwargs["tickfont"] = font_kwargs
    if polar:
        kwargs.pop("tickangle", None)
        target.figure.get_subplot(target.row, target.col).update(
            angularaxis=_filter_kwargs(kwargs, artist_kws)
        )
        return
    target.update_xaxes(_filter_kwargs(kwargs, artist_kws))
    target.update_xaxes(automargin="bottom")


@expand_aesthetic_aliases
def yticks(ticks, labels, target, *, rotation=unset, color=unset, size=unset, **artist_kws):
    """Interface to plotly for setting ticks and labels of the y axis."""
    if labels is None:
        labels = [str(label) for label in labels]
    kwargs = {
        "tickmode": "array",
        "tickvals": ticks,
        "ticktext": labels,
        "automargin": True,
    }
    if rotation is not unset:
        kwargs["tickangle"] = -rotation
    font_kwargs = _filter_kwargs({"color": color, "size": size}, {})
    if font_kwargs:
        kwargs["tickfont"] = font_kwargs
    target.update_yaxes(_filter_kwargs(kwargs, artist_kws))


def xlim(lims, target, **artist_kws):
    """Interface to plotly for setting limits for the x axis."""
    target.update_xaxes(range=lims, **artist_kws)  # pylint: disable=redefined-builtin


def set_ticklabel_visibility(target, *, axis="both", visible=True):
    """Interface to plotly for setting the visibility of tick labels."""
    if axis not in ("y", "x", "both"):
        raise ValueError(f"axis must be one of 'x', 'y' or 'both', got '{axis}'")
    if axis in {"y", "both"}:
        target.update_yaxes(showticklabels=visible)
    if axis in {"x", "both"}:
        target.update_xaxes(showticklabels=visible)


def ylim(lims, target, **artist_kws):
    """Interface to plotly for setting limits for the y axis.

    On polar plots `lims` are the radial limits, and the circle inside a positive lower
    limit is left empty: the radial lines start at the lower limit.
    """
    if _is_polar(target):
        inner, radius = lims
        # the radius starts at 0 so the centre can still hold text
        target.figure.get_subplot(target.row, target.col).update(
            radialaxis={"range": (0, radius), "showline": False, **artist_kws},
            angularaxis={"showgrid": False},
        )
        angles = np.repeat(np.arange(0, 2 * np.pi, np.pi / 4), 3)
        spokes = np.tile([inner, radius, np.nan], 8)
        target.add_trace(
            go.Scatterpolar(
                theta=angles,
                r=spokes,
                thetaunit="radians",
                mode="lines",
                # as in bokeh, visible on light and dark backgrounds
                line={"color": "#cccccc", "width": 1},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    else:
        target.update_yaxes(range=lims, **artist_kws)  # pylint: disable=redefined-builtin


def xscale(target, scale):
    """Interface to plotly for setting the x scale of a plot."""
    if scale == "sqrt":
        apply_square_root_scale(target, axis="x")
    else:
        pass


def yscale(target, scale):
    """Interface to plotly for setting the y scale of a plot."""
    if scale == "sqrt":
        apply_square_root_scale(target, axis="y")
    else:
        pass


def ticklabel_props(target, *, axis="both", size=unset, color=unset, **artist_kws):
    """Interface to plotly for setting ticks size."""
    kwargs = {"size": size, "color": color}
    if axis not in ("y", "x", "both"):
        raise ValueError(f"axis must be one of 'x', 'y' or 'both', got '{axis}'")
    if axis in {"y", "both"}:
        target.update_yaxes(tickfont=_filter_kwargs(kwargs, artist_kws))
    if axis in {"x", "both"}:
        target.update_xaxes(tickfont=_filter_kwargs(kwargs, artist_kws))


def remove_ticks(target, *, axis="y"):  # pylint: disable=unused-argument
    """Interface to plotly for removing ticks from a plot."""
    if axis not in ("y", "x", "both"):
        raise ValueError(f"axis must be one of 'x', 'y' or 'both', got '{axis}'")
    if axis in {"y", "both"}:
        target.update_yaxes(ticks="")
    if axis in {"x", "both"}:
        target.update_xaxes(ticks="")


def remove_axis(target, axis="y"):
    """Interface to plotly for removing axis from a plot."""
    if axis not in ("y", "x", "both"):
        raise ValueError(f"axis must be one of 'x', 'y' or 'both', got '{axis}'")
    if _is_polar(target):
        # remove the circles of the radius or the tick labels of the angle, keep the spokes
        polar = target.figure.get_subplot(target.row, target.col)
        if axis in ("y", "both"):
            polar.update(radialaxis={"showticklabels": False, "ticks": "", "showgrid": False})
        if axis in ("x", "both"):
            polar.update(angularaxis={"showticklabels": False, "ticks": ""})
        return
    if axis in ("y", "both"):
        target.update_yaxes(visible=False)
    if axis in ("x", "both"):
        target.update_xaxes(visible=False)


@expand_aesthetic_aliases
def grid(target, axis="both", color=unset, **artist_kws):
    """Interface to plotly for setting a grid in any axis."""
    kwargs = {"showgrid": True, "gridcolor": color}
    if axis in ["y", "both"]:
        target.update_yaxes(_filter_kwargs(kwargs, artist_kws))
    if axis in ["x", "both"]:
        target.update_xaxes(_filter_kwargs(kwargs, artist_kws))


@expand_aesthetic_aliases
def contour(x, y, density, target, *, levels=None, color=unset, alpha=unset, **artist_kws):
    """Interface to plotly for a contour plot.

    Parameters
    ----------
    x : array_like of shape (nx,)
        Grid values along the x axis.
    y : array_like of shape (ny,)
        Grid values along the y axis.
    density : array_like of shape (nx, ny)
        Density values on the grid.
    target : PlotlyPlot
        The :term:`plot` to draw on.
    levels : array_like, optional
        Density values at which to draw contour lines.
    color, alpha : any, optional
        See :ref:`backend_interface_arguments` for details.
    **artist_kws
        Passed to :class:`~plotly.graph_objects.Contour`.

    Returns
    -------
    list of go.Contour
    """
    d_range = float(np.nanmax(density) - np.nanmin(density))
    eps = d_range * 1e-6 if d_range > 0 else 1e-10
    line_kwargs = {"color": color}
    traces = []
    for level in np.atleast_1d(levels):
        lv = float(level)
        trace = go.Contour(
            x=np.asarray(x),
            y=np.asarray(y),
            z=np.asarray(density).T,
            autocontour=False,
            contours={
                "coloring": "none",
                "showlines": True,
                "start": lv - eps,
                "end": lv + eps,
                "size": 2 * eps,
            },
            line=_filter_kwargs(line_kwargs, {}),
            showscale=False,
            **_filter_kwargs({"opacity": alpha, "showlegend": False}, artist_kws),
        )
        target.add_trace(trace)
        traces.append(trace)
    return traces


@expand_aesthetic_aliases
def contourf(
    x, y, density, target, *, levels=None, color=unset, alpha=unset, cmap=None, **artist_kws
):
    """Interface to plotly for a filled contour plot.

    Parameters
    ----------
    x, y : array_like
        Grid values along each axis.
    density : array_like of shape (nx, ny)
        Density values on the grid.
    target : PlotlyPlot
        The plot to draw on.
    levels : array_like, optional
        Density values bounding filled regions.
    color, alpha : any, optional
        See :ref:`backend_interface_arguments` for details.
    cmap : str, optional
        Plotly colorscale name. Overrides `color` when set.
    **artist_kws
        Passed to :class:`~plotly.graph_objects.Contour`.

    Returns
    -------
    go.Contour
    """
    levels = np.asarray(levels)
    density_masked = np.where(density < levels[0], np.nan, np.asarray(density))

    l_0, l_n = float(levels[0]), float(levels[-1])
    n_bands = len(levels) - 1

    if cmap is not None:
        band_colors = pc.sample_colorscale(
            cmap, [(2 * i + 1) / (2 * n_bands) for i in range(n_bands)]
        )
    else:
        band_colors = [color] * n_bands

    boundaries = (levels[1:-1] - l_0) / (l_n - l_0)
    colorscale = [[0.0, band_colors[0]]]
    for p, c0, c1 in zip(boundaries, band_colors, band_colors[1:]):
        colorscale += [[p - 1e-9, c0], [p, c1]]
    colorscale.append([1.0, band_colors[-1]])

    trace = go.Contour(
        x=np.asarray(x),
        y=np.asarray(y),
        z=density_masked.T,
        colorscale=colorscale,
        zmin=l_0,
        zmax=l_n,
        autocontour=False,
        line={"width": 0},
        showscale=False,
        **_filter_kwargs({"opacity": alpha, "showlegend": False}, artist_kws),
    )
    target.add_trace(trace)
    return trace
