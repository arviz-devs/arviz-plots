<a id="v1.4.0"></a>
# [v1.4.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v1.4.0) - 2026-12-21

## What's Changed

### New Features

* Add support for matplotlib axes by [@aloctavodia](https://github.com/aloctavodia) in [#582](https://github.com/arviz-devs/arviz-plots/pull/582)
* Extend combine_plots by [@aloctavodia](https://github.com/aloctavodia) in [#571](https://github.com/arviz-devs/arviz-plots/pull/571)
* Add bivariate histograms to pair plots by [@tjburch](https://github.com/tjburch) in [#568](https://github.com/arviz-devs/arviz-plots/pull/568)
* Support dictionary of models in plot_prior_posterior by [@saheli56](https://github.com/saheli56) in [#592](https://github.com/arviz-devs/arviz-plots/pull/592)
* Support dataarrays by [@aloctavodia](https://github.com/aloctavodia) in [#593](https://github.com/arviz-devs/arviz-plots/pull/593)
* Add ESS warning to rank and trace plots by [@aloctavodia](https://github.com/aloctavodia) in [#609](https://github.com/arviz-devs/arviz-plots/pull/609)
* Add reference line to rank plots by [@aloctavodia](https://github.com/aloctavodia) in [#612](https://github.com/arviz-devs/arviz-plots/pull/612)
* Highlight high Pareto k estimates with dashed lines in plot_psense_dist by [@saheli56](https://github.com/saheli56) in [#602](https://github.com/arviz-devs/arviz-plots/pull/602)
* Follow rcparams to decide whether to show observations when doing prior predictive checks by [@aloctavodia](https://github.com/aloctavodia) in [#622](https://github.com/arviz-devs/arviz-plots/pull/622)


### Maintenance and Bug Fixes

* Remove envelope by [@aloctavodia](https://github.com/aloctavodia) in [#576](https://github.com/arviz-devs/arviz-plots/pull/576)
* Unify randomization method by [@aloctavodia](https://github.com/aloctavodia) in [#581](https://github.com/arviz-devs/arviz-plots/pull/581)
* Flatten scatter_x data so the rug shows up in plotly and bokeh by [@raashish1601](https://github.com/raashish1601) in [#583](https://github.com/arviz-devs/arviz-plots/pull/583)
* Remove deprecation warning by [@aloctavodia](https://github.com/aloctavodia) in [#588](https://github.com/arviz-devs/arviz-plots/pull/588)
* Fix bokeh import by [@aloctavodia](https://github.com/aloctavodia) in [#589](https://github.com/arviz-devs/arviz-plots/pull/589)
* Use the number of draws for the plot_autocorr confidence band by [@anishmehta24](https://github.com/anishmehta24) in [#586](https://github.com/arviz-devs/arviz-plots/pull/586)
* Refactor ppc and loo-pit by [@aloctavodia](https://github.com/aloctavodia) in [#590](https://github.com/arviz-devs/arviz-plots/pull/590)
* Draw bokeh and plotly hist bars on top of bottom, as matplotlib does by [@anishmehta24](https://github.com/anishmehta24) in [#585](https://github.com/arviz-devs/arviz-plots/pull/585)
* Return the values facet_map and add_legend document by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#566](https://github.com/arviz-devs/arviz-plots/pull/566)
* Warn if stats is provided and kind='auto' by [@aloctavodia](https://github.com/aloctavodia) in [#591](https://github.com/arviz-devs/arviz-plots/pull/591)
* Apply width and height ratios to the right plot in bokeh grids by [@anishmehta24](https://github.com/anishmehta24) in [#584](https://github.com/arviz-devs/arviz-plots/pull/584)
* Use to_datarray by [@aloctavodia](https://github.com/aloctavodia) in [#594](https://github.com/arviz-devs/arviz-plots/pull/594)
* Replace deprecated DataTree.ds with .dataset by [@jordandeklerk](https://github.com/jordandeklerk) in [#597](https://github.com/arviz-devs/arviz-plots/pull/597)
* Fix combine_plots with dict-of-models arguments by [@saheli56](https://github.com/saheli56) in [#595](https://github.com/arviz-devs/arviz-plots/pull/595)
* Drop tox-gh-actions from the test CI by [@jordandeklerk](https://github.com/jordandeklerk) in [#607](https://github.com/arviz-devs/arviz-plots/pull/607)
* Accept the legend visual in plot_prior_posterior and plot_psense_dist by [@caxaxa](https://github.com/caxaxa) in [#606](https://github.com/arviz-devs/arviz-plots/pull/606)
* Fix plot_parallel when a single draw is divergent by [@caxaxa](https://github.com/caxaxa) in [#604](https://github.com/arviz-devs/arviz-plots/pull/604)
* Remove duplicated rank computation by [@aloctavodia](https://github.com/aloctavodia) in [#613](https://github.com/arviz-devs/arviz-plots/pull/613)
* Handle stacked sample dim in ppc plots by [@aloctavodia](https://github.com/aloctavodia) in [#623](https://github.com/arviz-devs/arviz-plots/pull/623)
* Small speedup during import by [@aloctavodia](https://github.com/aloctavodia) in [#624](https://github.com/arviz-devs/arviz-plots/pull/624)
* Drop Bool defaults from os.environ.get calls by [@aloctavodia](https://github.com/aloctavodia) in [#625](https://github.com/arviz-devs/arviz-plots/pull/625)
* Limit forest plot vertical padding by [@aloctavodia](https://github.com/aloctavodia) in [#627](https://github.com/arviz-devs/arviz-plots/pull/627)
* Fix histogram for psense_dist by [@aloctavodia](https://github.com/aloctavodia) in [#628](https://github.com/arviz-devs/arviz-plots/pull/628)
* Fix legends with markers in bokeh and plotly by [@aloctavodia](https://github.com/aloctavodia) in [#629](https://github.com/arviz-devs/arviz-plots/pull/629)
* Fix warn_low_ess always warning ([#631](https://github.com/arviz-devs/arviz-plots/issues/631)) by [@simarat05](https://github.com/simarat05) in [#633](https://github.com/arviz-devs/arviz-plots/pull/633)


### Documentation

* Tweak gallery titles by [@aloctavodia](https://github.com/aloctavodia) in [#578](https://github.com/arviz-devs/arviz-plots/pull/578)
* Fix gallery by [@aloctavodia](https://github.com/aloctavodia) in [#610](https://github.com/arviz-devs/arviz-plots/pull/610)
* Document plot_pair's real triangle default by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#598](https://github.com/arviz-devs/arviz-plots/pull/598)
* Add `AGENTS.md` with bug guidance by [@jordandeklerk](https://github.com/jordandeklerk) in [#615](https://github.com/arviz-devs/arviz-plots/pull/615)
* Add navigation link to main ArviZ documentation by [@anonymousd3vil-ops](https://github.com/anonymousd3vil-ops) in [#617](https://github.com/arviz-devs/arviz-plots/pull/617)
* Clarify ArviZ is not participating in GSoC 2027 by [@aloctavodia](https://github.com/aloctavodia) in [#620](https://github.com/arviz-devs/arviz-plots/pull/620)
* Update contributing guide by [@aloctavodia](https://github.com/aloctavodia) in [#635](https://github.com/arviz-devs/arviz-plots/pull/635)


## New Contributors
* [@tjburch](https://github.com/tjburch) made their first contribution in [#568](https://github.com/arviz-devs/arviz-plots/pull/568)
* [@raashish1601](https://github.com/raashish1601) made their first contribution in [#583](https://github.com/arviz-devs/arviz-plots/pull/583)
* [@anishmehta24](https://github.com/anishmehta24) made their first contribution in [#586](https://github.com/arviz-devs/arviz-plots/pull/586)
* [@saheli56](https://github.com/saheli56) made their first contribution in [#595](https://github.com/arviz-devs/arviz-plots/pull/595)
* [@caxaxa](https://github.com/caxaxa) made their first contribution in [#606](https://github.com/arviz-devs/arviz-plots/pull/606)
* [@anonymousd3vil-ops](https://github.com/anonymousd3vil-ops) made their first contribution in [#617](https://github.com/arviz-devs/arviz-plots/pull/617)
* [@simarat05](https://github.com/simarat05) made their first contribution in [#633](https://github.com/arviz-devs/arviz-plots/pull/633)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v1.3.2...v1.4.0

[Changes][v1.4.0]


<a id="v1.3.2"></a>
# [v1.3.2](https://github.com/arviz-devs/arviz-plots/releases/tag/v1.3.2) - 2026-09-25

## What's Changed
* Fix the func_label parameter name and a repeated word in PlotMatrix docs by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#565](https://github.com/arviz-devs/arviz-plots/pull/565)
* Name the matplotlib hspan argument ymax, as the other backends do by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#564](https://github.com/arviz-devs/arviz-plots/pull/564)
* Adapt to change in ecdf pit computation by [@aloctavodia](https://github.com/aloctavodia) in [#567](https://github.com/arviz-devs/arviz-plots/pull/567)
* Update citation information by [@aloctavodia](https://github.com/aloctavodia) in [#569](https://github.com/arviz-devs/arviz-plots/pull/569)
* Fix tests due to changes in ELPDData by [@aloctavodia](https://github.com/aloctavodia) in [#570](https://github.com/arviz-devs/arviz-plots/pull/570)

## New Contributors
* [@VenishPaneliya](https://github.com/VenishPaneliya) made their first contribution in [#565](https://github.com/arviz-devs/arviz-plots/pull/565)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v1.3.1...v1.3.2

[Changes][v1.3.2]


<a id="v1.3.1"></a>
# [v1.3.1](https://github.com/arviz-devs/arviz-plots/releases/tag/v1.3.1) - 2026-08-21

## What's Changed

### Documentation
* Update and expand overview and intro to plots by [@aloctavodia](https://github.com/aloctavodia) in [#552](https://github.com/arviz-devs/arviz-plots/pull/552)

### Maintenance and bug fixes
* Update warning/error functions in `src/arviz_plots/plots/utils_plot_types.py` by [@tomicapretto](https://github.com/tomicapretto) in [#556](https://github.com/arviz-devs/arviz-plots/pull/556)
* Replace some usages of `viz` and `aes` in `PlotCollection` with queries to internal objects by [@tomicapretto](https://github.com/tomicapretto) in [#557](https://github.com/arviz-devs/arviz-plots/pull/557)


**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v1.3.0...v1.3.1

[Changes][v1.3.1]


<a id="v1.3.0"></a>
# [v1.3.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v1.3.0) - 2026-08-11

## What's Changed

### New Features
* Add KDE2D to plot_pair by [@aloctavodia](https://github.com/aloctavodia) in [#503](https://github.com/arviz-devs/arviz-plots/pull/503)
* Add plot_loo_pava by [@aloctavodia](https://github.com/aloctavodia) in [#525](https://github.com/arviz-devs/arviz-plots/pull/525)
* Set default style DPI to 100 by [@Silvren](https://github.com/Silvren) in [#536](https://github.com/arviz-devs/arviz-plots/pull/536)
* Add ROPE to plot_dist by [@aloctavodia](https://github.com/aloctavodia) in [#533](https://github.com/arviz-devs/arviz-plots/pull/533)
* Add multiple chains test to rank plot by [@aloctavodia](https://github.com/aloctavodia) in [#530](https://github.com/arviz-devs/arviz-plots/pull/530)


### Documentation
* Update Code of Conduct by [@OriolAbril](https://github.com/OriolAbril) in [#521](https://github.com/arviz-devs/arviz-plots/pull/521)
* Fix typo in author name by [@aloctavodia](https://github.com/aloctavodia) in [#547](https://github.com/arviz-devs/arviz-plots/pull/547)

### Maintenance and bug fixes
* Replace isort, black and pydocstyle with ruff and add missing pre-commit hooks by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#519](https://github.com/arviz-devs/arviz-plots/pull/519)
* Use a single tox -e test env instead of per-version envs by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#526](https://github.com/arviz-devs/arviz-plots/pull/526)
* Keep sample dim name for custom t_stat callable by [@aloctavodia](https://github.com/aloctavodia) in [#527](https://github.com/arviz-devs/arviz-plots/pull/527)
* Remove warning from plot_ppc_dist when using group prior_predictive by [@aloctavodia](https://github.com/aloctavodia) in [#528](https://github.com/arviz-devs/arviz-plots/pull/528)
* Two small pre-commit setup changes: by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#529](https://github.com/arviz-devs/arviz-plots/pull/529)
* Compute plot_y_max once in plot_dist, reuse for point estimate text by [@AndrianBalanescu](https://github.com/AndrianBalanescu) in [#539](https://github.com/arviz-devs/arviz-plots/pull/539)
* Pydata inspired fixes by [@OriolAbril](https://github.com/OriolAbril) in [#517](https://github.com/arviz-devs/arviz-plots/pull/517)
* Update deprecated git protocol to https in README by [@b25cs1051-KUSH](https://github.com/b25cs1051-KUSH) in [#541](https://github.com/arviz-devs/arviz-plots/pull/541)
* Update mypy python_version to 3.12 by [@yogadityag](https://github.com/yogadityag) in [#485](https://github.com/arviz-devs/arviz-plots/pull/485)


## New Contributors
* [@Silvren](https://github.com/Silvren) made their first contribution in [#536](https://github.com/arviz-devs/arviz-plots/pull/536)
* [@AndrianBalanescu](https://github.com/AndrianBalanescu) made their first contribution in [#539](https://github.com/arviz-devs/arviz-plots/pull/539)
* [@b25cs1051-KUSH](https://github.com/b25cs1051-KUSH) made their first contribution in [#541](https://github.com/arviz-devs/arviz-plots/pull/541)
* [@yogadityag](https://github.com/yogadityag) made their first contribution in [#485](https://github.com/arviz-devs/arviz-plots/pull/485)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v1.2.0...v1.3.0

[Changes][v1.3.0]


<a id="v1.2.0"></a>
# [v1.2.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v1.2.0) - 2026-06-12

## What's Changed
* Pass varnames to loo_pit by [@aloctavodia](https://github.com/aloctavodia) in [#496](https://github.com/arviz-devs/arviz-plots/pull/496)
* Polish plot_ppc_dist by [@aloctavodia](https://github.com/aloctavodia) in [#497](https://github.com/arviz-devs/arviz-plots/pull/497)
* Add ppc_dist_pit and refactor by [@aloctavodia](https://github.com/aloctavodia) in [#498](https://github.com/arviz-devs/arviz-plots/pull/498)
* Add tests to plot_lm, fix bug with observations by [@aloctavodia](https://github.com/aloctavodia) in [#501](https://github.com/arviz-devs/arviz-plots/pull/501)
* Forward labeller in plot_ridge labels by [@chrberrig](https://github.com/chrberrig) in [#504](https://github.com/arviz-devs/arviz-plots/pull/504)
* Forward labeller in plot_forest labels by [@chrberrig](https://github.com/chrberrig) in [#506](https://github.com/arviz-devs/arviz-plots/pull/506)
* Generalize and refactor bf by [@aloctavodia](https://github.com/aloctavodia) in [#502](https://github.com/arviz-devs/arviz-plots/pull/502)
* Add nightlies to tox and fix Hypothesis test deadline Extended issue by [@Sakshee-D](https://github.com/Sakshee-D) in [#466](https://github.com/arviz-devs/arviz-plots/pull/466)
* plot_lm: support extra dimensions by [@aloctavodia](https://github.com/aloctavodia) in [#508](https://github.com/arviz-devs/arviz-plots/pull/508)
* Bring arviz-darkgrid style back   by [@juanitorduz](https://github.com/juanitorduz) in [#511](https://github.com/arviz-devs/arviz-plots/pull/511)
* prepare release by [@OriolAbril](https://github.com/OriolAbril) in [#515](https://github.com/arviz-devs/arviz-plots/pull/515)

## New Contributors
* [@chrberrig](https://github.com/chrberrig) made their first contribution in [#504](https://github.com/arviz-devs/arviz-plots/pull/504)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v1.1.0...v1.2.0

[Changes][v1.2.0]


<a id="v1.1.0"></a>
# [v1.1.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v1.1.0) - 2026-04-23

## What's Changed

### New Features
* Adding new plotting functionality to plot_ridge by [@NeerjaKasture](https://github.com/NeerjaKasture) in [#420](https://github.com/arviz-devs/arviz-plots/pull/420)
* Add plot_loo_interval by [@aloctavodia](https://github.com/aloctavodia) in [#459](https://github.com/arviz-devs/arviz-plots/pull/459)
* Add set_x_scale by [@aloctavodia](https://github.com/aloctavodia) in [#470](https://github.com/arviz-devs/arviz-plots/pull/470)
* Add new uniformity test by [@aloctavodia](https://github.com/aloctavodia) in [#452](https://github.com/arviz-devs/arviz-plots/pull/452)
* plot_compare: Default to plot ELPD differences by [@aloctavodia](https://github.com/aloctavodia) in [#483](https://github.com/arviz-devs/arviz-plots/pull/483)


### Maintenance and bug fixes
* Move ess evolution helper by [@OriolAbril](https://github.com/OriolAbril) in [#456](https://github.com/arviz-devs/arviz-plots/pull/456)
* Special handling of single plot figure in none backend by [@OriolAbril](https://github.com/OriolAbril) in [#449](https://github.com/arviz-devs/arviz-plots/pull/449)
* Add hypothesis test for plot_compare by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#435](https://github.com/arviz-devs/arviz-plots/pull/435)
* Fix [tool.pytest] -> [tool.pytest.ini_options] in pyproject.toml by [@mahidhiman12](https://github.com/mahidhiman12) in [#462](https://github.com/arviz-devs/arviz-plots/pull/462)
* Fix rootogram coords issue by [@OriolAbril](https://github.com/OriolAbril) in [#464](https://github.com/arviz-devs/arviz-plots/pull/464)
* Fix xlabel plot_loo_pit when coverage True by [@aloctavodia](https://github.com/aloctavodia) in [#471](https://github.com/arviz-devs/arviz-plots/pull/471)
* Use new validators by [@OriolAbril](https://github.com/OriolAbril) in [#442](https://github.com/arviz-devs/arviz-plots/pull/442)
* Fix plot_compare when relative_scale is true by [@Cab14bacc](https://github.com/Cab14bacc) in [#472](https://github.com/arviz-devs/arviz-plots/pull/472)
* Update dataset construction by [@aloctavodia](https://github.com/aloctavodia) in [#489](https://github.com/arviz-devs/arviz-plots/pull/489)
* Refactor plot_ppc_pit by [@aloctavodia](https://github.com/aloctavodia) in [#487](https://github.com/arviz-devs/arviz-plots/pull/487)
* ecdf_pit: fix colors and p_value_text by [@aloctavodia](https://github.com/aloctavodia) in [#491](https://github.com/arviz-devs/arviz-plots/pull/491)
* Handle mixed dims and MultiIndex warnings by [@aloctavodia](https://github.com/aloctavodia) in [#490](https://github.com/arviz-devs/arviz-plots/pull/490)
* misc bugs by [@aloctavodia](https://github.com/aloctavodia) in [#492](https://github.com/arviz-devs/arviz-plots/pull/492)
* Add tests for combine_plots by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#488](https://github.com/arviz-devs/arviz-plots/pull/488)


### Documentation
* Format bare URL in README by [@sjiang83](https://github.com/sjiang83) in [#430](https://github.com/arviz-devs/arviz-plots/pull/430)
* Sort glossary alphabetically by [@HusseinElhaddad](https://github.com/HusseinElhaddad) in [#443](https://github.com/arviz-devs/arviz-plots/pull/443)
* Configure docstub and add type hints for forest_plot by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#429](https://github.com/arviz-devs/arviz-plots/pull/429)
* Use negative elpd_diff in gallery example by [@aloctavodia](https://github.com/aloctavodia) in [#480](https://github.com/arviz-devs/arviz-plots/pull/480)
* Add tutorial for accessing matplotlib axes from PlotCollection by [@ellatso](https://github.com/ellatso) in [#433](https://github.com/arviz-devs/arviz-plots/pull/433)


## New Contributors
* [@HusseinElhaddad](https://github.com/HusseinElhaddad) made their first contribution in [#443](https://github.com/arviz-devs/arviz-plots/pull/443)
* [@mahidhiman12](https://github.com/mahidhiman12) made their first contribution in [#462](https://github.com/arviz-devs/arviz-plots/pull/462)
* [@Cab14bacc](https://github.com/Cab14bacc) made their first contribution in [#472](https://github.com/arviz-devs/arviz-plots/pull/472)
* [@ellatso](https://github.com/ellatso) made their first contribution in [#433](https://github.com/arviz-devs/arviz-plots/pull/433)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v1.0.0...v1.1.0

[Changes][v1.1.0]


<a id="v1.0.0"></a>
# [v1.0.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v1.0.0) - 2026-03-02

## What's Changed

### New features
* Make plot_pair/matrix work with scalar coord by [@aloctavodia](https://github.com/aloctavodia) in [#412](https://github.com/arviz-devs/arviz-plots/pull/412)
* Change defaults for rank and ecdf_pit plots by [@aloctavodia](https://github.com/aloctavodia) in [#413](https://github.com/arviz-devs/arviz-plots/pull/413)
* Replacing ci_prob with envelope_prob [#347](https://github.com/arviz-devs/arviz-plots/issues/347) by [@NeerjaKasture](https://github.com/NeerjaKasture) in [#418](https://github.com/arviz-devs/arviz-plots/pull/418)
* Add plot_dgof and plot_dgof_dist to API index by [@aloctavodia](https://github.com/aloctavodia) in [#422](https://github.com/arviz-devs/arviz-plots/pull/422)
* Add show_bfmi argument to plot_energy by [@aloctavodia](https://github.com/aloctavodia) in [#437](https://github.com/arviz-devs/arviz-plots/pull/437)
* pre-computed and kind=auto dist visualizations by [@OriolAbril](https://github.com/OriolAbril) in [#310](https://github.com/arviz-devs/arviz-plots/pull/310)
* PlotCollection: Add _repr_html_ and _display_ methods by [@aloctavodia](https://github.com/aloctavodia) in [#436](https://github.com/arviz-devs/arviz-plots/pull/436)
* Add facet_map methods to PlotCollection by [@Shlokpalrecha](https://github.com/Shlokpalrecha) in [#415](https://github.com/arviz-devs/arviz-plots/pull/415)

### Maintenance and bug fixes
* Ensure a consistent signature and enforce most arguments to be keyword-only by [@AAlexxis222](https://github.com/AAlexxis222) in [#419](https://github.com/arviz-devs/arviz-plots/pull/419)
* Add tests for visual utility functions by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#410](https://github.com/arviz-devs/arviz-plots/pull/410)
* Add support for global figure titles by [@Shlokpalrecha](https://github.com/Shlokpalrecha) in [#414](https://github.com/arviz-devs/arviz-plots/pull/414)
* Add plot.max_subplots check before calling create_plotting_grid  by [@Sakshee-D](https://github.com/Sakshee-D) in [#425](https://github.com/arviz-devs/arviz-plots/pull/425)
* Backend-specific tests by [@OriolAbril](https://github.com/OriolAbril) in [#409](https://github.com/arviz-devs/arviz-plots/pull/409)
* Ensure no rounding in computation of point estimates by [@OriolAbril](https://github.com/OriolAbril) in [#431](https://github.com/arviz-devs/arviz-plots/pull/431)

###  Documentation
* Improvements to contributing docs and workflow by [@OriolAbril](https://github.com/OriolAbril) in [#421](https://github.com/arviz-devs/arviz-plots/pull/421)
* Clarify how to run tests locally by [@sjiang83](https://github.com/sjiang83) in [#426](https://github.com/arviz-devs/arviz-plots/pull/426)
* Add plot_lm to gallery by [@juanitorduz](https://github.com/juanitorduz) in [#432](https://github.com/arviz-devs/arviz-plots/pull/432)
* plot_lm: Add example to doctring by [@aloctavodia](https://github.com/aloctavodia) in [#434](https://github.com/arviz-devs/arviz-plots/pull/434)



## New Contributors
* [@NeerjaKasture](https://github.com/NeerjaKasture) made their first contribution in [#418](https://github.com/arviz-devs/arviz-plots/pull/418)
* [@AAlexxis222](https://github.com/AAlexxis222) made their first contribution in [#419](https://github.com/arviz-devs/arviz-plots/pull/419)
* [@Shlokpalrecha](https://github.com/Shlokpalrecha) made their first contribution in [#414](https://github.com/arviz-devs/arviz-plots/pull/414)
* [@sjiang83](https://github.com/sjiang83) made their first contribution in [#426](https://github.com/arviz-devs/arviz-plots/pull/426)
* [@juanitorduz](https://github.com/juanitorduz) made their first contribution in [#432](https://github.com/arviz-devs/arviz-plots/pull/432)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v0.8.0...v1.0.0

[Changes][v1.0.0]


<a id="v0.8.0"></a>
# [v0.8.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v0.8.0) - 2026-01-16

## What's Changed

### New features

* Add Pareto shape plot by [@jordandeklerk](https://github.com/jordandeklerk) in [#356](https://github.com/arviz-devs/arviz-plots/pull/356)
* Use mean and median accessors by [@aloctavodia](https://github.com/aloctavodia) in [#374](https://github.com/arviz-devs/arviz-plots/pull/374)
* Add `plot_ppc_pava_residuals` by [@aloctavodia](https://github.com/aloctavodia) in [#382](https://github.com/arviz-devs/arviz-plots/pull/382)
* Add goodness of fit for density visualizations by [@aloctavodia](https://github.com/aloctavodia) in [#383](https://github.com/arviz-devs/arviz-plots/pull/383)
* Add quantile dots plot by [@aloctavodia](https://github.com/aloctavodia) in [#386](https://github.com/arviz-devs/arviz-plots/pull/386)
* Support interactivity and multiple legens in Plotly by [@OriolAbril](https://github.com/OriolAbril) in [#388](https://github.com/arviz-devs/arviz-plots/pull/388)
* Add bfmi to energy plot by [@aloctavodia](https://github.com/aloctavodia) in [#390](https://github.com/arviz-devs/arviz-plots/pull/390)
* Add `face` option for quantile dot plots by [@aloctavodia](https://github.com/aloctavodia) in [#392](https://github.com/arviz-devs/arviz-plots/pull/392)
* Add `pointestimate` option to rootogram by [@aloctavodia](https://github.com/aloctavodia) in [#395](https://github.com/arviz-devs/arviz-plots/pull/395)
* Allow `col_wrap=None` to infer square grids by [@RohanAich](https://github.com/RohanAich) in [#399](https://github.com/arviz-devs/arviz-plots/pull/399)

### Maintenance and bug fixes

* Expose `visuals` as a submodule by [@OriolAbril](https://github.com/OriolAbril) in [#368](https://github.com/arviz-devs/arviz-plots/pull/368)
* Add tests for core data processing functions by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#369](https://github.com/arviz-devs/arviz-plots/pull/369)
* Improve usability of style functions by [@aloctavodia](https://github.com/aloctavodia) in [#373](https://github.com/arviz-devs/arviz-plots/pull/373)
* Remove outdated comment in `plot_rank` by [@aloctavodia](https://github.com/aloctavodia) in [#376](https://github.com/arviz-devs/arviz-plots/pull/376)
* Bump actions/checkout from 5 to 6 by [@dependabot](https://github.com/dependabot)[bot] in [#377](https://github.com/arviz-devs/arviz-plots/pull/377)
* Update `plot_ppc_pava` to use fixed isotonic fit, remove bootstrapping by [@aloctavodia](https://github.com/aloctavodia) in [#380](https://github.com/arviz-devs/arviz-plots/pull/380)
* Fix plot_dist by [@aloctavodia](https://github.com/aloctavodia) in [#385](https://github.com/arviz-devs/arviz-plots/pull/385)
* Bump actions/download-artifact from 6 to 7 by [@dependabot](https://github.com/dependabot)[bot] in [#391](https://github.com/arviz-devs/arviz-plots/pull/391)
* Change defaults for `plot_ppc_dist` by [@aloctavodia](https://github.com/aloctavodia) in [#393](https://github.com/arviz-devs/arviz-plots/pull/393)
* Unify warnings for plot_ppcs by [@aloctavodia](https://github.com/aloctavodia) in [#400](https://github.com/arviz-devs/arviz-plots/pull/400)
* Use `rcParam["stats.round_to"]` by default in `plot_dist` point by [@aloctavodia](https://github.com/aloctavodia) in [#401](https://github.com/arviz-devs/arviz-plots/pull/401)
* Fix Plotly backend when color is unset by [@Sakshee-D](https://github.com/Sakshee-D) in [#403](https://github.com/arviz-devs/arviz-plots/pull/403)
* Fix example in docstring for `plot_dgof_dist` and `plot_dgof` by [@aloctavodia](https://github.com/aloctavodia) in [#404](https://github.com/arviz-devs/arviz-plots/pull/404)

### Documentation

* Add API crossref by [@OriolAbril](https://github.com/OriolAbril) in [#368](https://github.com/arviz-devs/arviz-plots/pull/368)
* Minor correction by [@star1327p](https://github.com/star1327p) in [#375](https://github.com/arviz-devs/arviz-plots/pull/375)
* Minor changes on a/an usage by [@star1327p](https://github.com/star1327p) in [#398](https://github.com/arviz-devs/arviz-plots/pull/398)
* Replace TODO with `PlotCollection` cross-reference by [@sanjiti-gill](https://github.com/sanjiti-gill) in [#397](https://github.com/arviz-devs/arviz-plots/pull/397)

## New Contributors

* [@jordandeklerk](https://github.com/jordandeklerk) made their first contribution in [#356](https://github.com/arviz-devs/arviz-plots/pull/356)
* [@RohanAich](https://github.com/RohanAich) made their first contribution in [#399](https://github.com/arviz-devs/arviz-plots/pull/399)
* [@sanjiti-gill](https://github.com/sanjiti-gill) made their first contribution in [#397](https://github.com/arviz-devs/arviz-plots/pull/397)
* [@Sakshee-D](https://github.com/Sakshee-D) made their first contribution in [#403](https://github.com/arviz-devs/arviz-plots/pull/403)
* [@tomicapretto](https://github.com/tomicapretto) made their first contribution in [#405](https://github.com/arviz-devs/arviz-plots/pull/405)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v0.7.0...v0.8.0

[Changes][v0.8.0]


<a id="v0.7.0"></a>
# [v0.7.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v0.7.0) - 2025-11-11

## What's Changed

### New features
* Adds Pair plot by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#287](https://github.com/arviz-devs/arviz-plots/pull/287)  
* Add parallel plot by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#300](https://github.com/arviz-devs/arviz-plots/pull/300)  
* Add face in dist_plot by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#305](https://github.com/arviz-devs/arviz-plots/pull/305)  
* Add dark theme by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#309](https://github.com/arviz-devs/arviz-plots/pull/309)  
* Add muted style/palette ("arviz-tenui") by [@aloctavodia](https://github.com/aloctavodia) in [#315](https://github.com/arviz-devs/arviz-plots/pull/315)  
* Add legend to visuals by [@aloctavodia](https://github.com/aloctavodia) in [#321](https://github.com/arviz-devs/arviz-plots/pull/321)  
* plot_ppc_pava: extend support for categorical and ordinal data by [@aloctavodia](https://github.com/aloctavodia) in [#316](https://github.com/arviz-devs/arviz-plots/pull/316)  
* Add mode as a valid option for `point_estimate` in plot_forest by [@aloctavodia](https://github.com/aloctavodia) in [#337](https://github.com/arviz-devs/arviz-plots/pull/337)  
* Add plot_lm by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#328](https://github.com/arviz-devs/arviz-plots/pull/328)  
* Add plot_ppc_intervals function by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#334](https://github.com/arviz-devs/arviz-plots/pull/334)  
* Add plot_ppc_censored by [@aloctavodia](https://github.com/aloctavodia) in [#346](https://github.com/arviz-devs/arviz-plots/pull/346)  
* Allow using "CX" notation for aliases to default aes cycle by [@OriolAbril](https://github.com/OriolAbril) in [#311](https://github.com/arviz-devs/arviz-plots/pull/311)  
* Allow values in visuals to be True by [@aloctavodia](https://github.com/aloctavodia) in [#326](https://github.com/arviz-devs/arviz-plots/pull/326)  
* Allow non-shared variables for multiple models by [@aloctavodia](https://github.com/aloctavodia) in [#331](https://github.com/arviz-devs/arviz-plots/pull/331)  
* Add warning message when group is prior_predictive by [@aloctavodia](https://github.com/aloctavodia) in [#352](https://github.com/arviz-devs/arviz-plots/pull/352)  

### Maintenance and bug fixes

* Update API plot list by [@aloctavodia](https://github.com/aloctavodia) in [#293](https://github.com/arviz-devs/arviz-plots/pull/293)  
* Update given upcoming changes in arviz-stats by [@aloctavodia](https://github.com/aloctavodia) in [#294](https://github.com/arviz-devs/arviz-plots/pull/294)  
* PR for plot_ridge missing from example gallery by [@aminskey](https://github.com/aminskey) in [#303](https://github.com/arviz-devs/arviz-plots/pull/303)  
* fix position point_estimate_text by [@aloctavodia](https://github.com/aloctavodia) in [#313](https://github.com/arviz-devs/arviz-plots/pull/313)  
* Restrict palette to eight colors by [@aloctavodia](https://github.com/aloctavodia) in [#312](https://github.com/arviz-devs/arviz-plots/pull/312)  
* Set custom tooltip for plotly and other fixes by [@aloctavodia](https://github.com/aloctavodia) in [#323](https://github.com/arviz-devs/arviz-plots/pull/323)  
* Improve default legend for bokeh by [@aloctavodia](https://github.com/aloctavodia) in [#324](https://github.com/arviz-devs/arviz-plots/pull/324)  
* plot_compare: improve docstring and fix plotly overlap by [@aloctavodia](https://github.com/aloctavodia) in [#325](https://github.com/arviz-devs/arviz-plots/pull/325)  
* Generalize plot_compare by [@aloctavodia](https://github.com/aloctavodia) in [#329](https://github.com/arviz-devs/arviz-plots/pull/329)  
* Adapt to changes in ecdf computation by [@aloctavodia](https://github.com/aloctavodia) in [#335](https://github.com/arviz-devs/arviz-plots/pull/335)  
* Add missing check for non-labeller by [@aloctavodia](https://github.com/aloctavodia) in [#341](https://github.com/arviz-devs/arviz-plots/pull/341)  
* Update default ci_prob for ecdf-pit plots by [@aloctavodia](https://github.com/aloctavodia) in [#345](https://github.com/arviz-devs/arviz-plots/pull/345)  
* Add Python 3.13 to the tests by [@aloctavodia](https://github.com/aloctavodia) in [#348](https://github.com/arviz-devs/arviz-plots/pull/348)  
* Small tweaks to tumma by [@aloctavodia](https://github.com/aloctavodia) in [#320](https://github.com/arviz-devs/arviz-plots/pull/320)  
* improve default figsize for plot_ridge by [@OriolAbril](https://github.com/OriolAbril) in [#360](https://github.com/arviz-devs/arviz-plots/pull/360)  
* Change truncation_factor name to avoid possible confusion by [@aloctavodia](https://github.com/aloctavodia) in [#363](https://github.com/arviz-devs/arviz-plots/pull/363)  
* Refactor plot_lm by [@aloctavodia](https://github.com/aloctavodia) in [#343](https://github.com/arviz-devs/arviz-plots/pull/343)  
* Remove deprecated GitHub action by [@OriolAbril](https://github.com/OriolAbril) in [#362](https://github.com/arviz-devs/arviz-plots/pull/362)  
* Bump actions/download-artifact from 4 to 5 by [@dependabot](https://github.com/dependabot)[bot] in [#319](https://github.com/arviz-devs/arviz-plots/pull/319)  
* Bump actions/checkout from 4 to 5 by [@dependabot](https://github.com/dependabot)[bot] in [#327](https://github.com/arviz-devs/arviz-plots/pull/327)  
* Bump actions/setup-python from 5 to 6 by [@dependabot](https://github.com/dependabot)[bot] in [#339](https://github.com/arviz-devs/arviz-plots/pull/339)  
* Bump peter-evans/create-or-update-comment from 4 to 5 by [@dependabot](https://github.com/dependabot)[bot] in [#351](https://github.com/arviz-devs/arviz-plots/pull/351)  
* Bump actions/download-artifact from 5 to 6 by [@dependabot](https://github.com/dependabot)[bot] in [#359](https://github.com/arviz-devs/arviz-plots/pull/359)  
* Bump release 0.7.0 by [@aloctavodia](https://github.com/aloctavodia) in [#366](https://github.com/arviz-devs/arviz-plots/pull/366)  

### Documentation

* Add ref target to installation section by [@OriolAbril](https://github.com/OriolAbril) in [#295](https://github.com/arviz-devs/arviz-plots/pull/295)  
* Clean docstrings by [@aloctavodia](https://github.com/aloctavodia) in [#336](https://github.com/arviz-devs/arviz-plots/pull/336)  
* Correct a typo: exising -> existing by [@star1327p](https://github.com/star1327p) in [#342](https://github.com/arviz-devs/arviz-plots/pull/342)  
* Correct a typo: appeareance -> appearance by [@star1327p](https://github.com/star1327p) in [#349](https://github.com/arviz-devs/arviz-plots/pull/349)  
* Correct more typos in arviz-plots documentation by [@star1327p](https://github.com/star1327p) in [#350](https://github.com/arviz-devs/arviz-plots/pull/350)  
* Add link to `tests/conftest.py` file by [@star1327p](https://github.com/star1327p) in [#355](https://github.com/arviz-devs/arviz-plots/pull/355)  
* Add plot_ppc_interval to API docs by [@satwiksps](https://github.com/satwiksps) in [#365](https://github.com/arviz-devs/arviz-plots/pull/365)  
* Improve usage of quotation marks in documentation by [@star1327p](https://github.com/star1327p) in [#361](https://github.com/arviz-devs/arviz-plots/pull/361)  


## New Contributors
* [@aminskey](https://github.com/aminskey) made their first contribution in [#303](https://github.com/arviz-devs/arviz-plots/pull/303)
* [@satwiksps](https://github.com/satwiksps) made their first contribution in [#365](https://github.com/arviz-devs/arviz-plots/pull/365)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v0.6.0...v0.7.0

[Changes][v0.7.0]


<a id="v0.6.0"></a>
# [v0.6.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v0.6.0) - 2025-06-18

## What's Changed

## New features
* Add plot_loo_pit by [@aloctavodia](https://github.com/aloctavodia) in [#190](https://github.com/arviz-devs/arviz-plots/pull/190)
* Added rug to lot_dist() by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#192](https://github.com/arviz-devs/arviz-plots/pull/192)
* Add plot_prior_posterior and rewrite plot_bf by [@aloctavodia](https://github.com/aloctavodia) in [#198](https://github.com/arviz-devs/arviz-plots/pull/198)
* Add plot_autocorr by [@suhaani-agarwal](https://github.com/suhaani-agarwal) in [#153](https://github.com/arviz-devs/arviz-plots/pull/153)
* Add plot_mcse by [@aloctavodia](https://github.com/aloctavodia) in [#211](https://github.com/arviz-devs/arviz-plots/pull/211)
* Add combine_plots, allowing to arrange a set of existing plots into a single chart by [@aloctavodia](https://github.com/aloctavodia) in [#207](https://github.com/arviz-devs/arviz-plots/pull/207)
* Add plot_ppc_tstat by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#210](https://github.com/arviz-devs/arviz-plots/pull/210)
* Add more tstats to plot_ppc_tstat by [@aloctavodia](https://github.com/aloctavodia) in [#217](https://github.com/arviz-devs/arviz-plots/pull/217)
* Add references to plot_ppc_dist by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#223](https://github.com/arviz-devs/arviz-plots/pull/223)
* Add PlotMatrix plotting manager class by [@OriolAbril](https://github.com/OriolAbril) in [#221](https://github.com/arviz-devs/arviz-plots/pull/221)
* Add savefig method to PlotCollection by [@aloctavodia](https://github.com/aloctavodia) in [#246](https://github.com/arviz-devs/arviz-plots/pull/246)
* Add plot_rank_dist by [@aloctavodia](https://github.com/aloctavodia) in [#253](https://github.com/arviz-devs/arviz-plots/pull/253)
* Add support multiple variables in plot_bf by [@aloctavodia](https://github.com/aloctavodia) in [#256](https://github.com/arviz-devs/arviz-plots/pull/256)
* Add function for plotting reference bands by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#258](https://github.com/arviz-devs/arviz-plots/pull/258)
* Add plot_pair_focus by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#276](https://github.com/arviz-devs/arviz-plots/pull/276)

## Maintenance and bug fixes
* Clean pit functions by [@aloctavodia](https://github.com/aloctavodia) in [#191](https://github.com/arviz-devs/arviz-plots/pull/191)
* Adds rule to select fewer ticks in sqrt scale for bokeh and plotly by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#189](https://github.com/arviz-devs/arviz-plots/pull/189)
* Show bf for null by [@aloctavodia](https://github.com/aloctavodia) in [#196](https://github.com/arviz-devs/arviz-plots/pull/196)
* Make rug defaults to False by [@aloctavodia](https://github.com/aloctavodia) in [#197](https://github.com/arviz-devs/arviz-plots/pull/197)
* Rootogram: do not plot observation by default for prior_predictive by [@aloctavodia](https://github.com/aloctavodia) in [#202](https://github.com/arviz-devs/arviz-plots/pull/202)
* Add group argument to plot_ppc_pava by [@aloctavodia](https://github.com/aloctavodia) in [#203](https://github.com/arviz-devs/arviz-plots/pull/203)
* Handles title spacing during creation of plot by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#199](https://github.com/arviz-devs/arviz-plots/pull/199)
* Rename plot modules by [@aloctavodia](https://github.com/aloctavodia) in [#205](https://github.com/arviz-devs/arviz-plots/pull/205)
* Add group argument loo_pit ppc_pit by [@aloctavodia](https://github.com/aloctavodia) in [#206](https://github.com/arviz-devs/arviz-plots/pull/206)
* Fixes shared x property for appropriate plots ( like rank plot, trace plot etc ) by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#208](https://github.com/arviz-devs/arviz-plots/pull/208)
* Add group argument to plot_prior_posterior by [@aloctavodia](https://github.com/aloctavodia) in [#209](https://github.com/arviz-devs/arviz-plots/pull/209)
* Small fixes to plot_prior_posterior by [@OriolAbril](https://github.com/OriolAbril) in [#216](https://github.com/arviz-devs/arviz-plots/pull/216)
* Add horizontal_align to annotate_xy by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#214](https://github.com/arviz-devs/arviz-plots/pull/214)
* Fix error plot_ppc_dist, generalize title ppc galery by [@aloctavodia](https://github.com/aloctavodia) in [#220](https://github.com/arviz-devs/arviz-plots/pull/220)
* Update labelled title to include text by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#222](https://github.com/arviz-devs/arviz-plots/pull/222)
* Allow prior predictive checks when observed_data group is not present by [@aloctavodia](https://github.com/aloctavodia) in [#226](https://github.com/arviz-devs/arviz-plots/pull/226)
* Fix bug plot_ppc_dist when passing references and add test by [@aloctavodia](https://github.com/aloctavodia) in [#228](https://github.com/arviz-devs/arviz-plots/pull/228)
* use scalar prob for quantile/tail ess by [@OriolAbril](https://github.com/OriolAbril) in [#240](https://github.com/arviz-devs/arviz-plots/pull/240)
* Use fill_between for  matplotlib histogram, instead of bar by [@aloctavodia](https://github.com/aloctavodia) in [#247](https://github.com/arviz-devs/arviz-plots/pull/247)
* Update add_reference_lines as a helper function by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#230](https://github.com/arviz-devs/arviz-plots/pull/230)
* Backend should be none by [@aloctavodia](https://github.com/aloctavodia) in [#251](https://github.com/arviz-devs/arviz-plots/pull/251)
* Improve publish workflow by [@OriolAbril](https://github.com/OriolAbril) in [#252](https://github.com/arviz-devs/arviz-plots/pull/252)
* Update ref_dim in add_reference_lines by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#254](https://github.com/arviz-devs/arviz-plots/pull/254)
* Explicit index support in PlotCollection.map by [@OriolAbril](https://github.com/OriolAbril) in [#241](https://github.com/arviz-devs/arviz-plots/pull/241)
* Add consistent legend support across backends by [@Advaitgaur004](https://github.com/Advaitgaur004) in [#115](https://github.com/arviz-devs/arviz-plots/pull/115)
* Fix cols definition plot_autocorr by [@aloctavodia](https://github.com/aloctavodia) in [#263](https://github.com/arviz-devs/arviz-plots/pull/263)
* rename add_reference_lines and reference_bands by [@aloctavodia](https://github.com/aloctavodia) in [#264](https://github.com/arviz-devs/arviz-plots/pull/264)
* psense_dist: Change order point-interval by [@aloctavodia](https://github.com/aloctavodia) in [#265](https://github.com/arviz-devs/arviz-plots/pull/265)
* Unify default value for `col_wrap` to 4 by [@aloctavodia](https://github.com/aloctavodia) in [#268](https://github.com/arviz-devs/arviz-plots/pull/268)
* Change batteries-included plots' call signature by [@aloctavodia](https://github.com/aloctavodia) in [#275](https://github.com/arviz-devs/arviz-plots/pull/275)
* update dim+sample_dims by [@aloctavodia](https://github.com/aloctavodia) in [#277](https://github.com/arviz-devs/arviz-plots/pull/277)
* Add tests plot_ppc_* by [@aloctavodia](https://github.com/aloctavodia) in [#280](https://github.com/arviz-devs/arviz-plots/pull/280)
* Add more tests by [@aloctavodia](https://github.com/aloctavodia) in [#281](https://github.com/arviz-devs/arviz-plots/pull/281)
* raise when extra keyword arguments make it to aes generation by [@OriolAbril](https://github.com/OriolAbril) in [#285](https://github.com/arviz-devs/arviz-plots/pull/285)
* More corrections in pair_focus_plot by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#282](https://github.com/arviz-devs/arviz-plots/pull/282)

## Documentation
* Improve documentation by [@aloctavodia](https://github.com/aloctavodia) in [#193](https://github.com/arviz-devs/arviz-plots/pull/193)
* Improve docs for PIT plots by [@AlexAndorra](https://github.com/AlexAndorra) in [#195](https://github.com/arviz-devs/arviz-plots/pull/195)
* Several documentation improvements by [@OriolAbril](https://github.com/OriolAbril) in [#215](https://github.com/arviz-devs/arviz-plots/pull/215)
* Docstring update in add_reference_lines by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#225](https://github.com/arviz-devs/arviz-plots/pull/225)
* Correct a typo: currenly -> currently by [@star1327p](https://github.com/star1327p) in [#233](https://github.com/arviz-devs/arviz-plots/pull/233)
* Clean gallery description for ppc plots by [@aloctavodia](https://github.com/aloctavodia) in [#232](https://github.com/arviz-devs/arviz-plots/pull/232)
* Make example less cluncky by [@aloctavodia](https://github.com/aloctavodia) in [#234](https://github.com/arviz-devs/arviz-plots/pull/234) 
* Add link to John K. Kruschke's Doing Bayesian Data Analysis book by [@star1327p](https://github.com/star1327p) in [#238](https://github.com/arviz-devs/arviz-plots/pull/238)
* Add more variation to distribution examples by [@aloctavodia](https://github.com/aloctavodia) in [#242](https://github.com/arviz-devs/arviz-plots/pull/242)
* Add style to docs by [@aloctavodia](https://github.com/aloctavodia) in [#248](https://github.com/arviz-devs/arviz-plots/pull/248)
* Link "batteries-included plots intro" page to Example Gallery by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#249](https://github.com/arviz-devs/arviz-plots/pull/249)
* Correct a typo: instatiates -> instantiates by [@star1327p](https://github.com/star1327p) in [#255](https://github.com/arviz-devs/arviz-plots/pull/255)
* Revise a cross-ref in docs.md by [@star1327p](https://github.com/star1327p) in [#260](https://github.com/arviz-devs/arviz-plots/pull/260)
* Fix references by [@aloctavodia](https://github.com/aloctavodia) in [#266](https://github.com/arviz-devs/arviz-plots/pull/266)
* fixes docstring and error statement in compare function by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#267](https://github.com/arviz-devs/arviz-plots/pull/267)
* Add overview/getting started tutorial by [@aloctavodia](https://github.com/aloctavodia) in [#269](https://github.com/arviz-devs/arviz-plots/pull/269)
* Improve tutorial notebooks by [@OriolAbril](https://github.com/OriolAbril) in [#261](https://github.com/arviz-devs/arviz-plots/pull/261)
* Proof of concept of explicit type hints for visuals, stats and aes_by_visuals by [@OriolAbril](https://github.com/OriolAbril) in [#283](https://github.com/arviz-devs/arviz-plots/pull/283)


## New Contributors
* [@AlexAndorra](https://github.com/AlexAndorra) made their first contribution in [#195](https://github.com/arviz-devs/arviz-plots/pull/195)
* [@suhaani-agarwal](https://github.com/suhaani-agarwal) made their first contribution in [#153](https://github.com/arviz-devs/arviz-plots/pull/153)
* [@rohanbabbar04](https://github.com/rohanbabbar04) made their first contribution in [#210](https://github.com/arviz-devs/arviz-plots/pull/210)
* [@star1327p](https://github.com/star1327p) made their first contribution in [#233](https://github.com/arviz-devs/arviz-plots/pull/233)
* [@Advaitgaur004](https://github.com/Advaitgaur004) made their first contribution in [#115](https://github.com/arviz-devs/arviz-plots/pull/115)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v0.5.0...v0.6.0

[Changes][v0.6.0]


<a id="v0.5.0"></a>
# [v0.5.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v0.5.0) - 2025-03-21

## What's Changed
* Randomized pit by [@aloctavodia](https://github.com/aloctavodia) in [#167](https://github.com/arviz-devs/arviz-plots/pull/167)
* Add missing visuals to docs by [@aloctavodia](https://github.com/aloctavodia) in [#168](https://github.com/arviz-devs/arviz-plots/pull/168)
* Make ecdf_line a step line by [@aloctavodia](https://github.com/aloctavodia) in [#169](https://github.com/arviz-devs/arviz-plots/pull/169)
* Properly wrap columns and reduce duplicated code by [@aloctavodia](https://github.com/aloctavodia) in [#170](https://github.com/arviz-devs/arviz-plots/pull/170)
* Added plot_bf() function for bayes_factor in arviz-plots by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#158](https://github.com/arviz-devs/arviz-plots/pull/158)
* Update utils.py by [@aloctavodia](https://github.com/aloctavodia) in [#171](https://github.com/arviz-devs/arviz-plots/pull/171)
* Add plot_rank by [@aloctavodia](https://github.com/aloctavodia) in [#172](https://github.com/arviz-devs/arviz-plots/pull/172)
* Add plot ecdf pit plot by [@aloctavodia](https://github.com/aloctavodia) in [#173](https://github.com/arviz-devs/arviz-plots/pull/173)
* fix regression bug plot_psense_quantities by [@aloctavodia](https://github.com/aloctavodia) in [#175](https://github.com/arviz-devs/arviz-plots/pull/175)
* Improve Data Generation & Plot Tests: by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#177](https://github.com/arviz-devs/arviz-plots/pull/177)
* Adds square root scale for bokeh and plotly by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#178](https://github.com/arviz-devs/arviz-plots/pull/178)
* Update plot_compare by [@aloctavodia](https://github.com/aloctavodia) in [#181](https://github.com/arviz-devs/arviz-plots/pull/181)
* plot_converge_dist: Add grouped argument by [@aloctavodia](https://github.com/aloctavodia) in [#182](https://github.com/arviz-devs/arviz-plots/pull/182)
* adds sqrt scale for yaxis in plotly by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#183](https://github.com/arviz-devs/arviz-plots/pull/183)
* Add coverage argument to pit plots by [@aloctavodia](https://github.com/aloctavodia) in [#185](https://github.com/arviz-devs/arviz-plots/pull/185)


## New Contributors
* [@github-actions](https://github.com/github-actions) made their first contribution in [#165](https://github.com/arviz-devs/arviz-plots/pull/165)
* [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) made their first contribution in [#158](https://github.com/arviz-devs/arviz-plots/pull/158)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v0.4.0...v0.5.0

[Changes][v0.5.0]


<a id="v0.4.0"></a>
# [v0.4.0](https://github.com/arviz-devs/arviz-plots/releases/tag/v0.4.0) - 2025-03-05

## What's Changed
* move out new_ds to arviz-stats by [@aloctavodia](https://github.com/aloctavodia) in [#102](https://github.com/arviz-devs/arviz-plots/pull/102)
* update version, dependencies and CI by [@OriolAbril](https://github.com/OriolAbril) in [#110](https://github.com/arviz-devs/arviz-plots/pull/110)
* Use DataTree class from xarray by [@OriolAbril](https://github.com/OriolAbril) in [#111](https://github.com/arviz-devs/arviz-plots/pull/111)
* Update pyproject.toml by [@OriolAbril](https://github.com/OriolAbril) in [#113](https://github.com/arviz-devs/arviz-plots/pull/113)
* Add energy plot by [@aloctavodia](https://github.com/aloctavodia) in [#108](https://github.com/arviz-devs/arviz-plots/pull/108)
* Add plot for distribution of convergence diagnostics by [@aloctavodia](https://github.com/aloctavodia) in [#105](https://github.com/arviz-devs/arviz-plots/pull/105)
* Add separated prior and likelihood groups by [@aloctavodia](https://github.com/aloctavodia) in [#117](https://github.com/arviz-devs/arviz-plots/pull/117)
* Add psense_quantities plot by [@aloctavodia](https://github.com/aloctavodia) in [#119](https://github.com/arviz-devs/arviz-plots/pull/119)
* Rename arviz-clean to arviz-variat by [@aloctavodia](https://github.com/aloctavodia) in [#120](https://github.com/arviz-devs/arviz-plots/pull/120)
* add cetrino and vibrant styles for plotly by [@aloctavodia](https://github.com/aloctavodia) in [#121](https://github.com/arviz-devs/arviz-plots/pull/121)
* psense: fix facetting and add xlabel by [@aloctavodia](https://github.com/aloctavodia) in [#123](https://github.com/arviz-devs/arviz-plots/pull/123)
* Add summary dictionary arguments by [@aloctavodia](https://github.com/aloctavodia) in [#125](https://github.com/arviz-devs/arviz-plots/pull/125)
* plotly: change format of title update in backend by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#124](https://github.com/arviz-devs/arviz-plots/pull/124)
* Update glossary.md by [@aloctavodia](https://github.com/aloctavodia) in [#126](https://github.com/arviz-devs/arviz-plots/pull/126)
* Add PAV-adjusted calibration plot by [@aloctavodia](https://github.com/aloctavodia) in [#127](https://github.com/arviz-devs/arviz-plots/pull/127)
* Upper bound plotly by [@aloctavodia](https://github.com/aloctavodia) in [#128](https://github.com/arviz-devs/arviz-plots/pull/128)
* Use isotonic function that works with datatrees by [@aloctavodia](https://github.com/aloctavodia) in [#131](https://github.com/arviz-devs/arviz-plots/pull/131)
* plot_pava_calibrarion: Add reference, fix xlabel by [@aloctavodia](https://github.com/aloctavodia) in [#132](https://github.com/arviz-devs/arviz-plots/pull/132)
* Fix bug when setting some plot_kwargs to false by [@aloctavodia](https://github.com/aloctavodia) in [#134](https://github.com/arviz-devs/arviz-plots/pull/134)
* Add citations by [@aloctavodia](https://github.com/aloctavodia) in [#135](https://github.com/arviz-devs/arviz-plots/pull/135)
* use <6 version of plotly for documentation and use latest for other purposes by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#136](https://github.com/arviz-devs/arviz-plots/pull/136)
* fix see also pava gallery by [@aloctavodia](https://github.com/aloctavodia) in [#137](https://github.com/arviz-devs/arviz-plots/pull/137)
* Add plot_ppc_dist by [@aloctavodia](https://github.com/aloctavodia) in [#138](https://github.com/arviz-devs/arviz-plots/pull/138)
* Add warning message for discrete data by [@aloctavodia](https://github.com/aloctavodia) in [#139](https://github.com/arviz-devs/arviz-plots/pull/139)
* rename plot_pava and minor fixes by [@aloctavodia](https://github.com/aloctavodia) in [#140](https://github.com/arviz-devs/arviz-plots/pull/140)
* Plotly: Fix excesive margins by [@aloctavodia](https://github.com/aloctavodia) in [#141](https://github.com/arviz-devs/arviz-plots/pull/141)
* add arviz-style for bokeh by [@aloctavodia](https://github.com/aloctavodia) in [#122](https://github.com/arviz-devs/arviz-plots/pull/122)
* Add Plot ppc rootogram by [@aloctavodia](https://github.com/aloctavodia) in [#142](https://github.com/arviz-devs/arviz-plots/pull/142)
* plot_ppc_rootogram: fix examples by [@aloctavodia](https://github.com/aloctavodia) in [#144](https://github.com/arviz-devs/arviz-plots/pull/144)
* Reorganize categories in the gallery by [@aloctavodia](https://github.com/aloctavodia) in [#145](https://github.com/arviz-devs/arviz-plots/pull/145)
* remove plots from titles by [@aloctavodia](https://github.com/aloctavodia) in [#146](https://github.com/arviz-devs/arviz-plots/pull/146)
* Consistence use of data_pairs, remove default markers from pava by [@aloctavodia](https://github.com/aloctavodia) in [#152](https://github.com/arviz-devs/arviz-plots/pull/152)
* added functionality of step histogram for all three backends by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#147](https://github.com/arviz-devs/arviz-plots/pull/147)
* Use continuous outcome for plot_ppc_dist example by [@aloctavodia](https://github.com/aloctavodia) in [#154](https://github.com/arviz-devs/arviz-plots/pull/154)
* add grid visual by [@aloctavodia](https://github.com/aloctavodia) in [#155](https://github.com/arviz-devs/arviz-plots/pull/155)
* Add plot_ppc_pit by [@aloctavodia](https://github.com/aloctavodia) in [#159](https://github.com/arviz-devs/arviz-plots/pull/159)
* plot_ppc_pava: Change default xlabel by [@aloctavodia](https://github.com/aloctavodia) in [#161](https://github.com/arviz-devs/arviz-plots/pull/161)

## New Contributors
* [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) made their first contribution in [#124](https://github.com/arviz-devs/arviz-plots/pull/124)

**Full Changelog**: https://github.com/arviz-devs/arviz-plots/compare/v0.3.0...v0.4.0

[Changes][v0.4.0]


[v1.4.0]: https://github.com/arviz-devs/arviz-plots/compare/v1.3.2...v1.4.0
[v1.3.2]: https://github.com/arviz-devs/arviz-plots/compare/v1.3.1...v1.3.2
[v1.3.1]: https://github.com/arviz-devs/arviz-plots/compare/v1.3.0...v1.3.1
[v1.3.0]: https://github.com/arviz-devs/arviz-plots/compare/v1.2.0...v1.3.0
[v1.2.0]: https://github.com/arviz-devs/arviz-plots/compare/v1.1.0...v1.2.0
[v1.1.0]: https://github.com/arviz-devs/arviz-plots/compare/v1.0.0...v1.1.0
[v1.0.0]: https://github.com/arviz-devs/arviz-plots/compare/v0.8.0...v1.0.0
[v0.8.0]: https://github.com/arviz-devs/arviz-plots/compare/v0.7.0...v0.8.0
[v0.7.0]: https://github.com/arviz-devs/arviz-plots/compare/v0.6.0...v0.7.0
[v0.6.0]: https://github.com/arviz-devs/arviz-plots/compare/v0.5.0...v0.6.0
[v0.5.0]: https://github.com/arviz-devs/arviz-plots/compare/v0.4.0...v0.5.0
[v0.4.0]: https://github.com/arviz-devs/arviz-plots/tree/v0.4.0

<!-- Generated by https://github.com/rhysd/changelog-from-release v3.9.1 -->
