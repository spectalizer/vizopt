## Next

* visuals in example gallery

* An introspection module: visualizing vizopt
    * layered graph diagram of class inheritance
    * treemap etc.

* clean clean clean

* tests including the notebooks

* a bit of noise to separate overlapping points at first (or more generally some "annealing")

* adjust readme

* LogSumExp etc. for smoother collision losses: how generally?

* tests, test coverage etc.

* random initialization more systematic

* scaling, relative coordinates etc.: we now have some scaling mechanism but this is not widely used



* Raster-based Euler is the nicest but slowest
How can we make it faster? Initialization from circle-based? Hyperparameter optimization? Other ideas?

* New templates
    * tree layout optimization

* treemap module should be in a folder with other non-optimization heuristics useful for initialization and comparison

* VizOptimizers non-jaxopt (MILP etc.)


### Cartograms

Mosaic (`mosaic.py`)

* thin arms: Greece reaches for Turkey along Bulgaria's border in the Olympic golds map. `compactness` only counts outline length, so penalize narrow parts directly, or lower `border_weight`

* several pieces per region: only the largest part is kept, so Sicily, Sardinia, Zealand and Northern Ireland merge into their mainland. Give each large enough island its own tile count (by area, like `uniform_density`), and treat it as a region of its own while moving tiles

* keep proportions while moving tiles: only the guiding map has a `proportions` term, and with few tiles (Nobel) the tile moves add distortion of their own

* polish at the end: swap tiles between regions as long as the energy goes down, also when all borders are right

* regions that float free although they should touch (Turkey in the Nobel map): moving a whole region might work better than growing an arm

* microstates: the minimum of one tile overstates them. Option to leave out regions below some value?

* speed: computing the exact distance from every cell to every outline took most of the time on the population map (profiled before borders and hexagons were added). Exact values are only needed near the outlines

* color tiles individually, e.g. Nobel laureates by prize category

* it is not a `VizOptimizer`, so it has no scene, SVG export or animation (e.g. of the tile moves)

Continuous (`ContinuousCartogramOptimizer`)

* very uneven values (Nobel, Olympic golds) leave the areas 14-27% off on average without the `proportions` term, 19-31% with weight 4. Try a finer grid, more iterations, or ramping up the `proportions` weight

* a high `proportions` weight makes some neighbors worse (Austria gets too wide on the population map): weights per region?

Other

* power diagrams (semi-discrete optimal transport) as an alternative way to a mosaic: exact tile counts by construction, with the sites as optimization variables

* world maps: the data scripts already count Nobel laureates and Olympic golds worldwide, but there are only outlines for Europe

* `vizopt.datasets`: the data scripts are not in the PyPI package. Move the reusable parts there (e.g. `europe_population(year=2025)`, returning the table and outlines instead of writing files, with a per-user download cache) and keep the scripts as thin wrappers. First Europe population and outlines, perhaps transit travel times (then declare scipy as a dependency); Nobel and Olympic data can stay in `scripts/`


## In the long run

* Template to D3js

* Template to D3js, with user allowed to drag objects and interact with the optimization procedure...

## Done

* refactor all templates to use VizOptimizer

* Remove all double backticks from all docstrings