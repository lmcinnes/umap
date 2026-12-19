Release Notes
=============

Some notes on new features in various releases

Changes since 0.6.0
-------------------

* ``repulsion_method="weighted_fft"`` enables grid-based repulsion for Adam
  in 2D and 3D Euclidean layouts. Automatic interpolation uses quadratic
  in 2D and linear in 3D. The fitted ``fft_stats_`` attribute reports grid
  use and any fallback to sampled Adam. Seeded fits use a single worker
  for approximate neighbor search and a reproducible parallel layout.
  Sampled repulsion remains the default. See :doc:`optimizers`.
* With ``compatibility_layout=False``, UMAP tunes the optional RINND graph
  build for dense Euclidean and cosine data and uses RINND for supported
  sparse inputs when available. See :doc:`performance` for details.
* ``init_rescale`` gains ``"balance"``, which is now the default. The
  initialization is scaled to where the layout's attractive and repulsive
  forces do equal work on it, instead of to a target span that depends only
  on the number of points and ``repulsion_strength``. The scale is computed
  from the initialization itself, the graph, ``min_dist`` and ``spread``,
  ``repulsion_strength``, ``negative_sample_rate`` and the hard-negative
  window (see :mod:`umap.init_balance`), and ``init_scale_factor``
  multiplies it. The calculation takes a few milliseconds up to 100,000
  points and tens of milliseconds at several million. The previous rule
  remains available as ``init_rescale="isotropic"``, and is still used with
  a non-Euclidean ``output_metric``, with DensMAP and with
  ``optimizer="compatibility"``. This affects only the new pipeline
  (``compatibility_layout=False``).
* ``negative_selection_range`` now defaults to ``"auto"``, which sizes the
  hard-negative window from the data: 15% of the points, at least 1,000 and
  at most 100,000. Hard negatives are now used from about 2,000 points
  instead of only above 200,000, which improves neighbor preservation and
  reduces tearing on mid-sized datasets. The parameter also accepts an
  absolute count (int) or a fraction of the data (a float in (0, 1]; ``1.0``
  switches hard negatives off). This affects only the new pipeline
  (``compatibility_layout=False``); the compatibility layout and DensMAP are
  unchanged.
* The new pipeline's Adam layout is substantially faster, most of all on
  large datasets, and uses less memory. On an Apple M2 Max the layout is
  about 1.6x faster at 70,000 points, 2x at 700,000 and 4-6x at 2-7 million;
  on a 2-socket, 32-core Intel Xeon it is about 1.9x faster at 2 million
  points and 2.7x at 7 million, where the memory it adds drops by about
  2 GB. Vertices are renumbered from the graph for memory locality, the
  sampling schedule is computed rather than stored, memory reads are
  prefetched, and the per-epoch projection that orders hard negatives is
  computed and sorted in parallel without calling BLAS.
* Recursive initialization is faster: its coarse layouts run their whole
  epoch loop in compiled code, the anchor PCA avoids threaded BLAS calls
  when an OpenBLAS, MKL or BLIS pool would keep spinning, and coarse levels
  no longer cap the thread count. Together with the layout changes, full
  fits from precomputed nearest neighbors are 1.5-2.2x faster on the Intel
  machine (70,000 to 7 million points).
* Negative samples are now spread evenly over each point's window (they
  used to cluster in a small part of it), so layouts of the new pipeline
  differ slightly from earlier versions: with the window default above,
  neighbor preservation and label accuracy are at least as high; tearing
  is similar on most datasets, up to about 10% higher on some mid-sized
  ones, and lower on millions of points.
* With ``compatibility_layout=False``, ``smooth_knn_dist`` finds each
  point's bandwidth with a safeguarded Newton iteration instead of a binary
  search. It needs about a third as many iterations, so this step runs
  1.3-1.7x faster, and the bandwidths agree with the old method to within
  its convergence tolerance. The compatibility layout still uses the
  original binary search, so its results are unchanged.

What's new in 0.6
-----------------

0.6 introduces a new nearest-neighbor, initialization and layout-optimization
pipeline. This is a transition release: it keeps the established (0.5.x)
behavior by default while making the new pipeline available for evaluation. A
future release will make the new pipeline -- recursive initialization with the
Adam optimizer -- the default.

Defaults, compatibility and migration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``compatibility_layout`` now defaults to ``None``. When it is not set, UMAP
  uses the 0.5.x pipeline and emits a ``FutureWarning`` that the default will
  change to ``False``. Set ``compatibility_layout=True`` to keep the current
  behavior (and silence the warning), or ``compatibility_layout=False`` to use
  the new pipeline now. Selecting ``optimizer="adam"`` or
  ``optimizer="momentum"`` without setting ``compatibility_layout`` also opts
  in to the new pipeline. Combining ``compatibility_layout=True`` with a modern
  optimizer raises a ``ValueError``.
* With a fixed ``random_state``, ``compatibility_layout=True`` reproduces the
  final 0.5.x code line bit-for-bit -- embeddings, ``transform``,
  ``inverse_transform``, DensMAP radii and AlignedUMAP -- given the same
  platform and dependency versions. That reference includes the 0.5.x bug
  fixes listed below, so a few configurations differ from 0.5.12 itself; see
  :doc:`reproducibility`.
* ``init`` now defaults to ``"auto"``, which resolves to ``"spectral"`` under
  the compatibility layout and ``"recursive"`` otherwise. Resolved values are
  stored privately, so ``get_params`` and ``sklearn.base.clone`` round-trip
  the parameters as given.
* Models pickled with umap-learn 0.5.x can be loaded, and continue to use the
  compatibility pipeline for ``transform``, ``inverse_transform`` and
  ``update``.
* The public functions ``nearest_neighbors``, ``fuzzy_simplicial_set``,
  ``simplicial_set_embedding`` and the spectral layout functions keep their
  0.5.x behavior by default; pass ``compatibility_layout=False`` to use the
  new pipeline.
* AlignedUMAP accepts ``compatibility_layout`` with the same default and
  warning, and now has a full parameter docstring.

The new pipeline (``compatibility_layout=False``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* New layout optimizers ``optimizer="adam"`` (the default for the new
  pipeline) and ``optimizer="momentum"``. The original immediate-update
  optimizer is available as ``optimizer="compatibility"``.
* Adam and momentum give reproducible results with a fixed ``random_state``
  while still optimizing in parallel, for fitting, ``transform`` and DensMAP.
* Optimizer selection is independent of DensMAP: combine ``densmap=True``
  with ``optimizer="adam"`` or ``optimizer="momentum"``. The development-only
  names ``densmap_adam``, ``densmap_momentum`` and ``standard`` are rejected.
* ``init="recursive"`` adds a hierarchical label-propagation initialization
  that recursively coarsens the fuzzy graph, lays out the small graph, and
  expands the result. ``recursive_coarsening_ratio`` (2, 3 or 4; 4 is fastest)
  controls how gradually this happens. ``coarse_layout_weights``,
  ``coarsen_on_layout_weights`` and ``recursive_init_kwds`` provide advanced
  control.
* ``init_rescale`` (``"isotropic"``, ``"per_axis"`` or ``"graph_edge"``) and
  ``init_scale_factor`` control how the initialization is centered and scaled
  before optimization.
* Hard-negative sampling controls for the modern kernels:
  ``negative_selection_range``, ``negative_sample_scale``,
  ``negative_sample_scale_adaptation_samples`` and
  ``exclude_graph_neighbors``. See :doc:`optimizers` for where each applies.
* Faster nearest-neighbor descent settings and a parallel sparse kernel for
  the fuzzy union/intersection.
* Optional `RINND <https://pypi.org/project/rinnd/>`_ backend for building the
  nearest-neighbor graph (``pip install umap-learn[rinnd]``), selected with
  ``nearest_neighbor_backend`` (``"auto"``, ``"rinnd"`` or
  ``"pynndescent"``). See :doc:`performance` for the requirements.
* A new tutorial, :doc:`large_datasets`, walks through these choices on
  three million arXiv papers.

Other improvements
~~~~~~~~~~~~~~~~~~

* ``inverse_transform`` validates the embedding dimension. For queries outside
  the embedding's convex hull it warns and extrapolates from the nearest
  embedded point, instead of silently using an unrelated simplex.
* Fitting with the default ``unique=False`` no longer copies or reindexes the
  data.
* The input fingerprint used to recognise ``transform`` of the training data
  is computed with a parallel BLAKE2 hash.
* The input dtype is preserved in ``transform`` and ``fit_transform`` output.
* Lower peak memory in fit and transform, and faster component layout,
  breadth-first search, k-nearest-neighbor selection, DensMAP density
  computation and AlignedUMAP relation handling.
* Type checkers can use the bundled ``py.typed`` marker.
* UMAP now requires NumPy 2.0 or later (with SciPy 1.13, Numba 0.60 and
  PyNNDescent 0.7 or later) and supports Python 3.10 to 3.14. On Python
  3.14 the optional TensorFlow (ParametricUMAP) and RINND dependencies do not
  yet provide wheels.

Bug fixes since 0.5.12
~~~~~~~~~~~~~~~~~~~~~~

* Layout optimization no longer uses fast-math settings that could produce
  NaN embeddings (#1228).
* ``smooth_knn_dist`` no longer gives an infinite sigma for points with a
  disconnected neighbor.
* Stable tie-breaking in ``fast_knn_indices`` is restored.
* Spectral initialization works for graphs with at most ``n_components + 1``
  nodes.
* ``transform`` and ``inverse_transform`` work when ``n_epochs`` is a list;
  ``transform`` matches the sparsity of the fitted data and accepts
  precomputed distances when fitting used nearest-neighbor descent.
* ``update`` initialisation no longer divides by zero.
* ``csr_unique`` handles sparse rows that all have the same number of
  non-zeros, and empty unions no longer mutate sparse inputs.
* Gradients are fixed for the Gaussian energy and symmetric KL metrics;
  Hellinger distances no longer produce NaN for proportional inputs;
  ``symmetric_kl`` no longer mutates its inputs; named special metrics respect
  their keyword arguments.
* AlignedUMAP supports per-model ``n_epochs``, and ``update`` no longer
  mutates the caller's relations or parameters.
* ParametricUMAP no longer produces NaN gradients under XLA.
* Fixes to ``trustworthiness_vector``, plot diagnostics for small datasets,
  and plotting with hex background colours.

What's new in 0.5
-----------------

* ParametricUMAP learns embeddings with neural networks.
* AlignedUMAP can align multiple embeddings using relations between datasets.
* DensMAP can preserve local density information in embeddings.
* UMAP now depends on PyNNDescent, but has faster more parallel performance as a result.
* UMAP now supports an ``update`` method to add new data and retrain.
* Various performance improvements and bug fixes.
* Additional plotting support, including text searching in interactive plots.
* Support for "maximal distances" in neighbor graphs.

What's new in 0.4
-----------------

* Inverse transform method. Generate points in the original space corresponding to points in embedded space. (Thanks to Joseph Courtney)
* Different embedding spaces. Support for embedding to a variety of different spaces other than Euclidean. (Thanks to Joseph Courtney)
* New metrics, including Hellinger distance for sparse count data.
* New discrete/label metrics, including hierarchical categories, counts, ordinal data, and string edit distance.
* Support for parallelism in neighbor search and layout optimization. (Thanks to Tom White)
* Support for alternative methods to handling duplicated data samples. (Thanks to John Healy)
* New plotting methods for fast and easy plots.
* Initial support for dataframe embedding -- still experimental, but worth trying.
* Support for transform methods with sparse data.
* Multithreading support when no random seed is set.


What's new in 0.3
-----------------

* Supervised and semi-supervised dimension reduction. Support for using labels or partial labels for dimension reduction.
* Transform method. Support for adding new unseen points to an existing embedding.
* Performance improvements.


What's new in 0.2
-----------------

* A new layout algorithm that handles large datasets (more) correctly.
* Performance improvements.
