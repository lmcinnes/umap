Performance
===========

For current runtime measurements and a discussion of how UMAP scales in
comparison with other maintained dimension reduction implementations, see
:doc:`benchmarking`.

The benchmark is generated from ``notebooks/benchmarking.ipynb`` and records
the package versions, thread configuration, dataset preparation, and estimator
settings used to produce the published results.

Nearest-neighbor backends
-------------------------

Building the nearest-neighbor graph is often the most expensive part of
fitting UMAP on large datasets. By default UMAP uses
`PyNNDescent <https://github.com/lmcinnes/pynndescent>`_. Version 0.6 can
optionally use `RINND <https://pypi.org/project/rinnd/>`_ instead, which
is often considerably faster:

.. code:: bash

    pip install "umap-learn[rinnd]"

The backend is selected with ``nearest_neighbor_backend``:

``"auto"`` (default)
    Use RINND when it is installed and every requirement below is met, and
    PyNNDescent otherwise. In ``"auto"`` mode RINND is only used for
    datasets with at least 4,096 samples; smaller datasets are handled
    exactly anyway unless ``force_approximation_algorithm=True``.

``"rinnd"``
    Require RINND. A ``ValueError`` explains which requirement is not met
    instead of falling back.

``"pynndescent"``
    Always use PyNNDescent.

RINND is used only when:

* ``compatibility_layout=False`` (the compatibility layout always uses
  PyNNDescent, so that results match earlier releases);
* RINND 0.3.1 or later is installed;
* the input is a two-dimensional NumPy array or a SciPy sparse matrix
  supported by the installed RINND. UMAP converts input to ``float32``
  automatically;
* the metric is one of the named metrics verified against PyNNDescent, such
  as ``"euclidean"``, ``"manhattan"``, ``"cosine"``, ``"correlation"``,
  ``"hamming"``, ``"jaccard"`` or ``"hellinger"`` (``"dot"`` is
  excluded), with no ``metric_kwds``; and
* ``n_neighbors`` is at least 2.

For dense Euclidean, squared Euclidean and cosine data, UMAP takes advantage
of progressive builds when available. RINND compares 8-bit representations
in the early rounds, then recomputes distances in float32. Below 8 features
UMAP keeps float32 throughout to avoid quantization ties.

* From 8 to 511 features, UMAP uses ``adaptive_handoff`` to let RINND decide
  when to switch to float32. On RINND 0.5.1 and 0.5.2, which lack this
  option, UMAP enables progressive builds from 64 features.
* From 512 features up, UMAP leaves precision selection to RINND. For
  progressive builds that support ``initial_single_pass_rounds``, UMAP
  limits retries in the first two rounds and resumes normal sampling
  afterward.

With these sampling options, UMAP sets ``max_candidates`` to
``n_neighbors`` bounded between 18 and 60, sets the convergence threshold
``delta`` to 0.01 and uses ``degree_weighting`` where available to favor
candidates selected less often. These settings trade some neighbor recall
for faster graph construction. The returned distances use the original
metric.

For dense cosine data, RINND normalizes rows while copying them into the
search index. When calling ``nearest_neighbors`` with ``graph_only=True``,
allow space for a temporary float32 copy of the input during construction,
even if the rows already have unit length.

RINND builds with sparse support handle graphs and queries directly on
sparse data. For sparse inputs, automatic mode uses PyNNDescent if RINND
lacks sparse support or the metric is ``"jensen_shannon"`` or
``"symmetric_kl"``. These two metrics use different smoothing in the two
libraries.

RINND honors ``n_jobs`` and, like the rest of the modern pipeline, gives
reproducible results with a fixed ``random_state`` while running in
parallel. Fitted models that used RINND support ``transform`` and
``update``. UMAP omits the native index when pickling a model and rebuilds
it the first time the reloaded model needs to query it.

