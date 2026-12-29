# Roadmap

What mathematicskit does not do yet. Items 1 to 3 are in priority
order. Item 4 was added later and keeps their numbers: it ranks third,
after items 1 and 2 and before the upkeep of item 3.

mathematicskit covers 18 domains, with 15 to 27 history breakthroughs
per domain, each with its own gallery example (350 in all), and a
release is a tag push. Its first weak points are elsewhere: nothing is
shaped for the instructors the README addresses (item 1), and the
public API is not yet consistent enough to freeze (item 2). Item 3 is
small upkeep. Item 4 is the mathematics itself: each domain was audited
against the textbooks of the course it serves, which found 24 topics an
instructor would look for and not find, and three candidate domains
that need a decision. One exception to its rank: a domain's tasks in
4.1-4.12 come before that domain's exercise set (1.3), so that the
exercises cover the core of the course.

Each task below is independent and sized for one prompt: it says what
to change, where, and when it is done. Where a task needs another one
first, it says so. The project conventions apply to all of them: call
numpy/scipy where they implement the algorithm and hand-roll only what
they don't, NumPy-style docstrings citing the source, tests against
closed-form results, `mypy` clean, working without numba, and a history
breakthrough with its own gallery example for every new classic result.
A task that changes the public API adds a CHANGELOG entry.

## 1. Course material for instructors

**Why.** The README offers instructors material "ready to hand out",
but a gallery example is a worked answer, not an exercise, and nothing
tells an instructor which examples fit which course.

**Now.** Five cross-domain tutorials in `docs/source/tutorials/` and
350 gallery examples, downloadable as notebooks. No exercises. The
tutorials are not executed: their code is in `.. code-block::` with the
output pasted in comments, so an API change breaks them silently, the
very failure the exercises are meant to avoid.

**Decisions.**
- Executable docs code (tutorials, exercises, solutions) uses
  `.. testcode::`/`.. testoutput::` from `sphinx.ext.doctest`, which is
  already in `conf.py`, and runs under `make doctest` with the gallery
  switched off (`SPHINXOPTS="-D plot_gallery=0"`), so the check takes
  seconds, not the gallery's twelve minutes. No new dependency.
- Solutions go on a separate page per domain
  (`docs/source/exercises/<domain>_solutions.rst`), not in dropdowns on
  the exercise page: a collapsed dropdown is one click away for a
  student, so a page with dropdowns cannot be handed out. The exercise
  page is the handout; the solutions page is the instructor's.
- Each exercise is built on one gallery example and links to it: change
  a parameter, predict the result, check it with mathematicskit.

**Tasks.**

**1.1 Execute the tutorials.** Convert the code in the five
`docs/source/tutorials/*.rst` from `code-block` to
`testcode`/`testoutput` (with `:options: +NORMALIZE_WHITESPACE` or
rounded prints where floats vary by platform), and add a
`make doctest SPHINXOPTS="-D plot_gallery=0"` step to
`.github/workflows/docs.yml`. Fix whatever the run shows has drifted.
Done when the step passes and changing a printed value in a tutorial
makes it fail.

**1.2 Exercise template and first two sets.** Create
`docs/source/exercises/index.rst` (reachable from the homepage), and
exercise and solution pages for `numerical_analysis` and `linalg`, seven problems each, following the decisions above. Add
an "Exercises" subsection to `CONTRIBUTING.md` describing the format,
so later sets copy it. Done when both sets build, their solutions pass
`make doctest`, and each problem links to its gallery example.

**1.3 Exercise set for one more domain** (repeat per domain, one per
prompt, after 1.2): five to ten problems with solutions in the format
of 1.2, for one of `ode_dynamics`, `optimization`, `probability`,
`statistics`, `calculus`, `pde`, `number_theory`, `graph_theory`,
`combinatorics`, `complex_analysis`, `special_functions`,
`fractals_chaos`, `geometry`, `abstract_algebra`,
`information_theory`, `topology` (roughly the order of how often each
is taught). Done when the set builds, passes `make doctest`, and is
listed in `exercises/index.rst`.

**1.4 Course paths.** A page `docs/source/tutorials/course_paths.rst`
mapping existing gallery examples onto three one-semester courses
(numerical methods, discrete mathematics, dynamical systems and chaos),
week by week, with the history page and (once they exist) exercise set
for each week. No new code. Done when every linked example exists and
the page is reachable from the homepage.

**1.5 "Fourier everywhere" tutorial**, in the style of
`eigenvalues_everywhere.rst` and executed as in 1.1: the FFT in
`special_functions`, spectral methods in `pde`, filters and convolution
in `special_functions`. Done when it passes `make doctest` and is in
the tutorials index.

**1.6 "Fixed points everywhere" tutorial**, likewise: fixed-point
iteration and Newton in `numerical_analysis`, the logistic map's cobweb
in `ode_dynamics`, a Markov chain's stationary distribution in
`probability`, and Brouwer/Sperner in `topology`. PageRank only if it
can be built from `graph_theory` and `probability` as they stand;
otherwise it is a new classic and needs its own breakthrough and
example.

## 2. On the way to 1.0

1.0 freezes the public API (see `CONTRIBUTING.md`), and the policy
there requires a deprecated name to keep working, with a warning, for
at least one minor release. So the renames below ship in 0.7.0, and
1.0 comes no earlier than the minor release after it.

**1.0 is ready when** the conventions of 2.1 are written and followed,
the docs and examples use public import paths only (2.3), deprecations
have been out for one minor release, coverage is gated in CI (2.6),
and the dependency floors are tested (2.9). Benchmarks (2.8) and typing
(2.10) are worth doing but don't block it.

**Now.** The API grew domain by domain, and the names show it
(counted over the package, tests excluded):
- random state: `seed` in 79 signatures, `rng` in 36, `random_state`
  in 3;
- iteration caps: `max_iter` 75, against `maxiter` 2, `n_iterations` 2
  and `max_steps` 1 (`n_iter` 13 is a fixed count, a different thing);
- result fields: `iterations: int` and `converged: bool` dominate, but
  `optimization` and `integrators.collocation_bvp` also use
  `success`, `fractals_chaos` uses `n_iterations` and an
  `iterations` that is an array of escape counts;
- result dataclasses mostly end in `Result`, but 15 don't
  (`PDESolution`, `OdeTrajectory`, `PersistenceDiagram`, ...);
- `visualizers` are in no `__all__`, so by `CONTRIBUTING.md`'s own
  definition they are not public, yet the README's quick start imports
  `plot_convergence_history` from one, and every `animate_*` lives
  there;
- the docs and history pages cite internal paths
  (`mathematicskit.<domain>.systems/core/utils...`) 636 times, so an
  internal move after 1.0 would break them all.

**Proposed conventions** (2.1 writes them down; 2.2-2.4 apply them):
- random state: `rng`, accepting `int | numpy.random.Generator | None`
  (SPEC 7, which numpy and scipy follow);
- a cap on iterations is `max_iter`; a fixed number of steps is
  `n_iter`; tolerances are `tol` (or `atol`/`rtol` when both apply);
- iterative results carry `converged: bool` and `iterations: int`;
- a result dataclass is named `<Thing>Result`, except value objects
  that are the mathematics itself (`PersistenceDiagram`, `PrefixCode`,
  `Filtration`), which keep their names;
- `mathematicskit.<domain>.visualizers` is public, with its own
  `__all__`.

**Tasks.**

**2.1 Write the API conventions.** Add an "API conventions" section to
`CONTRIBUTING.md` with the proposed conventions above (adjusting them
if the code shows a good reason), including that `visualizers` modules
are public, and give each `visualizers/__init__.py` an `__all__`. Add a
test in `mathematicskit/tests/` that every name in every subpackage's
and visualizers module's `__all__` resolves. Done when the test passes
and the policy section and the conventions agree.

**2.2 One name for the random state.** Rename `seed` and
`random_state` to `rng` across the package, normalizing with
`numpy.random.default_rng`. The old keyword keeps working for one minor
release with a `DeprecationWarning` naming `rng`, through one shared
helper (e.g. in `mathematicskit/_deprecation.py`), not 82 copies.
Update examples, doctests and docs to `rng`. Done when the full suite,
doctests and docs pass with mathematicskit's own `DeprecationWarning`s
turned into errors, and a test shows the old keyword still works and
warns.

**2.3 Public paths in the docs.** Replace every
`mathematicskit.<domain>.(systems|core|utils).…` reference in
`docs/source/` and `examples/` with its public path
(`mathematicskit.<domain>.<name>`); export from `__all__` anything
cited that isn't exported yet. Add a check (a test or a `docs.yml`
step) that fails on such a path. Done when the check passes and the
docs build without warnings.

**2.4 Iteration parameters and result fields.** Apply the conventions
to the outliers: `maxiter`, `n_iterations`, `max_steps` parameters;
`success` and `n_iterations` result fields; the `fractals_chaos` array
called `iterations` (e.g. `escape_counts`). Deprecate the old names
(keyword via the 2.2 helper, or a warning property on the dataclass).
Done when a test asserts that every iterative result class has
`converged` and `iterations`.

**2.5 Result dataclass names.** Rename the dataclasses that the
conventions say should end in `Result` (`OdeTrajectory`, `PDESolution`,
`EllipticSolution`, ...), keeping the old name as a deprecated alias.
Done when the old names still import and warn.

**2.6 Coverage gated in CI.** The README's 99% counts the test files;
the package itself is at 98%, and no single CI job sees all of it,
because coverage can't trace `@njit` bodies. Have both test jobs upload
their `.coverage` data, combine them in a new job, and fail it under
98%. Drop the "100%" target: per the conventions, visualizers are
smoke-tested, not covered line by line. Done when the job fails on a PR
that adds an untested branch.

**2.7 Raise the weakest subpackages' coverage** to at least 98%,
excluding visualizers: `calculus` (93%), `linalg` (94%),
`numerical_analysis` and `combinatorics` (96%), `abstract_algebra`
(97%). Tests against closed-form results, not line-touching; a branch
that can't be reached gets removed, not a `pragma`. One subpackage per
prompt is fine. Update the README table.

**2.8 Benchmarks for the numba kernels.** A script
(`benchmarks/numba_kernels.py`) that times the `fractals_chaos`, `pde`
and `integrators` kernels with numba and with `NUMBA_DISABLE_JIT=1`,
and also the five slowest gallery examples without numba, since that
is what a JupyterLite user runs. Put the numbers in the README next to
"same results, slower". If a gallery example takes more than about a
minute without numba, list it as a follow-up (smaller grid in the
browser) rather than fixing it here.

**2.9 Test the dependency floors.** `pyproject.toml` promises
`numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.6`, but CI installs only
the latest. Add a CI job on Python 3.10 pinned to those versions. Fix
what breaks, or raise a floor and say so in the CHANGELOG. Done when
the job passes.

**2.10 Typing that matches "Typing :: Typed".** `check_untyped_defs`
is off, so unannotated bodies are not checked. Turn it on and fix the
fallout, or, if that is too large, run `pyright --verifytypes
mathematicskit` in CI and annotate every public signature it reports
as incomplete. Done when the chosen check is blocking.

**2.11 Gate the release on the tests.** `release.yml` publishes a tag
to PyPI without running any test, so a tag on a broken commit ships.
Add a test job (one Python, with numba, plus doctests) that `build`
needs. Done when a tag on a failing commit stops before `publish`.

## 3. Upkeep

Small, independent, any time.

**3.1 Stale contributor docs.** `CLAUDE.md` and `CONTRIBUTING.md` say
CI runs Python 3.10-3.14; it runs 3.10-3.15. `CLAUDE.md` says releases
publish "when a GitHub release is published"; they publish on a tag
push. Bring both in line with the workflows.

**3.2 Fail the docs build on warnings.** The last docs build had no
warnings, so `-W --keep-going` in `docs.yml` and `release.yml` costs
nothing now and keeps it so. Add a weekly scheduled `make linkcheck`
(the history pages cite many DOIs and external pages), allowed to fail
without blocking PRs.

**3.3 Dependabot for GitHub Actions.** Add `.github/dependabot.yml`
for the `github-actions` ecosystem, monthly. The actions are pinned to
major versions, and `codecov/codecov-action@v4` already has a
successor.

**3.4 Use Hypothesis or drop it.** `hypothesis` is in the `test` extra
but no test imports it. Add property tests where they find what
closed-form tests miss: encode/decode round trips in
`information_theory` (Huffman, arithmetic, LZ78, Hamming), the extended
Euclidean algorithm, CRT and modular inverses in `number_theory`, field
axioms in `abstract_algebra`'s `GF(p^n)`. If that is not worth it,
remove the dependency.

**3.5 Issue templates.** `.github/ISSUE_TEMPLATE/` with a mathematics
bug form (the formula or reference expected, the discrepancy, as
`CONTRIBUTING.md` asks) and a course-material form for instructors,
so feedback on item 1 has somewhere to go.

## 4. Mathematics the domains cannot do yet

**Why.** Each domain's breakthroughs were chosen to tell the field's
history, and no domain had been checked against the course it serves.
An instructor who opens `calculus` for a multivariable course, or
`linalg` for the week on the four subspaces, finds nothing to run. The
exercise sets and course paths of item 1 inherit the same holes.

**Now.** Each domain's `__all__`, history page and gallery were
compared with two standard textbooks for its course. Every candidate
was then searched for, under other names and in neighbouring domains
and `integrators`, in `mathematicskit/`, `examples/`, the history
pages, the tutorials, the Done section and CHANGELOG.md. A gap is
listed only if the topic is a chapter of the course, has something to
compute or draw, and the domain cannot do it today.

| Domain | Compared with | Tasks |
|---|---|---|
| `abstract_algebra` | Gallian, *Contemporary Abstract Algebra*; Dummit and Foote, *Abstract Algebra* | 4.10, 4.11 |
| `calculus` | Stewart, *Calculus: Early Transcendentals*; Hass, Heil and Weir, *Thomas' Calculus* | 4.1, 4.2 |
| `combinatorics` | Brualdi, *Introductory Combinatorics*; Tucker, *Applied Combinatorics* | 4.4 |
| `complex_analysis` | Brown and Churchill, *Complex Variables and Applications*; Saff and Snider, *Fundamentals of Complex Analysis* | 4.15 |
| `fractals_chaos` | Peitgen, Jürgens and Saupe, *Chaos and Fractals*; Falconer, *Fractal Geometry* | 4.24 |
| `geometry` | Greenberg, *Euclidean and Non-Euclidean Geometries*; do Carmo, *Differential Geometry of Curves and Surfaces*; de Berg et al., *Computational Geometry* (the domain serves three courses) | 4.21, 4.22 |
| `graph_theory` | West, *Introduction to Graph Theory*; Cormen et al., *Introduction to Algorithms* (graph chapters) | 4.9, 4.19 |
| `information_theory` | Cover and Thomas, *Elements of Information Theory*; MacKay, *Information Theory, Inference, and Learning Algorithms* | 4.23 |
| `linalg` | Strang, *Introduction to Linear Algebra*; Trefethen and Bau, *Numerical Linear Algebra* | 4.3, 4.18 |
| `number_theory` | Rosen, *Elementary Number Theory*; Hardy and Wright, *An Introduction to the Theory of Numbers* | 4.8 |
| `numerical_analysis` | Burden and Faires, *Numerical Analysis*; Sauer, *Numerical Analysis* | none: complete |
| `ode_dynamics` | Boyce and DiPrima, *Elementary Differential Equations and Boundary Value Problems*; Strogatz, *Nonlinear Dynamics and Chaos* | 4.12 |
| `optimization` | Nocedal and Wright, *Numerical Optimization*; Boyd and Vandenberghe, *Convex Optimization* | 4.14 |
| `pde` | Strauss, *Partial Differential Equations*; Haberman, *Applied Partial Differential Equations* | 4.16 |
| `probability` | Ross, *A First Course in Probability*; Grimmett and Stirzaker, *Probability and Random Processes* | 4.5, 4.17 |
| `special_functions` | Olver et al., *NIST Digital Library of Mathematical Functions*; Arfken, Weber and Harris, *Mathematical Methods for Physicists* | 4.13, 4.20 |
| `statistics` | DeGroot and Schervish, *Probability and Statistics*; Wasserman, *All of Statistics* | 4.6, 4.7 |
| `topology` | Hatcher, *Algebraic Topology*; Edelsbrunner and Harer, *Computational Topology* | none: complete |

**How to read the tasks.**
- They are ranked. 4.1-4.12 are core syllabus: a chapter every
  instructor of the course teaches, of which the domain has nothing.
  4.13-4.24 are standard chapters that most courses reach.
- New code follows the conventions proposed in item 2 (`rng`,
  `max_iter`, `<Thing>Result`, `converged` and `iterations`), so that
  2.2-2.5 have nothing to rename in it.
- A task is done when its names are in the domain's `__all__`, the
  tests named in it pass, each breakthrough is on the domain's history
  page with its own example linked by `minigallery`, CHANGELOG.md has
  an entry, and the counts in this file's opening paragraph and last
  table and in the README are updated.
- **What is verified.** Reference values without a mark were recomputed
  with numpy, scipy or sympy during the audit. Chapter numbers without
  a mark were read in a published table of contents. Every date,
  attribution and citation of a paper is from memory: the audit checked
  tables of contents and values, not the history. † marks what I am
  least sure of, and the chapter numbers and published values I could
  not read. The session that implements a task checks all of them
  against the primary source before they reach a docstring or a history
  page.

**Tasks: core syllabus.**

**4.1 Multiple integrals** (`calculus`). Thomas ch. 14 "Multiple
Integrals" (15th ed.), Stewart ch. 15†. The domain integrates in one
variable only. Add `calculus/systems/multiple_integrals.py`:
`double_integral` and `triple_integral`, wrapping
`scipy.integrate.dblquad` and `tplquad` and returning the existing
`QuadratureResult`; `polar_double_integral` (the Jacobian `r`); and a
hand-rolled `midpoint_double_sum`, the 2D Riemann sum, since the sum is
the lesson. Tests: the integral of `exp(-(x²+y²))` over the plane is π;
the unit ball has volume 4π/3; `∫₀¹∫₀ˣ xy dy dx = 1/8` in either order
(Fubini); the cardioid `r = 1 + cos θ` has area 3π/2; the midpoint sum
converges at order 2. Breakthrough: 1769-1907, Euler's double
integrals† and Fubini's theorem. Example:
`examples/calculus/multiple_integrals/plot_01_fubini_iterated_integrals.py`,
the Gaussian integral squared and turned to polar coordinates.

**4.2 Line integrals and the integral theorems** (`calculus`). Thomas
ch. 15 "Integrals and Vector Fields" (15th ed.), Stewart ch. 16†.
Nothing in the package computes a line integral of a vector field, a
divergence or a curl (`complex_analysis.contour_integral` is the
complex case). Add `calculus/systems/vector_calculus.py`: `divergence`
and `curl` (built on the existing `central_difference`),
`line_integral` and `flux_integral` (parametrize, then
`scipy.integrate.quad` or 4.1's `double_integral` if it exists), and
`green_theorem`, returning a `GreenTheoremResult` with both sides.
Tests: the circulation of `(-y, x)/2` round an ellipse is its area πab,
and round a polygon agrees with `geometry.polygon_area`; a gradient
field gives `φ(B) - φ(A)` on two different paths; the flux of
`(x, y, z)` through the unit sphere is 4π; the circulation of
`(-y, x, 0)` round the unit circle is 2π, the flux of its curl
`(0, 0, 2)`. Two breakthroughs, each with its example in
`examples/calculus/vector_calculus/`: 1828, Green's theorem† (Green's
*Essay*; the planar statement is Cauchy's, 1846†), shown as a
planimeter measuring an area by walking its boundary; and 1813-1854,
Gauss, Ostrogradsky and Stokes†, the divergence and curl theorems.

**4.3 Row reduction and the four fundamental subspaces** (`linalg`).
Strang ch. 3† (the chapter on vector spaces and subspaces). The domain
has every factorization and no `rref`, rank, null space or column
space. Add `linalg/systems/subspaces.py`: `rref`, a hand-rolled
Gauss-Jordan elimination with partial pivoting (numpy and scipy have
none, and the elimination steps are the lesson), returning an
`RREFResult` with the reduced matrix, pivot columns, rank and recorded
steps; and `fundamental_subspaces`, returning orthonormal bases of the
column, row, null and left null spaces from `scipy.linalg.orth` and
`scipy.linalg.null_space`. Tests: for
`[[1,3,0,2],[0,0,1,4],[1,3,1,6]]` the reduced form is
`[[1,3,0,2],[0,0,1,4],[0,0,0,0]]`, the pivots are columns 0 and 2, the
rank is 2, and the null space is spanned by `(-3,1,0,0)` and
`(-2,0,-4,1)`; the four dimensions are r, r, n-r and m-r; the null
space is orthogonal to the row space; `rref` agrees with
`sympy.Matrix.rref` on random integer matrices. Breakthrough:
1888-1993, Gauss-Jordan elimination (W. Jordan and Clasen, both 1888†)
and Strang's "The fundamental theorem of linear algebra" (Amer. Math.
Monthly, 1993). Example:
`examples/linalg/subspaces/plot_01_four_fundamental_subspaces.py`.

**4.4 Generating functions and linear recurrences** (`combinatorics`).
Brualdi ch. 7†, Tucker ch. 6-7†. The domain has the sequences
(`fibonacci`, `catalan_number`, `partition_function`) and not the
method that produces them. Add
`combinatorics/systems/generating_functions.py`, in exact integers:
`rational_series_coefficients(numerator, denominator, n_terms)`,
`series_multiply`, `count_change(coins, amount)`, and
`solve_linear_recurrence(coefficients, initial)`, which returns a
`RecurrenceResult` with the characteristic roots (`numpy.roots`), the
weights, and the closed form. Tests: `1/(1 - x - x²)` gives
`fibonacci`, and its closed form is Binet's formula; the product of
`1/(1 - x^k)` gives `partition_function`; the Catalan series satisfies
`C = 1 + x C²`; a dollar can be changed in 292 ways with coins of 1, 5,
10, 25 and 50 cents. Breakthrough: 1730, de Moivre's recurrent series†
(*Miscellanea Analytica*). Example:
`examples/combinatorics/generating_functions/plot_01_de_moivre_recurrences.py`.

**4.5 The Poisson process** (`probability`). Grimmett and Stirzaker
§6.8†; Ross's *Introduction to Probability Models* §5.3 (10th ed.). The
domain has Markov chains in discrete and continuous time, Brownian
motion and Erlang's formula, whose docstring assumes Poisson arrivals
that nothing can simulate. Add
`probability/systems/poisson_process.py`: `poisson_process` (exponential
gaps from the `rng`), `inhomogeneous_poisson_process` (thinning, Lewis
and Shedler 1979†), `compound_poisson_process`, and
`ruin_probability_exponential`, all returning a `PointProcessResult`
or a float. Tests: the count on `[0, t]` has mean and variance λt; the
gaps pass `statistics.kolmogorov_smirnov_test` against `Exponential`;
thinning at a constant rate gives the homogeneous process; with
exponential claims of mean μ and safety loading θ, the simulated ruin
probability matches `exp(-θu / ((1+θ)μ)) / (1+θ)`, which is 0.43905
at μ = 1, θ = 0.25, u = 3. Breakthrough:
1903-1910, Lundberg's risk process and Bateman's counting of alpha
particles†. Example:
`examples/probability/stochastic_processes/plot_03_poisson_process_ruin.py`.

**4.6 Power and the Neyman-Pearson lemma** (`statistics`). DeGroot and
Schervish ch. 9†, Wasserman ch. 10†. The domain runs twelve tests and
cannot say how often any of them detects an effect. Add
`statistics/systems/power.py`: `power_of_test` (z and t tests, the
latter from `scipy.stats.nct`), `sample_size_for_power`, and
`neyman_pearson_test` for two simple hypotheses, returning a
`PowerResult`. Don't start a public name with `test_`: pytest collects
it. Tests: the one-sided z test has power `Φ(δ√n/σ - z₁₋α)`; a
two-sided two-sample t test at α = 0.05 and d = 0.5 has power 0.801
with 64 per group and 0.795 with 63; the simulated rejection rate
matches; among tests of the same size, the likelihood-ratio test has
the largest simulated power. Breakthrough: 1933, the Neyman-Pearson
lemma (Phil. Trans. R. Soc. A 231). Example:
`examples/statistics/hypothesis_tests/plot_05_neyman_pearson_power.py`,
the two sampling distributions with α and β shaded, and the power
curve against n.

**4.7 Logistic regression** (`statistics`). Wasserman ch. 13†. The
domain's only regression has a continuous response. Add
`logistic_regression` to `statistics/systems/regression.py`: iteratively
reweighted least squares, hand-rolled because scipy has no logistic
regression and each Newton step, a weighted `numpy.linalg.lstsq`, is
the lesson. It returns a `LogisticRegressionResult` with coefficients,
standard errors, z statistics, p-values, the log-likelihood,
`iterations` and `converged`. Tests: with one binary predictor the
coefficients are the log odds and the log odds ratio of the 2×2 table,
with standard error `√(1/a + 1/b + 1/c + 1/d)`; with an intercept only,
`β₀ = logit(ȳ)`; the fit agrees with maximizing the log-likelihood by
`scipy.optimize.minimize`; perfectly separated data come back with
`converged=False`; on the 23 Challenger launches of Dalal, Fowlkes and
Hoadley (1989) the fit is about 15.04 - 0.232 × °F†. Breakthrough:
1944-1972, Berkson's logit and Nelder and Wedderburn's generalized
linear models†. Example:
`examples/statistics/regression/plot_02_logistic_regression_irls.py`.

**4.8 Primitive roots and the discrete logarithm** (`number_theory`).
Rosen's chapter "Primitive Roots", which ends with "Discrete Logarithms
and Index Arithmetic" (7th ed.); Hardy and Wright ch. 6-7†. The domain
has no order of an element, no primitive root and no discrete
logarithm, and its public-key entry stops at RSA. Add
`number_theory/systems/primitive_roots.py`, hand-rolled in integers:
`multiplicative_order`, `is_primitive_root`, `primitive_root` (the
smallest, or an error when n is not 1, 2, 4, p^k or 2p^k),
`primitive_roots`, and `discrete_log` (baby-step giant-step, Shanks
1971†) returning a `DiscreteLogResult`. Tests: the smallest primitive
roots of 7, 23, 41, 71 and 191 are 3, 5, 6, 7 and 19; a prime p has
`euler_totient(p - 1)` of them; `fast_mod_pow(g, discrete_log(g, h, p),
p) == h`; baby-step giant-step uses about √p steps; the share of primes
with primitive root 2 approaches Artin's constant 0.3739558 (a
conjecture, so a loose tolerance). Breakthrough: 1976, Diffie, Hellman
and the discrete logarithm, with Gauss's primitive roots
(*Disquisitiones*, art. 52-57†) in the text. Example:
`examples/number_theory/primitive_roots/plot_01_diffie_hellman_discrete_log.py`.

**4.9 Depth-first search and what it finds** (`graph_theory`). Cormen
et al., "Elementary Graph Algorithms" (ch. 22 in the 3rd ed.†); West
§1.4†. `Graph` can be directed, but the domain has no traversal, no
topological order and no strongly connected components
(`connected_components` gives the weak ones). Add
`graph_theory/systems/traversal.py`, hand-rolled like the rest of the
domain: `breadth_first_search` and `depth_first_search` (a
`TraversalResult` with order, parents, discovery and finishing times),
`topological_sort` (an error on a cycle), `strongly_connected_components`
(Tarjan), `articulation_points` and `bridges`. Tests: every edge points
forward in the topological order; the components match
`scipy.sparse.csgraph.connected_components(connection="strong")` on
random digraphs; the condensation is acyclic; in `path_graph(n)` every
interior vertex is an articulation point and every edge a bridge, and
`cycle_graph(n)` has neither. Breakthrough: 1972, Tarjan's depth-first
search (SIAM J. Comput. 1). Example:
`examples/graph_theory/traversal/plot_01_tarjan_depth_first_search.py`,
a prerequisite graph put in order and a web graph split into its
components.

**4.10 Rings: Z/n, ideals and the Gaussian integers**
(`abstract_algebra`). Gallian ch. 12-14 (ch. 14 is "Ideals and Factor
Rings", 10th ed.) and ch. 18†; Dummit and Foote ch. 7-8†. Half the
course is rings, and the domain has only polynomial rings and fields.
Add `abstract_algebra/systems/rings.py`, hand-rolled: `IntegersModN`
with `units`, `zero_divisors`, `ideals`, `idempotents` and `is_field`;
`unit_group(n)`, returning a `FiniteGroup`; and `GaussianInteger` with
`norm`, Euclidean `divmod`, `gaussian_gcd`, `is_gaussian_prime` and
`gaussian_factor`. Tests: the unit group has `euler_totient(n)`
elements; the ideals of Z/n correspond to the divisors of n; Z/n is a
field exactly when n is prime; U(8) has three elements of order 2 and
U(10) is cyclic; `2 = -i(1+i)²`, `5 = (2+i)(2-i)` and 3 stays prime; a
prime p ≡ 1 (mod 4) splits into the factors that
`number_theory.sum_of_two_squares` predicts. Two breakthroughs, each
with its example in `examples/abstract_algebra/rings/`: 1832, Gauss's
complex integers†, shown as the Gaussian primes in the plane; and
1871-1921, Dedekind's and Noether's ideals†, shown as the ideal lattice
of Z/n and the isomorphism Z/mn ≅ Z/m × Z/n.

**4.11 Direct products and finite abelian groups**
(`abstract_algebra`). Gallian ch. 8 "External Direct Products" and
ch. 11 "Fundamental Theorem of Finite Abelian Groups" (10th ed.);
Dummit and Foote §5.2†. The domain builds quotients and has no
product. Add `abstract_algebra/systems/products.py`: `DirectProduct`
(a `FiniteGroup`), `abelian_invariants`, returning the invariant
factors and elementary divisors of an abelian `FiniteGroup` in an
`AbelianDecompositionResult` (`topology.smith_normal_form` already does
the integer reduction), and `abelian_groups_of_order`. Tests: Z2 × Z3
is cyclic and Z2 × Z2 is not; the invariant factors of Z4 × Z6 are
(2, 12); there are 5, 6, 6 and 9 abelian groups of order 16, 72, 360
and 1000, the product of `combinatorics.partition_function` over the
exponents; U(8) is Z2 × Z2 (with `unit_group` if 4.10 is done, else
from a table). Breakthrough: 1870, Kronecker and the fundamental
theorem of finite abelian groups† (Frobenius and Stickelberger 1878†).
Example:
`examples/abstract_algebra/structure/plot_06_finite_abelian_groups.py`,
the six abelian groups of order 72 told apart by their element orders.

**4.12 Sturm-Liouville eigenvalue problems** (`ode_dynamics`). Boyce
and DiPrima ch. 11 "Boundary Value Problems and Sturm-Liouville
Theory"; Haberman ch. 5†. `integrators.collocation_bvp` solves a
boundary-value problem but nothing finds eigenvalues, though `pde`'s
separation of variables and half of `special_functions` rest on them.
Add `ode_dynamics/systems/sturm_liouville.py`: `sturm_liouville_eigen(p,
q, w, a, b, ...)`, which discretizes `-(p y')' + q y = λ w y` by
second-order differences and calls `scipy.linalg.eigh` on the
symmetric pencil, with Dirichlet or Neumann ends, returning a
`SturmLiouvilleResult`; and `eigenfunction_expansion`. Tests:
`-y'' = λy` on [0, π] gives n² (Dirichlet) and 0, 1, 4, ... (Neumann),
converging at order 2; `-(x y')' = λ x y` on (0, 1] with y(1) = 0 gives
the squared zeros of J₀: 5.7832, 30.4713, 74.8870; eigenfunctions are
orthogonal under w; the n-th has n - 1 interior zeros. Breakthrough:
1836-1837, Sturm and Liouville†. Example:
`examples/ode_dynamics/boundary_value/plot_01_sturm_liouville_eigenfunctions.py`.

**Tasks: standard chapters.**

**4.13 Fourier series and the Gibbs phenomenon**
(`special_functions`). Boyce and DiPrima ch. 10 "Partial Differential
Equations and Fourier Series"; Arfken, Weber and Harris ch. 19†. The
domain has the FFT but no Fourier series; `pde.fourier_sine_coefficients`
does the half-range sine case for the heat equation and stays. Add
`special_functions/systems/fourier_series.py`: `fourier_coefficients`
(`scipy.integrate.quad` with its `cos` and `sin` weights), returning a
`FourierSeriesResult`; `fourier_partial_sum`; `fejer_sum`; and
`gibbs_overshoot`. Tests: the square wave has `bₙ = 4/(πn)` for odd n
and 0 for even n, and agrees with `pde.fourier_sine_coefficients`;
Parseval on it gives `Σ 1/(2k+1)² = π²/8`; its partial sums peak at
`(2/π) Si(π) = 1.17898`, an overshoot of 8.949% of the jump; its Fejér
sums stay within [-1, 1]. Breakthrough: 1848-1899, Wilbraham†,
Michelson, Gibbs and the overshoot. Example:
`examples/special_functions/fourier_series/plot_01_gibbs_phenomenon.py`.
Task 1.5's tutorial should use it. If the `fourier` domain below is
accepted, this module moves there.

**4.14 Linear-programming duality** (`optimization`). Boyd and
Vandenberghe ch. 5 "Duality"†; Nocedal and Wright ch. 13†.
`LinearProgramResult` holds no dual values, so the domain cannot show
a shadow price. In `optimization/systems/linear_programming.py`,
add optional fields `dual_ineq`, `dual_eq` and `reduced_costs`, filled
from the `marginals` that `scipy.optimize.linprog` returns with HiGHS,
and add `dual_linear_program` (builds the dual of a problem in
inequality form) and `complementary_slackness`. Tests: for max 3x + 5y
subject to x ≤ 4, 2y ≤ 12, 3x + 2y ≤ 18 the optimum is 36 at (2, 6)
with shadow prices (0, 1.5, 1) (`linprog` minimizes -3x - 5y and
reports the marginals as (0, -1.5, -1), so the sign convention of the
new fields must be stated in the docstring); primal and dual optima are equal; each
shadow price equals the change in the optimum when its right-hand side
moves by a small step; the column strategy of `solve_zero_sum_game` is
the dual solution of the row player's program. Breakthrough: 1947-1951,
von Neumann, Gale, Kuhn, Tucker and duality†. Example:
`examples/optimization/linear_programming/plot_04_duality_shadow_prices.py`.

**4.15 Branches and Riemann surfaces** (`complex_analysis`). Brown and
Churchill ch. 3† (the logarithm and its branches) and its section on
Riemann surfaces†; Saff and Snider ch. 3†. The domain treats every
function as single-valued; its domain-coloring example shows a branch
cut it cannot move. Add `complex_analysis/systems/multivalued.py`:
`log_branch(z, k, cut_angle)`, `power_branch`, `continue_along_path`
(follows a value of `w` with `wⁿ = z` or `e^w = z` along a path,
returning a `ContinuationResult`), and `riemann_surface_sheets` for
the visualizer `plot_riemann_surface`. numpy only. Tests:
`exp(log_branch(z, k)) = z` with the imaginary part in the branch's
strip; one loop round the origin turns `√z` into `-√z` and two restore
it; the logarithm gains `2πi × winding_number`; a loop that misses the
origin changes nothing; the principal value of `i^i` is
`e^(-π/2) = 0.20788`. Breakthrough: 1851-1857, Riemann surfaces.
Example:
`examples/complex_analysis/multivalued/plot_01_riemann_surface_sqrt_log.py`.

**4.16 The vibrating membrane and the Laplacian's eigenmodes** (`pde`).
Haberman ch. 7 "Higher Dimensional Partial Differential Equations"
(5th ed.); Strauss ch. 10†. The wave equation is 1D only, and nothing
computes a mode of a 2D region (`special_functions` has Mathieu's
functions and characteristic values, whose docstring cites the
elliptic membrane, but no membrane modes). Add `pde/systems/eigenmodes.py`:
`laplacian_eigenmodes_rectangle` (`scipy.sparse.linalg.eigsh` on the
existing `laplacian_2d`), `disk_membrane_modes` (`scipy.special.jn_zeros`
and `jv`), both returning an `EigenmodesResult`, and `WaveEquation2D`,
a `MethodOfLinesPDE` like `HeatEquation2D`. Tests: the rectangle's
eigenvalues are `π²(m²/a² + n²/b²)` to order h², with λ₁₂ = λ₂₁ on a
square; the disk's overtones are 1.5933, 2.1355 and 2.2954 times the
fundamental; `WaveEquation2D` started in one mode returns to it after
`2π/(c√λ)`. Breakthrough: 1764, Euler's vibrating drum†, with Kac's
"Can one hear the shape of a drum?" (1966) in the text. Example:
`examples/pde/wave/plot_03_vibrating_membrane_modes.py`, the nodal
lines.

**4.17 Joint distributions and the bivariate normal** (`probability`).
Ross ch. 6 "Jointly Distributed Random Variables"† and ch. 7†;
Grimmett and Stirzaker ch. 4†. Every distribution in the domain has one
variable. Add `probability/systems/multivariate.py`: `JointDistribution`
(a discrete table with `marginal`, `conditional`, `covariance` and
`is_independent`), `sum_distribution` (`numpy.convolve`), and
`MultivariateNormal` over `scipy.stats.multivariate_normal`, with
`marginal` and `conditional`. Tests: the sum of two dice has
P(7) = 6/36; the sum of independent `Poisson` variables is `Poisson`;
the bivariate normal's conditional mean is `μ_Y + ρ(σ_Y/σ_X)(x - μ_X)`
and its conditional variance `σ_Y²(1 - ρ²)`; `P(X > 0, Y > 0) = 1/4 +
arcsin(ρ)/2π`, which is 1/3 at ρ = 1/2, against a simulation.
Breakthrough: 1846, Bravais and the bivariate normal†. Example:
`examples/probability/joint/plot_01_bivariate_normal_conditionals.py`.

**4.18 The matrix exponential** (`linalg`). Strang ch. 6, "Solving
Linear Differential Equations" (6th ed.); Boyce and DiPrima ch. 7†.
`probability.ctmc_transition_matrix` calls `scipy.linalg.expm`
privately; `linalg` does not offer it. Add
`linalg/systems/matrix_functions.py`: `matrix_exponential` (wrapping
`expm`), `matrix_exponential_taylor` and `matrix_exponential_eig` (two
of the "dubious ways", hand-rolled because their failure is the
lesson), and `linear_ode_solution(A, x0, t)`. Tests: `exp(θJ)` with
`J = [[0,1],[-1,0]]` is a rotation; a nilpotent matrix gives a finite
sum exactly; `det exp(A) = exp(tr A)`; for `[[-49,24],[-64,31]]` the
answer is `[[-0.735759, 0.551819],[-1.471518, 1.103638]]`, which the
Taylor sum reaches in float64 and misses in float32; `linear_ode_solution` agrees
with an `ode_dynamics.Linear2D` trajectory. Breakthrough: 1978, Moler
and Van Loan's "Nineteen dubious ways" (SIAM Review 20). Example:
`examples/linalg/matrix_functions/plot_01_matrix_exponential_dubious_ways.py`.

**4.19 Planarity** (`graph_theory`). West ch. 6 "Planar Graphs"†. The
four-color example draws a planar map, but nothing tests planarity. Add
`graph_theory/systems/planarity.py`, hand-rolled: `is_planar`,
returning a `PlanarityResult` with the faces of an embedding, by the
path-addition algorithm of Demoucron, Malgrange and Pertuiset (1964†),
which is short enough to read; `planar_edge_bound`; and
`petersen_graph`, replacing the one that
`examples/graph_theory/hamiltonian/plot_01_icosian_game.py` builds by
hand. The algorithm works block by block, so it uses
`articulation_points` from 4.9 if that is done and a private helper
otherwise. Tests: K4, `grid_graph` and `dodecahedron_graph` are planar,
with `m - n + 2` faces (12 for the dodecahedron); K5, K3,3 and the
Petersen graph are not; K5 less one edge is; K3,3 satisfies
`m ≤ 3n - 6` and fails the bipartite bound `m ≤ 2n - 4`; a
`geometry.delaunay_triangulation` is planar. Breakthrough: 1930,
Kuratowski's theorem (Fund. Math. 15). Example:
`examples/graph_theory/planarity/plot_01_kuratowski_planarity.py`.

**4.20 Spherical harmonics** (`special_functions`). Arfken, Weber and
Harris ch. 15-16†; DLMF §14.30†. The domain has the Legendre
polynomials and stops before the functions built on them. Add
`special_functions/systems/spherical_harmonics.py`:
`associated_legendre` (`scipy.special.lpmv`), `spherical_harmonic` and
`real_spherical_harmonic`, built from `lpmv` with the normalization and
the Condon-Shortley phase written out, and
`spherical_harmonic_expansion`. Don't call scipy's own routine in the
package: `sph_harm` is gone from the installed scipy 1.18 and
`sph_harm_y` does not exist at the 1.10 floor; cross-check against
whichever one the test environment has. Tests: `Y₀⁰ = 1/√(4π)` and
`Y₁⁰ = √(3/4π) cos θ`; orthonormality by quadrature
(`calculus.legendre_nodes_and_weights` in cos θ); `Σₘ |Yₗᵐ|² =
(2l+1)/4π`; the angular Laplacian has eigenvalue `-l(l+1)`.
Breakthrough: 1782, Laplace's spherical harmonics†. Example:
`examples/special_functions/spherical_harmonics/plot_01_laplace_spherical_harmonics.py`.

**4.21 Hyperbolic geometry** (`geometry`). Greenberg ch. 7†. The
domain opens with Euclid and has nothing non-Euclidean, where the
college geometry course ends. Add `geometry/systems/hyperbolic.py`, in
the Poincaré disk: `hyperbolic_distance`, `hyperbolic_geodesic` (the
arc orthogonal to the unit circle), `hyperbolic_triangle` (angles and
area, in a `HyperbolicTriangleResult`), `disk_to_half_plane`, and
`hyperbolic_tiling(p, q, depth)` by repeated reflection. numpy only.
Tests: `d(0, r) = 2 artanh r`; distance is invariant under
`z → (z - a)/(1 - āz)`; a triangle's area is π minus its angle sum, and
an ideal triangle's is π; a right triangle satisfies `cosh c = cosh a
cosh b`; a {p, q} tiling is accepted exactly when `(p-2)(q-2) > 4`.
Breakthrough: 1829-1868, Lobachevsky, Bolyai, and Beltrami's models.
Example: `examples/geometry/hyperbolic/plot_01_poincare_disk.py`, the
{7, 3} tiling and a triangle with its angle defect.

**4.22 Geodesics and parallel transport** (`geometry`). Do Carmo §4-4
"Parallel Transport. Geodesics." and §4-5 "The Gauss-Bonnet Theorem
and its Applications". `surface_curvature` gives K and H at a point,
and nothing moves along the surface. Add
`geometry/systems/geodesics.py`: `christoffel_symbols`, `geodesic`
(the geodesic equations integrated with
`mathematicskit.integrators.dopri5_integrate`, returning a
`GeodesicResult`), and `parallel_transport` along a curve, returning
the holonomy angle. Tests: geodesics of `sphere_surface` are great
circles of length 2πR; those of `cylinder_surface` are helices; on
`torus_surface`, `r cos ψ` is constant (Clairaut); speed is conserved;
transport round the circle of colatitude θ on the unit sphere turns a
vector by `2π(1 - cos θ)`, the integral of `surface_curvature` over the
cap. Two breakthroughs, each with its example in
`examples/geometry/surfaces/`: 1733, Clairaut's relation†; and
1848-1917, Bonnet, Levi-Civita and curvature as holonomy†.

**4.23 Differential entropy and maximum entropy**
(`information_theory`). Cover and Thomas ch. 8 "Differential Entropy"†
and ch. 12 "Maximum Entropy". `awgn_capacity` is a difference of two
differential entropies that the domain cannot compute. Add
`information_theory/systems/continuous.py`: `differential_entropy` (of
a density by `scipy.integrate.quad`, or of a
`probability.ContinuousDistribution`), `differential_entropy_samples`
(`scipy.stats.differential_entropy`), and
`maximum_entropy_distribution(values, features, targets)`, which solves
the dual with `scipy.optimize.minimize` and returns a `MaxEntResult`.
Tests: Uniform[0, a] has `log a`, negative for a < 1; N(0, σ²) has
`½ log(2πeσ²)`, 1.4189 nats at σ = 1; Exp(λ) has `1 - log λ`; at
variance 1 the normal exceeds the uniform and the Laplace; with no
constraint the maximum is uniform; a die constrained to mean 4.5 gets
(0.0544, 0.0788, 0.1142, 0.1654, 0.2398, 0.3475). Breakthrough: 1957,
Jaynes and the maximum-entropy principle (Phys. Rev. 106); the dice
problem is from his 1962 Brandeis lectures†. Example:
`examples/information_theory/entropy/plot_05_maximum_entropy.py`.

**4.24 Attractor reconstruction and the correlation dimension**
(`fractals_chaos`). Strogatz §11.5† and §12.4†; Peitgen, Jürgens and
Saupe ch. 12†. `box_counting_dimension` takes 2D point sets only, and
the dimension of an attractor is not measured by counting boxes: in
three dimensions and up it needs too many points. Add
`fractals_chaos/systems/reconstruction.py`: `delay_embedding(x,
dimension, delay)`, `correlation_sum`
(`scipy.spatial.cKDTree.count_neighbors`), and `correlation_dimension`,
returning a `CorrelationDimensionResult` shaped like
`BoxCountingResult`. Tests: points on a segment, a circle and a square
give 1, 1 and 2; the `henon_map` attractor gives about 1.21 and the
Lorenz attractor about 2.05, Grassberger and Procaccia's values†; the
attractor rebuilt from Lorenz's x(t) alone gives the same dimension
within the tolerance. Two breakthroughs, each with its example in
`examples/fractals_chaos/reconstruction/`: 1980-1981, Packard, Takens
and delay embedding; and 1983, Grassberger and Procaccia's correlation
dimension (Phys. Rev. Lett. 50).

**Audited and left out.** These exist in the textbooks and are not
tasks, so a later audit need not find them again.
- Complete as they stand: `numerical_analysis` (Burden and Faires's
  chapters are all covered, here or in `calculus`, `linalg`,
  `integrators` and `pde`; Müller's method, their §2.6, and Brent's
  method are variants of what is there) and `topology` (knot
  polynomials are in neither textbook).
- Buildable from what exists: the pendulum (`Nonlinear2D`), resonance
  (`DuffingOscillator` with no cubic term), Bayesian conjugate updates
  beyond `beta_binomial_posterior`.
- A late or optional chapter: Schwarz-Christoffel maps and the Poisson
  integral formula (Brown and Churchill ch. 11-12), Kelly gambling
  (Cover and Thomas ch. 6), the method of characteristics (Haberman
  ch. 12), KdV solitons, trust-region and augmented-Lagrangian methods,
  Picard iteration, Farey sequences, the chromatic polynomial, kernel
  density estimation, the EM algorithm.
- In neither textbook of its domain: reaction-diffusion (Fisher-KPP
  fronts, Turing patterns), the first thing to add to `pde` if this
  criterion is relaxed; proximal methods and the lasso; Newton
  fractals; sum-product decoding.

**Candidate domains, not scheduled.** A new domain is a decision, takes
several sessions and needs at least 15 breakthroughs. Nothing below is
a task. The breakthrough lists are drafts from memory.

- **`fourier`: Fourier and harmonic analysis.** It deserves a domain
  because it already has one, hidden in `special_functions`: the FFT,
  convolution, filters, the Z-transform and wavelets are 8 of that
  domain's 25 breakthroughs, and no special-functions reference (the
  DLMF, Andrews, Askey and Roy) contains any of them, so no instructor
  looks for them there. They form a course of their own (Stein and
  Shakarchi, *Fourier Analysis*; Oppenheim and Willsky, *Signals and
  Systems*) and share one object, a sampled signal and its spectrum,
  that the gamma, Bessel and zeta functions never use.
  `special_functions` would keep 17 breakthroughs. Because this moves
  public names, decide before 1.0 (item 2): the old paths need a
  deprecation release. Draft: moved from `special_functions`, Fourier's
  theorem and the FFT (1822-1965), Haar (1910), Butterworth (1930), the
  Z-transform (1947-1952), fast convolution (1966), Kaiser's window
  (1974), Morlet (1982-1984), Daubechies (1988), and 4.13's Gibbs
  phenomenon; new, Parseval and Plancherel (1799-1910), Dirichlet's
  kernel and convergence theorem (1829), Fejér summation (1900),
  Schuster's periodogram (1898), Weyl's equidistribution (1916), the
  Radon transform (1917), the Nyquist-Shannon sampling theorem
  (1928-1949), the Wiener-Khinchin theorem (1930-1934), Gabor's
  uncertainty principle and the short-time transform (1946), the
  discrete cosine transform (1974), Mallat's multiresolution analysis
  (1989), compressed sensing (2006).
- **`logic`: logic and computability.** Nothing in the 18 domains
  evaluates a formula or runs a machine, yet logic is chapter 1 of the
  discrete mathematics course (Rosen, *Discrete Mathematics and Its
  Applications*) that 1.4's course path is meant to serve, and
  automata and computability are a course of their own (Sipser,
  *Introduction to the Theory of Computation*). Its objects, formula
  trees and transition tables, belong to no existing domain;
  `fractals_chaos` has cellular automata as pictures, not as
  computers. Draft: Boole's algebra of logic (1847-1854), Venn diagrams
  (1880), Peano's axioms (1889), Cantor's diagonal argument (1891),
  the Sheffer stroke (1913), Post's truth tables and functional
  completeness (1921), the Ackermann function (1928), Gödel numbering
  (1931), Church's lambda calculus (1936), Turing machines and the
  halting problem (1936), Shannon's switching circuits (1937), the
  Post correspondence problem (1946), Quine-McCluskey minimization and
  Karnaugh maps (1952-1956), Kleene's theorem on regular expressions
  (1956), Rabin and Scott's subset construction (1959),
  Davis-Putnam-Logemann-Loveland (1960-1962), Radó's busy beaver
  (1962), Robinson's resolution (1965), Cook-Levin and Karp's
  reductions (1971-1972), Bryant's binary decision diagrams (1986),
  Cook's universality of Rule 110 (2004, using `ElementaryCA`).
- **`game_theory`.** `optimization.solve_zero_sum_game` is its only
  trace, and it is there because a zero-sum game is a linear program.
  The rest of the course (Osborne, *An Introduction to Game Theory*;
  Maschler, Solan and Zamir, *Game Theory*) minimizes nothing: an
  equilibrium is a fixed point, the Shapley value is an average over
  orderings, Nim is a recursion. Placed by technique it would scatter
  over `optimization`, `graph_theory`, `combinatorics` and
  `ode_dynamics`; its results share payoff tables and game trees
  instead. The minimax theorem would stay in `optimization`, as Euler's
  polyhedron formula stayed in `geometry`. Draft: Cournot's duopoly
  (1838), Bouton's Nim (1902), Zermelo's backward induction (1913),
  the Sprague-Grundy theorem (1935-1939), von Neumann and Morgenstern's
  expected utility (1944), Nash equilibrium (1950), the prisoner's
  dilemma (1950), Brown's fictitious play (1951), Arrow's theorem and
  the Condorcet paradox (1785-1951), the Shapley value (1953), Kuhn's
  extensive form (1953), the Vickrey auction (1961), Gale and Shapley's
  stable matching (1962), the Lemke-Howson algorithm (1964), Selten's
  subgame perfection (1965), Braess's paradox (1968), Maynard Smith
  and Price's evolutionarily stable strategy (1973), Aumann's
  correlated equilibrium (1974), the replicator equation (1978),
  Axelrod's tournaments (1980-1984), the price of anarchy (1999).

Looked at and not proposed as domains:
- *Stochastic processes* live in `probability`, where they are 7 of the
  18 breakthroughs; taking them out would leave it below the minimum.
  The gap was the Poisson process (4.5).
- *Differential geometry* lives in `geometry`, whose curve and surface
  callables it shares, and moving its two breakthroughs out would leave
  `geometry` with 13. The gap is 4.22. Reconsider if 4.21 and 4.22 grow.
- *Cryptography and coding theory* already have homes: RSA and
  elliptic curves in `number_theory`, codes in `information_theory`,
  Reed-Solomon in `abstract_algebra`. The gap was the discrete
  logarithm (4.8); ciphers and signatures are blockchainkit's subject.
- *Functional analysis* is mostly theorems with nothing to run. What
  can be computed is in `linalg`, `special_functions` and 4.12.

## Done

Finished items move here with the release they shipped in, as in
CHANGELOG.md.

### 0.6.0

**`topology`, an 18th domain** (formerly the candidate in item 3).
Chosen over a module in `geometry`. Homology, the fundamental group and
persistence form a course of their own and share one data structure,
the simplicial complex, which nothing in `geometry` uses. Euler's
polyhedron formula stays in `geometry`, and the history page points to
it. The domain covers:
- simplicial complexes, standard triangulations, barycentric
  subdivision and products;
- the Smith normal form, Betti numbers over Q or Z/p, integer homology
  with torsion, and Mayer-Vietoris;
- the fundamental group;
- orientability, the classification of surfaces, and Banchoff's
  critical points;
- Sperner's lemma, Brouwer fixed points, vector-field indices, and
  Lefschetz numbers;
- Gauss's linking number and Hopf's turning number;
- Vietoris-Rips and Čech complexes, persistent homology, the bottleneck
  distance, and Mapper.

The history page has 22 breakthroughs, from Gauss (1833) to Mapper
(2007), each with its own gallery example.

Two choices differ from the plan:
- The Smith normal form and persistence are hand-rolled, since numpy and
  scipy have neither, in exact integers and in Z/2 bit sets
  respectively.
- `cech_complex` is planar only, because it reuses `geometry`'s
  `min_enclosing_circle`, which is 2D.

**`information_theory`, a 17th domain** (formerly a candidate in item
3). Chosen over splitting entropy into `probability` and codes into
`abstract_algebra`, since source coding, channel capacity and channel
codes form one course and share their entropy measures. It covers
entropy, mutual information and divergence; Shannon-Fano, Huffman,
Elias, arithmetic and LZ78 codes; BSC, erasure and Gaussian capacities,
Blahut-Arimoto, random codes and rate-distortion; and Hamming,
convolutional (Viterbi) and LDPC (bit-flipping) codes. Reed-Solomon
stays in `abstract_algebra`, where it is a finite-field construction.
The history page has 20 breakthroughs, each with its own gallery
example.

**Missing classics in the existing domains** (formerly item 3). Each
has a history entry and its own gallery example:

| Domain | Added | Breakthrough |
|---|---|---|
| `probability` | `metropolis_hastings`, `gibbs_sampler`, with `chain_effective_sample_size` | Hastings 1970; Geman and Geman 1984 |
| `probability` | `euler_maruyama`, `geometric_brownian_motion`, `ornstein_uhlenbeck` | Itô 1944; Maruyama 1955 |
| `statistics` | `principal_component_analysis` (`numpy.linalg.svd`) | Pearson 1901; Hotelling 1933 |
| `statistics` | `autocorrelation`, `yule_walker` (`scipy.linalg.solve_toeplitz`), `simulate_ar` | Yule 1927 |
| `graph_theory` | `eulerian_circuit`, `eulerian_trail` | Hierholzer 1873 |
| `optimization` | `simulated_annealing`, checked against `scipy.optimize.dual_annealing` | Kirkpatrick, Gelatt and Vecchi 1983 |
| `optimization` | `tsp_nearest_neighbor`, `tsp_two_opt`, `tsp_held_karp` | Held and Karp 1962 |
| `optimization` | `interior_point_lp`, checked against `linear_program(method="highs-ipm")` | Karmarkar 1984 |
| `number_theory` | `EllipticCurve`, `lenstra_ecm` | Lenstra 1987 |
| `number_theory` | `lll_reduce`, `integer_relation` | Lenstra, Lenstra and Lovász 1982 |
| `abstract_algebra` | `conjugacy_classes`, `character_table` | Frobenius 1896 |
| `abstract_algebra` | `MultivariatePolynomial`, `groebner_basis`, `in_ideal` | Buchberger 1965 |

Two choices differ from the plan. The interior-point LP is hand-rolled
(a primal-dual path-following method, the modern form of Karmarkar's
idea) rather than a wrapper, because `linprog` does not expose its
iterates and the central path is what the example shows; HiGHS's
`highs-ipm` is the cross-check. Gröbner bases needed a new
`MultivariatePolynomial` class, since the existing `Polynomial` is
univariate.

**Animations of the algorithms at work** (formerly item 2). Each is an
`animate_*` function in the subpackage's `visualizers/`, takes a result
and returns a `FuncAnimation`, and has a gallery example:

| Domain | Added | Shows |
|---|---|---|
| `numerical_analysis` | `animate_root_finding` | Newton's tangents against bisection's bracket, errors side by side |
| `optimization` | `animate_optimizer_paths` | gradient descent against conjugate gradient in Rosenbrock's valley |
| `linalg` | `animate_power_iteration` | the iterate turning onto the dominant eigenvector, at rate \|λ₂/λ₁\| |
| `pde` | `animate_solution` | the heat equation's fast modes dying first; a plucked string's period |
| `fractals_chaos` | `animate_life` | Gosper's glider gun |
| `ode_dynamics` | `animate_logistic_cobweb` | the cobweb as r grows, beside the bifurcation diagram |

The gallery embeds them with `matplotlib_animations = (True, "jshtml")`
and the examples set `animation.html = "jshtml"`, so the docs build,
Jupyter and JupyterLite all play them without ffmpeg. Two histories
were missing, despite the plan: `Bisection` now records its brackets
(`extra["brackets"]`) and `power_iteration` its iterates
(`extra["vectors"]`). The cobweb is computed from `r_values` rather than
a result, since the logistic map has no result dataclass, and
`animate_life` takes the history array that `CellularAutomaton.run`
returns.

### 0.5.1

**A release pipeline that works** (formerly item 1). Pushing a tag
`vX.Y.Z` is now the only manual step. `release.yml` checks the tag
against the built distributions (whose version comes from
`mathematicskit.__version__`), `CITATION.cff` and a CHANGELOG section,
then publishes to PyPI through trusted publishing, creates the GitHub
Release from that CHANGELOG section, and deploys the docs to
`gh-pages`. Zenodo archives each GitHub Release; the concept DOI
[10.5281/zenodo.23116267](https://doi.org/10.5281/zenodo.23116267) is
in `CITATION.cff` and the README. 0.5.1, which restores the test suite
to the sdist, was the pipeline's first run.

## Where mathematicskit stands

| Domain | Breakthroughs | Gallery examples |
|---|---:|---:|
| `abstract_algebra` | 17 | 17 |
| `calculus` | 16 | 16 |
| `combinatorics` | 15 | 16 |
| `complex_analysis` | 15 | 17 |
| `fractals_chaos` | 17 | 18 |
| `geometry` | 15 | 15 |
| `graph_theory` | 16 | 16 |
| `information_theory` | 20 | 20 |
| `linalg` | 16 | 17 |
| `number_theory` | 18 | 21 |
| `numerical_analysis` | 20 | 21 |
| `ode_dynamics` | 27 | 28 |
| `optimization` | 20 | 21 |
| `pde` | 18 | 20 |
| `probability` | 18 | 20 |
| `special_functions` | 25 | 25 |
| `statistics` | 19 | 20 |
| `topology` | 22 | 22 |
