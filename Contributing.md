# Contributing to WBGeo

Thanks for your interest in WBGeo! Contributions of all kinds are welcome: bug reports,
ideas, documentation, examples and code. This guide explains how to get involved.
Everyone taking part is expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

- **Questions and ideas:** [Discussions](https://github.com/WBGeo/codebase/discussions)
- **Bugs and feature requests:** [Issues](https://github.com/WBGeo/codebase/issues)
- **Security vulnerabilities:** please report them privately, see [SECURITY.md](SECURITY.md)
- **Documentation:** [wbgeo.github.io](https://wbgeo.github.io/), including the
  [developer guide](docs/developers/index.md)
- **Working with coding agents:** [AGENTS.md](AGENTS.md) summarises the conventions below
  for AI coding assistants; it is a good quick reference for humans as well.

## The idea behind WBGeo

WBGeo is a workbench for geoscientific workflows: structural geological modeling, meshing,
process simulation and visualization. Workflows are assembled from **components**, each
wrapping one method or processing step behind typed inputs and outputs. When you contribute,
please keep these principles in mind:

- **Accessible.** Users assemble workflows in the visual editor without programming.
  Component names, descriptions, defaults and error messages are part of the user interface:
  write them for geoscientists, not for developers.
- **One code base, two ways to use it.** The same Python functions run in scripts and
  notebooks and in the Workbench. A change has to work in both.
- **Components are black boxes.** A component only uses its typed inputs and does not depend
  on how an upstream result was produced (e.g. meshing does not know which interpolation
  method built the structural model).
- **Results are self-contained.** Results carry everything later components may need, so
  components stay independent after a computation.
- **Data can come in two ways.** Small inputs (a few values, points or settings) can be
  entered directly on the component; larger or file-based data comes from a separate load
  component that returns a typed object. Many components accept both; choose what is most
  convenient for the user of that component.

If you are unsure whether an idea fits, open a discussion first; we are happy to help shape it.

## Reporting bugs and proposing features

Please search the [open issues](https://github.com/WBGeo/codebase/issues) first. When you open
a new issue, the templates ask for the important parts. A good issue:

- **States the problem or the goal first**, then the proposed solution. The "why" helps us
  find the best way to fit a change into the workbench.
- **Describes the current state**: what happens today, what is missing.
- **Is reproducible** (for bugs): the smallest workflow, script or input data that shows the
  problem, the full error message, and where it happens (Workbench or Python).
- **Lists open questions** that need a decision, and **says when it is done**.
- **Covers one topic.** Several related problems are better as separate issues that link
  to each other.
- **Is written for a public audience**: issues are public, so leave out internal links,
  credentials and unpublished data.

## Contributing code

### Setup

Follow the [installation guide for the codebase](docs/developers/index.md#installation). In
short: Python 3.12.4 or newer, a virtual environment, `pip install -r requirements.txt`, and
run code from the repository root. The [developer guide](docs/developers/index.md) explains
how components and types work.

### Workflow

1. **Open or pick an issue**, so the change is discussed before much work goes into it.
2. **Work on a branch** of your fork or of this repository.
3. **Keep the change focused**: one topic per pull request; don't reformat unrelated code.
4. **Test it.** Run the tests of the code you changed, and the full test suite before you
   open the pull request:

   ```bash
   # limit native threads; some tests get much slower otherwise
   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
   python -m pytest tests -q
   ```

5. **Update the documentation**: docstrings, the component manuals in `docs/components/`
   (e.g. when a component is renamed) and the developer guide where relevant.
6. **Open a pull request** against `main`, describe what and why, and reference the issue,
   e.g. `Closes #<number>` (or `Part of #<number>` if it stays open). The template contains
   a short checklist.
7. **Review.** The owners of the changed areas (see [`.github/CODEOWNERS`](.github/CODEOWNERS))
   are asked for a review automatically.

### Adding new components

See the [developer guide](docs/developers/components.md) for how components are defined and
which rules apply. For each new component:

* Follow the naming scheme for the identifier. **Never change an existing identifier**:
  saved pipelines refer to it.
* Give it a clear title (verb + object, e.g. "Compute Structural Model", "Load Wells") and
  a docstring explaining the component and each of its inputs.
* Take its colour and position in the sidebar from `core/workbench_palette.py`.
* Do not modify the inputs; components must treat them as immutable.
* Add a unit test of the execution:
  * use a small input to keep it fast;
  * see the tests in [`tests/`](tests) (one subpackage per area) for examples.
* Consider invalid inputs and limitations and define pre-checks for them:
  * add a unit test for each pre-check; **every pre-check MUST be tested**.
* Add the new component to an example (Python) workflow and make sure the workflow runs.

### Adding new types

See the [developer guide](docs/developers/types.md) for how types are defined and which
rules apply. For each new type:

* Follow the naming guide and give it a short, readable `name`: it is shown as the name of
  result objects in the Workbench.
* Use docstrings explaining the type.
* Add a unit test ensuring that it is a valid Pydantic model that can be serialized and
  deserialized (a JSON round trip).
* Use it in an example and run the example.

Pydantic does not support some types, such as numpy arrays, without annotated information
on how to (de)serialize them. Never use `arbitrary_types_allowed`; use the aliases instead:
[pydantic_numpy](https://pypi.org/project/pydantic_numpy/) for numpy arrays (see `MeshResults`
in [`core/object_components.py`](core/object_components.py)) and the aliases in
[`core/utility/pydantic_bridge.py`](core/utility/pydantic_bridge.py) for pandas DataFrames
and meshio cell blocks. The [pydantic docs](https://docs.pydantic.dev/latest/api/config/#pydantic.config.ConfigDict.json_schema_extra)
explain the underlying mechanism.

## License

By contributing, you agree that your contributions are licensed under the
[European Union Public Licence v1.2 (EUPL-1.2)](LICENSE), like the rest of WBGeo.
