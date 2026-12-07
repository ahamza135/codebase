<!--
Thanks for contributing to WBGeo! Please read Contributing.md first.
Delete sections and checklist items that don't apply to your change.
-->

## Related issue

<!-- "Closes" closes the issue on merge; use "Part of" if it stays open.
     Closes #<number> -->

## Type of change

- [ ] Bug fix
- [ ] New component
- [ ] New type, or a change to an existing type
- [ ] Improvement to an existing component (new option, method, performance, usability)
- [ ] Documentation or examples
- [ ] Infrastructure (Docker, CI, dependencies)

## What and why

<!-- What does this change, and why is it needed? For a new component: which method it wraps
     (with a reference or paper if there is one), its inputs and outputs, and where it fits
     in a workflow. For a bug fix: the cause and how the fix addresses it. -->

## How to try it

<!-- How can a reviewer see the change working? Name an example script, or the Workbench
     steps (components, connections, parameters). Screenshots of plots or of the Workbench
     help a lot for anything visible. -->

## How it was tested

<!-- Which tests you added or ran (tests for the changed code, the full suite) and what you
     checked by hand, e.g. in the Workbench. -->

## Compatibility

<!-- Does this change anything existing users or saved pipelines rely on? E.g. a changed
     identifier, renamed or removed inputs, a changed type or result format, new
     dependencies. Write "None" if nothing changes. -->

## Checklist

- [ ] Tests for the changed code pass, and the full test suite passes
- [ ] New behaviour has tests; every new pre-check has its own test
- [ ] Docstrings and documentation updated (manuals in `docs/components/`, developer guide)
- [ ] Example workflows still run

New or changed components:

- [ ] Clear title (verb + object) and docstrings for the component and each input
- [ ] Existing `identifier`s unchanged (saved pipelines refer to them)
- [ ] Inputs are not modified
- [ ] Pre-checks for invalid inputs and limitations
- [ ] Colour and `positionInGroup` taken from `core/workbench_palette.py`
- [ ] Used in an example workflow, and checked in the visual editor

New or changed types:

- [ ] Short, readable `name` (shown on result objects in the Workbench)
- [ ] JSON round trip tested; no `arbitrary_types_allowed`
