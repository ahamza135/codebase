# Security policy

## Supported versions

WBGeo has no releases yet. Security fixes are made on the `main` branch only; please make sure
the problem still exists there before reporting it.

## Reporting a vulnerability

**Please do not report security vulnerabilities in public issues, discussions or pull requests.**

Report them privately through GitHub instead: open the
[Security tab](https://github.com/WBGeo/codebase/security) of this repository and click
**Report a vulnerability**. Only the maintainers can see the report.

Please include:

- what the problem is and what an attacker could do with it,
- the affected part (e.g. a component, the Docker setup, a dependency) and the commit you tested,
- steps or a minimal example to reproduce it.

## What happens next

The maintainers, Jan von Harten ([@javoha](https://github.com/javoha)) and Alex Lüpges
([@luepges](https://github.com/luepges)), aim to confirm your report within two weeks and will
keep you informed about the fix. WBGeo is maintained by a small research team, so please allow
some time. Once the problem is fixed, we publish a security advisory and credit you, unless you
prefer to stay anonymous.

## Scope

WBGeo is a research workbench meant to run locally or on a trusted server. The Docker setup in
this repository is meant for local use and is not hardened for exposure to the public internet.
Vulnerabilities in third-party dependencies should be reported to those projects; tell us if
WBGeo uses a dependency in a way that makes it exploitable.
