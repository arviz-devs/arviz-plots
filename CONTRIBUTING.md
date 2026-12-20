# Contributing guidelines

## Before contributing

Welcome to arviz-plots! Before contributing to the project,
make sure that you **read our code of conduct** (`CODE_OF_CONDUCT.md`) and our [AI usage policy](https://python.arviz.org/en/latest/contributing/ai_policy.html).

### Communication

Write issues, PR descriptions, discussion posts, and comments in your own words. While you may use AI to improve clarity, translate your text, or challenge your reasoning, you should always be the one engaging with reviewers and answering their questions.

Don't be a meat-proxy. We can easily get an agent's opinion if we want; what we need from you is your experience with ArviZ and your own judgment and opinions.

### Tests

More tests do not necessarily improve coverage. Usually, it is better to expand existing tests to cover relevant scenarios thoroughly.
Add a new test only when it covers a distinct behavior.
For a bug fix, verify that the test fails before the fix and passes afterward.
Manual testing can also help confirm that your changes behave as expected and that you are not missing important scenarios.

### New contributors

If you're new to contributing to ArviZ, each PR must address a concrete need YOU encountered while using ArviZ in practice. This includes issues labeled `good first issue` or `help wanted`. A small experiment or personal project is enough. An interest in learning ArviZ or qualifying for a grant alone is insufficient.
Agents tend to report 'bugs' that do not occur in actual usage. So human judgment and experience helps to filter out false positives and focus resources on relevant issues. ArviZ is a tool for practical data analysis, and contributions should reflect real-world usage and experience.

We are not participating in Google Summer of Code (GSoC) or similar programs.

If you're building a public record of open source work, consider what that record says about you. Sending agents to open PRs across projects you've never used may lead prospective collaborators to question your technical judgment and your respect for maintainers' time. A single well-chosen fix that you can explain and see through review can do more for your reputation than dozens of automated PRs.

### Enforcement

Maintainers reserve the right to enforce these policies as they see fit. They may close or ignore issues and pull requests without providing an explanation. Maintainers may also hide comments or ban contributors from participating in the project. Please do not take this personally, maintainers have very limited time and must prioritize their efforts accordingly. We are willing to offer guidance and support to contributors who demonstrate genuine engagement with the goals of the ArviZ project.


## Contributing code

1. Set up a Python development environment
   (advice: use [venv](https://docs.python.org/3/library/venv.html),
   [virtualenv](https://virtualenv.pypa.io/), or [miniconda](https://docs.conda.io/en/latest/miniconda.html))
2. Install tox: `python -m pip install tox`
3. Clone the repository
4. Start a new branch off main: `git switch -c new-branch main`
5. Install dependencies `tox devenv -e test .venv`. You may need to install some extra dependencies `pip install pre-commit pylint`.
   (change `.venv` for your environment path)
6. Make your code changes
7. Check that your code follows the style guidelines of the project: `tox -e check`
8. (optional) Build the documentation: `tox -e docs`, or `tox -e nogallerydocs` to skip the example gallery, which is much faster
9. Run the tests: `tox -e test`
   (see the [testing guide](docs/source/contributing/testing.md) for running part of them or skipping a plotting backend)
10. Commit, push, and open a pull request!

For more details, see the [ArviZ contributing guide](https://python.arviz.org/en/latest/contributing/index.html).
