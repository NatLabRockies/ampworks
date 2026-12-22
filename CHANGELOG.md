# ampworks Changelog

## [Unreleased](https://github.com/NatLabRockies/ampworks)

### New Features
- Add `show` to `_render_plotly` and `_render_bokeh` to toggle off in save-only cases ([#39](https://github.com/NatLabRockies/ampworks/pull/39))
- Implement new `columns` functions to add capacity and energy values to a `Dataset` ([#37](https://github.com/NatLabRockies/ampworks/pull/37/commits))
- Put a new `_std_head` module within `_core` to optimize use of standard names across package ([#36](https://github.com/NatLabRockies/ampworks/pull/36))
- Add `_rate` and `_sequencing` submodules to the `columns` for power, C-rate, etc ([#35](https://github.com/NatLabRockies/ampworks/pull/35))
- Add new `columns` module and move toward new API with `add_*` functions ([#34](https://github.com/NatLabRockies/ampworks/pull/34))
- Allow unit overrides to `HeaderAliases` to help ensure self-consistent standardizations ([#32](https://github.com/NatLabRockies/ampworks/pull/32))
- New `interactive_plotly` and `interactive_bokeh` methods with `kind` line/scatter option ([#31](https://github.com/NatLabRockies/ampworks/pull/31))
- New hidden `auxiliary` module for repeated logic across package (only for devs, for now) ([#30](https://github.com/NatLabRockies/ampworks/pull/30))

### Deprecations
- All uses of the `inplace` argument are removed due to upcoming pandas deprecation ([#42](https://github.com/NatLabRockies/ampworks/pull/42))
- The `labels` module is fully removed, with functionality moved to `columns` ([#34](https://github.com/NatLabRockies/ampworks/pull/34))
- `interactive_xy_plot` deprecated in favor of `interactive_plotly` ([#31](https://github.com/NatLabRockies/ampworks/pull/31))

### Optimizations
- Vectorize `add_relative_time`, removing a per-group `.transform` callable ([#35](https://github.com/NatLabRockies/ampworks/pull/35))
- Vectorize `add_state`, `_ah_wh`, and remove `.transform` from `_instance_nums` ([#34](https://github.com/NatLabRockies/ampworks/pull/34))
- Move backend datasets for examples and tests to `.parquet` formats ([#34](https://github.com/NatLabRockies/ampworks/pull/34))

### Bug Fixes
- Remove use of `eval` from dQdV GUI and protect from DNS rebinding ([#48](https://github.com/NatLabRockies/ampworks/pull/48))
- Fix typo in the LLI standard deviation inventory equation ([#48](https://github.com/NatLabRockies/ampworks/pull/48))
- Read non-UTF-8 delimited files and scan more rows when inferring column dtypes ([#43](https://github.com/NatLabRockies/ampworks/pull/43))
- Fix broken `dqdv` GUI by ensuring numpy floats are serializable ([#40](https://github.com/NatLabRockies/ampworks/pull/40))
- Extra tabs in some `.txt` files were creating read errors, now ignore ragged columns ([#31](https://github.com/NatLabRockies/ampworks/pull/31))

### Breaking Changes
- Make all optional args keyword only, except first in cases of all kwarg signatures ([#44](https://github.com/NatLabRockies/ampworks/pull/44))
- `HeaderAliases` keywords are now snake_case (e.g., `seconds=`, `amps=`) ([#43](https://github.com/NatLabRockies/ampworks/pull/43))
- Replace `Dataset.zero_time()` with `zero_reference(columns, method=...)` to re-zero any columns ([#43](https://github.com/NatLabRockies/ampworks/pull/43))
- Modify keyword arguments in `columns` module for consistency, don't use `alias` ([#43](https://github.com/NatLabRockies/ampworks/pull/43))
- `HeaderAliases` requires conversion info for quantities that have units, given as `AliasMap` ([#32](https://github.com/NatLabRockies/ampworks/pull/32))

### Chores
- Use literal standard names (e.g., `'Seconds'`) as `columns` defaults ([#43](https://github.com/NatLabRockies/ampworks/pull/43))
- Update workflows to use Python 3.15 as upper bound; test with `[gui]` on codecov ([#41](https://github.com/NatLabRockies/ampworks/pull/41))
- Prepare for re-write of `_core` by adding `_core/_backend` submodule, with tests ([#38](https://github.com/NatLabRockies/ampworks/pull/38))
- Move all hidden methods and functions to end of classes and files for consistency ([#33](https://github.com/NatLabRockies/ampworks/pull/33))
- Add `tool.coverage` to `pyproject.toml` for excluding common statements ([#33](https://github.com/NatLabRockies/ampworks/pull/33))
- Use base class `_RangeLabel` for both cycle and section labels ([#29](https://github.com/NatLabRockies/ampworks/pull/29))

## [v0.1.0](https://github.com/NatLabRockies/ampworks/tree/v0.1.0)

### New Features
- The core `Dataset` class now has methods to enforce monotonicity and re-zero time ([#28](https://github.com/NatLabRockies/ampworks/pull/28))
- New `aggregate_over_x` function in `mathutils` for getting stats over replicates ([#28](https://github.com/NatLabRockies/ampworks/pull/28))
- Expose `standardize_headers` function and add options for custom headers and extra columns ([#27](https://github.com/NatLabRockies/ampworks/pull/27))
- Add a new module for labeling data with human-readable step, cycle, section names ([#26](https://github.com/NatLabRockies/ampworks/pull/26))
- New `_checks` module to help developers streamline raising some exceptions ([#25](https://github.com/NatLabRockies/ampworks/pull/25))
- Change backend `read` functions to use `polars`, improving read speeds ([#24](https://github.com/NatLabRockies/ampworks/pull/24))
- New `ocv` module with `match_peaks` function and supporting `DqdvSpline` ([#14](https://github.com/NatLabRockies/ampworks/pull/14))
- Add `hppc` subpackage to extract impedance from HPPC protocols ([#12](https://github.com/NatLabRockies/ampworks/pull/12))
- Update dQdV GUI figure to gridspec with electrode voltages ([#10](https://github.com/NatLabRockies/ampworks/pull/10))
- New `RichTable` container with column validation ([#9](https://github.com/NatLabRockies/ampworks/pull/9))
- Include standard deviations in dQdV fits ([#8](https://github.com/NatLabRockies/ampworks/pull/8))
- Add `utils` subpackage with a handful of basic utilities ([#7](https://github.com/NatLabRockies/ampworks/pull/7))
- New `ici` and `datasets` modules, and `Dataset` class... needs tests ([#4](https://github.com/NatLabRockies/ampworks/pull/4))
- Add version warning banner to docs for dev and older releases ([#3](https://github.com/NatLabRockies/ampworks/pull/3))
- Complete overhaul to `plotutils` for shorter, modular use ([#2](https://github.com/NatLabRockies/ampworks/pull/2))

### Optimizations
- Store custom plotly template and config in `_style` module ([#10](https://github.com/NatLabRockies/ampworks/pull/10))
- Added tests for `gitt.extract_params` ([#6](https://github.com/NatLabRockies/ampworks/pull/6))
- Added tests for `ici.extract_params` ([#5](https://github.com/NatLabRockies/ampworks/pull/5))

### Bug Fixes
- Catch when `NaN` is present when parsing for headers in excel files ([#23](https://github.com/NatLabRockies/ampworks/pull/23))
- Force the `cell` dataset of the `DqdvFitter` to require an Ah column ([#19](https://github.com/NatLabRockies/ampworks/pull/19))
- Update patching policy for releases, use `spellcheck` in nox pre-commit ([#13](https://github.com/NatLabRockies/ampworks/pull/13))
- Readers missing name-only columns, e.g., `testtime` ([#8](https://github.com/NatLabRockies/ampworks/pull/8))

### Breaking Changes
- Complete overhaul to `plotutils` for shorter, modular use ([#2](https://github.com/NatLabRockies/ampworks/pull/2))

### Chores
- Improve test coverage for the `dqdv` module, emphasizing the `DqdvFitter` ([#24](https://github.com/NatLabRockies/ampworks/pull/24))
- Enable and configure `codecov` for tracking test coverage and comparing PRs ([#21](https://github.com/NatLabRockies/ampworks/pull/21))
- Organize example datasets by module to improve discovery and scalability ([#20](https://github.com/NatLabRockies/ampworks/pull/20))
- Remove `flake8` and `autopep8` and use `ruff` for linting/formatting instead ([#18](https://github.com/NatLabRockies/ampworks/pull/18))
- Make GitHub hyperlinks reference new org name `NREL` -> `NatLabRockies` ([#17](https://github.com/NatLabRockies/ampworks/pull/17))
- Add project overview page to development section in documentation ([#16](https://github.com/NatLabRockies/ampworks/pull/16)) 
- Rebrand NREL to NLR, and include name change for Alliance as well ([#15](https://github.com/NatLabRockies/ampworks/pull/15))

## [v0.0.1](https://github.com/NatLabRockies/ampworks/tree/v0.0.1)
This is the first release of `ampworks`. Main features/capabilities are listed below.

### Features
- Processing routines for degradation mode analysis
- Functions to extract parameters from GITT data

### Notes
- Still in development, API likely to change as software matures
- Documentation available on [Read the Docs](https://ampworks.readthedocs.io/)
