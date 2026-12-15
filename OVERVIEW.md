# Overview

## Introduction

This project was originally designed for developing a new regression framework for Southern Ocean surface carbon estimation. Since Argo data provides global ocean coverage of a suite of useful tracers, including temperature, salinity, oxygen, nitrate, pH, and backscatter, we generalized the code to allow users to specify: 

1. A study region over which to query Argo training data
2. Surface-only or depth-resolved estimation
3. Input features, with options to retrieve external datasets (e.g. ERA5) from Earthmover
4. Clustering choices for classifying Argo profiles using subsurface T/S (GMM; [Jones et al. 2023](https://doi.org/10.5194/os-19-857-2023))
3. Machine learning algorithms (sklearn) and associated hyperparameter tuning grids
4. Type of cross-validation (either by simple k-fold, by platform, or by spatial clustering) to compare models

The code also provides options for integration with HPC resources.


## How to set up your own model

Each study can be configured using its own .toml file ([setup instructions](notes/config-file-setup.md)). 
We recommend starting with the [example workflow](example-workflow-drake.md) which goes through a small depth-resolved example run for oxygen estimation in the Drake Passage. The corresponding config file is in the folder [`configs/`](configs/example_drake.toml). You can also automate the example run using pixi, as described  in the primary [`README`](README.md).


You can then copy the `configs/example.toml` file and edit the fields to suit the study of interest. 

### Analyzing results
Follow the instructions in the example workflow to generate a set of results.  To analyze results, you can use the plotting functions in the folder [`scripts/plots`](scripts/plots/) to output basic figures for performance. These are saved into the project folder created as part of the .toml configuration file. 

Here are two plots from the results of the Drake Passage example workflow. 

![Error distributions from Drake Passage](/scripts/plots/error_distributions_pc4_gmm2_dbar1000_RFR_profileCV_grid_rfr_test.png)

![Errors by depth](/scripts/plots/errors_by_depth_pc4_gmm2_dbar1000_RFR_profileCV_grid_rfr_test.png)


### Recommendations for model development

This code was used to develop a larger model to estimate the pCO2 over the Southern Ocean ([PRIMS product](configs/)), which also utilizes data from the Surface Ocean CO2 Atlas. We refer to this study to make recommendations for model development. 

- Selecting a study region: the study region should be large enough to provide enough data, while being specific to the application of interest. Since statistical relationships between ocean variables vary by region and over time, we recommend choosing a spatial window. Since PRIMS was intended to be applied to Core-Argo profiles between 2014-2023 over the Southern Ocean, we selected the same temporal and spatial bounds for training. 


Example from PRIMS: (a) locations of training data over 2014-2023, (b) locations of intended application on Core-Argo data over the same period.
![Example training region](example-images/example_training_application_region.png)

- Selecting cross-validation type


## Using pixi to automate steps in the workflow

[`pixi.toml`](pixi.toml) defines a task for each stage of the workflow, so you can run a stage with one command instead of calling each script yourself. Run `pixi task list` to see them all with their descriptions. All commands below are run from the repo root.

| Task | Function |
|---|---|
| `float-import` | L0–L3: download, QC, open-ocean mask and regrid the Argo floats |
| `era5-points` | ERA5 values at each float profile, read from Earthmover |
| `feature-addition` | P1: regression features at each profile |
| `clustering` | P2: fit the clustering, then classify each dataset |
| `regression-prep` | training, test and application inputs for the models |
| `modeling` | nested CV, then the final models, then an error summary |
| `error-summary` | the CV and test errors of the latest model run |
| `example` | the whole Drake Passage example, from download to errors |

**Using the tasks with your own config.** Each stage task takes the config file first, then the datasets or the model settings. Without them, a task uses the Drake Passage example:

```bash
C=configs/my_region.toml
pixi run float-import $C "core bgc"
pixi run era5-points $C "core bgc"        # only with [P1.era5] source = "public"
pixi run feature-addition $C "core bgc"
pixi run clustering $C "core bgc"
pixi run regression-prep $C
pixi run modeling $C RFR rfr_test         # config, algorithm, tuning grid
```

The data steps skip outputs that already exist. If a step fails partway, for example during a download, rerun the same command and it picks up where it stopped.

**Making your own task.** To run your whole study with one command, add a task to `pixi.toml` that chains the stage tasks with your config. [`example-atlantic-depth`](pixi.toml) is built this way:

```toml
[tasks.my-region]
description = "My study, from download to model errors"
depends-on = [
  { task = "float-import", args = ["configs/my_region.toml", "core bgc"] },
  { task = "feature-addition", args = ["configs/my_region.toml", "core bgc"] },
  { task = "clustering", args = ["configs/my_region.toml", "core bgc"] },
  { task = "regression-prep", args = ["configs/my_region.toml"] },
  { task = "modeling", args = ["configs/my_region.toml", "XGB", "xgb_test"] },
]
```

Then `pixi run my-region` runs every stage in order. Add `era5-points` before `feature-addition` if your config reads ERA5 from Earthmover. A task can also run its own command, with `cmd = "python scripts/plots/results_error_distributions.py --config configs/my_region.toml"`, for example to make your figures after each run. See the [pixi tasks documentation](https://pixi.sh/latest/workspace/advanced_tasks/) for more options.

A few things to know:
- **Changing the config of an existing run.** A run refuses a config that differs from the copy saved in its run folder. Options added after a chained task's name, such as `pixi run example --update-config`, are not passed on to the steps it runs. After changing a config, run the first step that needs updating as a script with `--update-config`, then use the tasks again (see [`example-workflow-drake.md`](example-workflow-drake.md)).
- **ERA5 from an Earthmover account.** With `[P1.era5] source = "earthmover"`, run the ERA5 step in the `arraylake` environment: `pixi run -e arraylake era5-points $C "core bgc"`.
- **Clustering choices.** To try another clustering, such as a different number of classes, run the scripts directly with `--n-gmm` and the other clustering options. The tasks always use the clustering settings in the config.


## Acknowledgments

This work was done in collaboration with Scott Henderson as part of the UW eScience Institute's 'Data Science & AI Accelerator (2026). The original PRIMS project was funded by [SOCCOM3](https://soccom.org/).

Argo (2025). Argo float data and metadata from Global Data Assembly Centre (Argo GDAC) – Snapshot of Argo GDAC of January 2025. SEANOE. https://doi.org/10.17882/42182#116315

