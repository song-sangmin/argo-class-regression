# Setting up a config file for your own study

Every step of the workflow reads its settings from one `.toml` config file: where the data goes, which Argo floats to download, how to cluster them, what to predict and how to test the models. This note goes through the config section by section, in the order the workflow uses them, and says what to change for your own study.

## Start from an example

Copy one of the example configs in [`configs/`](../configs/) and give the copy a new name:

| Start from | When your study is |
|---|---|
| [`example.toml`](../configs/example.toml) | surface only: one value per profile, e.g. surface oxygen |
| [`example_drake.toml`](../configs/example_drake.toml) | depth-resolved: one value per pressure level, e.g. oxygen from 0 to 1000 dbar; also reads ERA5 from Earthmover |

```bash
cp configs/example.toml configs/my_study.toml
```

Before changing anything, run the [Drake Passage example](../example-workflow-drake.md) once. It takes a few minutes and shows what each step produces.

Two rules apply to the whole file:
- Relative paths are relative to the config file, not to where you run a script.
- The workflow saves a copy of the config in the run folder. If you later edit the config, a script refuses to run until you pass `--update-config` once. This keeps you from mixing outputs made with different settings by accident.

## `[run]`: name, folder and years

```toml
[run]
name = "my_study"
data_root = "../x_data"            # run folder: <data_root>/<name>/
years = [2018, 2019, 2020, 2021, 2022]
ref_time = "2018-01-01"            # origin of linear_time / yearday (days)
```

- **`name`** names the run folder and, by default, the model result files. Use a new name for each study.
- **`data_root`** is where the run folder goes. Every output is written inside `<data_root>/<name>/`, in subfolders for each step (`L0/`, `L1-qc/`, ..., `P2/<pcm>/`, `regression/<pcm>/`, `model-optimization/<pcm>/`). The full list of output files is `DEFAULT_FILES` in [`src/argoclare/pipeline.py`](../src/argoclare/pipeline.py).
- **`years`** are all the years to download and process: training, test and application years together.
- **`ref_time`** is the start date for the time features (`linear_time` counts days since it). The first day of your first year is a good choice.

## `[region]`: where and how deep

```toml
[region]
box = [-70, -50, -65, -55]         # lon_min, lon_max, lat_min, lat_max
pres = [0, 1000]                   # dbar
```

- **`box`** is the longitude and latitude range of the floats to download.
- **`pres`** is the pressure range to download. It has to reach the deepest level that the clustering (`[P2] dbar_limit`) or a depth-resolved target uses.

Larger boxes and more years mean longer downloads. Try a small box and one or two years first to check the whole workflow, then extend it.

## `[L0]`: downloading the floats

```toml
[L0.fetcher]
mode = "expert"
params = "all"
parallel = true
chunks_maxsize = { time = 30 }

[L0.core]
source = "erddap"

[L0.bgc]
source = "erddap"
```

These are [argopy](https://argopy.readthedocs.io) download options, and the defaults work for most studies.
- **`core`** floats measure temperature and salinity. **`bgc`** floats also measure biogeochemical variables such as oxygen, nitrate and pH.
- **`source = "erddap"`** downloads from the Ifremer ERDDAP server. ERDDAP data changes daily, so for a fixed, reproducible dataset use `source = "gdac"` with a local copy of a GDAC snapshot, set as `[files] gdac`.
- **`chunks_maxsize`** splits each year into 30-day requests. Smaller chunks help if the server times out.

## `[L1]`: quality control

```toml
[L1]
use_flags = ["1", "2", "5", "8"]
core_qc_vars = ["temperature_qc", "salinity_qc", "pressure_qc", "time_qc", "position_qc"]
bgc_qc_vars = ["pH_qc"]
bgc_vars = ["pH", "oxygen"]
```

- **`use_flags`** are the Argo QC flags to keep: 1 good, 2 probably good, 5 value changed, 8 estimated.
- **`core_qc_vars`** are the variables whose flags must be good for an observation to be kept.
- **`bgc_vars`** are the BGC variables to keep. Add your target here, e.g. `"nitrate"`.
- **`bgc_qc_vars`** are extra QC checks for the bgc floats. A filter here drops every observation without a good value, including floats that never measured that variable. To keep those floats, leave this empty and QC your target in `[L3] qc_masked_vars` instead, as `example_drake.toml` does for oxygen.

## `[L2]`: open-ocean mask

```toml
[L2]
bathy_lim = -1000                  # keep profiles where GEBCO elevation < bathy_lim (m)
```

Keeps only profiles in water deeper than 1000 m. This needs a bathymetry grid covering your region, set as `[files] bathy` (see [`[files]`](#files-external-inputs)).

## `[L3]`: regridding to standard pressure levels

```toml
[L3]
surface_max = 25
bgc_vars = ["oxygen"]
qc_masked_vars = ["oxygen"]
```

L3 puts each profile on standard pressure levels and adds the mixed layer depth.
- **`surface_max`** is how deep (dbar) the shallowest observation may be for a profile to count as having a surface value.
- **`bgc_vars`** are the BGC variables to regrid along with temperature and salinity. Include your target.
- **`qc_masked_vars`** sets a variable to NaN wherever its QC flag is not in `[L1] use_flags`, before regridding. Use it for a target you left out of `[L1] bgc_qc_vars`.

## `[P1]`: features at each profile

```toml
[P1]
features = ["CT", "SA", "max_solar_rad", "wind_speed", "atmos_pres_atm"]
```

P1 adds the input features for the models at each profile. Some need no extra data, and others come from external gridded files:

| Feature | Source |
|---|---|
| `CT`, `SA`, `mld`, `mlp`, `log_mld` | the float itself (surface values and mixed layer depth) |
| `linear_time`, `ydcos`, `ydsin`, `max_solar_rad` | the profile's time and position |
| `atmos_pres_atm`, `atmos_pres_Pa` | ERA5 sea level pressure |
| `wind_speed` | ERA5 10 m wind |
| `SST_era5` | ERA5 sea surface temperature (Earthmover only) |
| `adt` | CMEMS sea surface height |
| `sea_ice` | NSIDC sea ice concentration (`seaice_days_before = N` also adds a past N-day mean) |
| `atmos_co2_ppm`, `pco2_atmos`, `delta_pco2` | NOAA marine boundary layer CO2, plus ERA5 pressure |

List every feature you might want here, not only the ones you plan to use first. You can then try different model features in `[regression]` without rerunning P1.

### `[P1.era5]`: ERA5 from Earthmover

ERA5 variables can be read from local files (`source = "file"`, with `[files] era5_slp` and `era5_wind`) or from Earthmover's cloud copy of ERA5, which saves downloading them:

```toml
[P1.era5]
source = "public"                  # Earthmover's public bucket, no account needed
bucket = "earthmover-icechunk-era5"
prefix = "icechunkV2"
region = "us-east-1"
group = "single/temporal"
snapshot = "VKGPX45BPEQJMVZZXZEG"  # fixed version of the data, so reruns get the same values
```

With `public` or `earthmover`, run `pixi run era5-points` before P1. To use an Earthmover account instead, see [`earthmover-setup.md`](earthmover-setup.md).

## `[P2]`: clustering the profiles

```toml
[P2]
n_pca = 4
n_gmm = 2
dbar_limit = 1000
fit_datasets = ["core", "bgc"]
float_gapfill_days = 12
```

P2 groups the profiles into clusters by their temperature and salinity structure, using a Gaussian mixture model ([Jones et al. 2023](https://doi.org/10.5194/os-19-857-2023)). The regression then fits and evaluates the models separately in each cluster.
- **`n_pca`** is the number of principal components the T/S profiles are reduced to before clustering.
- **`n_gmm`** is the number of clusters. More clusters can capture more water masses, but each cluster then has fewer training profiles. Check that every cluster has enough BGC profiles for training.
- **`dbar_limit`** is the depth (dbar) down to which T/S is used. It has to be within `[region] pres`.
- **`fit_datasets`** are the datasets the clustering is fit on. Fitting on core and BGC floats together uses many more profiles.
- **`float_gapfill_days`**: a sample that couldn't be classified gets its float's class from a profile within this many days.

These settings are combined into a tag such as `pc4_gmm2_dbar1000`, which names the clustering's output folder. To compare clusterings, run the clustering scripts with `--n-pca`, `--n-gmm` and `--dbar-limit`. Each choice writes to its own folder, so earlier fits are kept.

## `[regression]`: what to predict and how to test it

```toml
[regression]
train = ["bgc"]
trainval_years = [2019, 2020, 2021, 2022]
test_years = [2018]
application = "core"
exclude_training = true
features = ["CT", "SA", "max_solar_rad"]
drop_features = []
target = "oxygen"
cv_type = "profile"
n_outer = 5
n_inner = 2
```

**Data**
- **`train`** are the datasets with the target, used to train the models (usually `bgc`).
- **`trainval_years`** are used for training and cross-validation. **`test_years`** are held out completely and used only to test the final models. Pick test years that have profiles in every cluster.
- **`application`** is the dataset the final models are applied to (usually `core`, to estimate the target where it wasn't measured). With **`exclude_training`**, profiles that are also training samples are left out.
- **`lat_range = [south, north]`** (optional) keeps only samples in that latitude band.

**Target and features**
- **`target`** is the variable to predict. Surface-only runs (`example.toml`) use the shallowest value of each profile. With **`target_qc_flags`**, only target values with these QC flags are used.
- **`features`** are the model inputs. Each must be in `[P1] features`, or be a pressure-level variable for depth-resolved runs. **`drop_features`** removes some without editing the list.
- **`ice_threshold`** and **`min_ice_profiles`**: clusters with more than `min_ice_profiles` training profiles where `sea_ice` is above `ice_threshold` keep `sea_ice` as a feature. Other clusters drop it. This applies only if `sea_ice` is a feature.

**Depth-resolved runs** (`example_drake.toml`)
- **`depth_resolved = true`** makes one training row per profile and pressure level, instead of one per profile.
- **`pressure_levels = [start, stop, step]`** (dbar) are the levels to use, on the L3 grid (every 5 dbar to 1000 dbar).
- Add `"pressure"` and the level variables (`CT`, `SA`, `sigma0`) to `features`. Profile values such as `wind_speed` are repeated on every level.
- Depth-resolved application sets are large. Write them as parquet by setting `[files] reg_application` to a `.parquet` path.

**Cross-validation**
- **`cv_type`** sets how samples are split into folds:

  | `cv_type` | Each fold holds out | Use when |
  |---|---|---|
  | `"profile"` | whole profiles (all their levels) | few floats; the default for small studies |
  | `"platform"` | whole floats (and ship cruises) | many floats per cluster; the strictest test of new floats |
  | `"kmeans"` | geographic regions within each cluster | testing how well models extend to unsampled areas |

- **`n_outer`** is the number of outer folds, which estimate the error (default 10). **`n_inner`** is the number of inner folds, used to tune hyperparameters (default 5). Lower both for small datasets or quick tests.
- **`results_prefix`** (optional) starts the model result file names. It defaults to `[run] name`.

The algorithm (`RFR`, `ERT`, `XGB` or `MLR`) and tuning grid (e.g. `rfr_test`, `rfr_full`, defined in [`tuning_grids.py`](../scripts/model-optimization/tuning_grids.py)) aren't set in the config. You choose them when you run the models: `pixi run modeling configs/my_study.toml XGB xgb_test`.

## `[files]`: external inputs

```toml
[files]
bathy = "{data_root}/external/GEBCO_2024_sub_ice_topo.nc"
# era5_slp = "{data_root}/external/era5/era5_mean_slp_yr{yr}.nc"
# adt = "{data_root}/external/cmems_adt_{yr}.nc"
```

Outputs of the workflow already have fixed names in the run folder, so `[files]` lists only data you download yourself:
- **`bathy`** (always needed): a GEBCO grid covering your region, from [gebco.net](https://www.gebco.net).
- **Gridded feature files**, only for the P1 features you listed:
  - `era5_slp` and `era5_wind`, unless ERA5 comes from Earthmover;
  - `adt` (CMEMS);
  - `seaice` (NSIDC);
  - `mbl_txt` (NOAA marine boundary layer CO2).
  
  `{yr}` in a path is replaced by each year, for files with one year each.
- **`socat_raw`** (optional): ship pCO2 data from [SOCAT](https://socat.info), as an extra training dataset.

You can also change where a workflow output goes by setting its name from `DEFAULT_FILES` here, e.g. `model_results` to keep model results on a different disk.

To check that every input exists before a long run:

```python
from argoclare import pipeline

pipeline.load('configs/my_study.toml').status()  # each [files] entry and whether it exists
```

## `[machines]`: running on another computer

```toml
[machines.nersc.run]
data_root = "/global/cfs/cdirs/<project>/<user>/argoclare-data"

[machines.nersc.files]
model_results = "$PSCRATCH/argoclare_runs/my_study/{pcm}"
```

A `[machines.<name>]` table replaces settings only on that machine, so the same config works on your laptop and on an HPC system. Choose a machine with `--machine <name>` or the `ARGOCLARE_MACHINE` environment variable; the NERSC sbatch scripts set it for you. Typically only `data_root` and `model_results` change. See "Running on an HPC system" in [`example-workflow-drake.md`](../example-workflow-drake.md).

## Checklist

1. Copy an example config and set a new `[run] name`, `data_root` and `years`.
2. Set `[region] box` and `pres`.
3. Add your target to `[L1] bgc_vars` and `[L3] bgc_vars`.
4. List the features you might want in `[P1] features`, and set `[P1.era5]` or the matching `[files]` entries.
5. Choose `[P2] n_gmm` and `dbar_limit`.
6. Set the `[regression]` years, `target`, `features` and `cv_type`.
7. Point `[files] bathy` at a grid covering your region, and check the inputs with `status()`.
8. Run the workflow, first on a small box or a few years: `pixi run float-import configs/my_study.toml "core bgc"` and the following steps (see [`OVERVIEW.md`](../OVERVIEW.md#using-pixi-to-automate-steps-in-the-workflow)).
