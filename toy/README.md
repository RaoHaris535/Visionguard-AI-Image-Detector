# Tool labs

The assessment warm-ups are isolated from the production pipeline:

- `scripts/toy_dvc_lab.sh` creates an independent Git/DVC repository, commits two CSV versions,
  checks out the older data, returns to the newer revision, pushes it to a local DVC remote, deletes
  the working copy, and restores it with `dvc pull`.
- `scripts/toy_mlflow.py` trains a small MNIST classifier and logs parameters, epoch metrics, a plot,
  and the model. Run it twice with different learning rates locally, then once with DagsHub settings.
- `scripts/toy_keras_tuner.py` uses random search to compare hidden-unit and learning-rate choices on
  Fashion-MNIST.
- The separate [visionguard-ci-lab](https://github.com/RaoHaris535/visionguard-ci-lab) repository
  preserves the required red-to-green GitHub Actions matrix demonstration. Run `47007964533` fails
  on Python 3.11 and 3.12; run `47008037777` passes on both versions after the assertion is fixed.

Generated workspaces and run artifacts are intentionally ignored because they contain nested Git/DVC
metadata or machine-generated experiment outputs.
