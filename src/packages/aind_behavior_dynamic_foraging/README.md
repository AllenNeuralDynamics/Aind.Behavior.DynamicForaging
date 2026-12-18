# aind-dynamic-foraging

![CI](https://github.com/AllenNeuralDynamics/Aind.Behavior.DynamicForaging/actions/workflows/dynamic-foraging-cicd.yml/badge.svg)
[![PyPI - Version](https://img.shields.io/pypi/v/aind-behavior-dynamic-foraging)](https://pypi.org/project/aind-behavior-dynamic-foraging/)
[![License](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

A repository for the Dynamic Foraging task and its associated curricula.

---

## 📋 General instructions

This repository follows the project structure laid out in the [Aind.Behavior.Services repository](https://github.com/AllenNeuralDynamics/Aind.Behavior.Services).

---

## 🔧 Prerequisites

[Pre-requisites for running the project can be found here](https://allenneuraldynamics.github.io/Aind.Behavior.Services/articles/requirements.html).

---

## 🚀 Deployment

For convenience, once third-party dependencies are installed, `Bonsai` and `python` virtual environments can be bootstrapped by running:

```powershell
./scripts/deploy.ps1
```

from the root of the repository.

## ⚙️ Generating settings files

The Dynamic Foraging task is instantiated by a set of three settings files that strictly follow a DSL schema. These files are:

- `task_logic.json`
- `rig.json`
- `session.json`

Examples on how to generate these files can be found in the `./Examples` directory of the repository. Once generated, these are the the only required inputs to run the Bonsai workflow in `./src/main.bonsai`.

The workflow can thus be executed using the [Bonsai CLI](https://bonsai-rx.org/docs/articles/cli.html):

```powershell
"./.bonsai/bonsai.exe" "./src/main.bonsai" -p SessionPath=<path-to-session.json> -p RigPath=<path-to-rig.json> -p TaskLogicPath=<path-to-task_logic.json>
```

However, for a better experiment management user experience, it is recommended to use the provided experiment launcher below.

### Starting and stopping over sprig

The workflow also serves `Start` and `Stop` over the [sprig](https://github.com/bruno-f-cruz/sprig) protocol, doing what the `START` and `STOP` buttons do.
It listens on all interfaces (`zmq://*`): port 5620 for requests and 5621 for events, so a local client connects to `zmq://localhost`.
The generated Python client is `aind_behavior_dynamic_foraging.protocol.DynamicForagingProtocol`.
The Python client needs the `protocol` extra: `pip install aind-behavior-dynamic-foraging[protocol]`.

The `ExperimentState` channel publishes `Running` and `HarpTimestamp` (Harp time in seconds) each time the experiment starts or stops, and a client that subscribes late receives the last value.

## [> ] CLI tools

### Task CLI

The platform exposes a few CLI tools to facilitate various tasks. Tools are available via:

```powershell
uv run dynamic-foraging <subcommand>
```

for a list of all sub commands available:

```powershell
uv run dynamic-foraging -h
```

You may need to install optional dependencies depending on the sub-commands you run.


## 🔍 Primary data quality-control

Once an experiment is collected, the primary data quality-control script can be run to check the data for issues. This script can be launcher using:

```powershell
uv run dynamic-foraging data-qc <path-to-data-dir>
```

## 🔄 Regenerating schemas

DSL schemas can be modified in `./src/packages/aind_behavior_dynamic_foraging/src/aind_behavior_dynamic_foraging/rig.py` (or `(...)/task_logic.py`).

Once modified, changes to the DSL must be propagated to `json-schema` and `csharp` API. This can be done by running:

```powershell
uv run dynamic-foraging regenerate
```
