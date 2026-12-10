# TeraChem servers

TeraChem servers through the tcpb client: `terachem-fe` and `terachem-pbs`.

`terachem-fe` talks to a TeraChem frontend server and `terachem-pbs` to a TeraChem protocol-buffer server (`terachem -s <port>`), keeping TeraChem and its GPU state running between calculations. Install the client with `qccodec[tcpb]`.

The whole `ProgramInput` is handed to the tcpb client, which builds the server job itself. `model.method` must be a method the server protocol knows (`hf`, `b3lyp`, `wb97x`, ...); unrestricted runs set `{"restricted": False, "closed_shell": False}` rather than a "u" prefix; other `keywords` follow TeraChem's `tc.in` names, with values sent as text (write `"yes"`/`"no"`, not booleans).

The client finds the server through the environment variables `TCPB_HOST` and `TCPB_PORT` (`terachem-pbs`) or `TCPB_FRONTEND_HOST` and `TCPB_FRONTEND_PORT` (`terachem-fe`), read when tcpb is first imported; nothing in `ProgramInput` sets them.

Calculation types: `energy` and `gradient`.

tcpb 0.16.0 builds outputs with the pre-0.19 qcdata models, so this codec refuses to run with it; it needs a tcpb release built against current qcdata.

## Examples

Each script runs as written. Copy it, delete the options you don't need, and run it with `python script.py`. They live in the repository's [`examples/`](<https://github.com/atomsforhumanity/qccodec/tree/master/examples>) folder.

### `terachem-fe`: energy and gradient

[`examples/terachem-fe/single_point.py`](<https://github.com/atomsforhumanity/qccodec/blob/master/examples/terachem-fe/single_point.py>)

```python
"""TeraChem frontend server single point: energy or gradient.

Requires: ``pip install "qccompute" "qccodec[tcpb]"`` (the tcpb client) and a running
TeraChem frontend; this machine needs no TeraChem install. TeraChem itself runs on a
machine with an NVIDIA CUDA GPU and a TeraChem license. The codec refuses tcpb 0.16.0,
which predates the current qcdata models; it needs a newer tcpb release.

The frontend is a TeraChem protocol-buffer server (``terachem -s 11111``) paired with
an HTTP file server (port 8080 by default) over the server's scratch directory, as in
the Docker images at https://hub.docker.com/r/mtzgroup/terachem. Compared with
``terachem-pbs`` (see examples/terachem-pbs/), the file server lets the client upload
starting orbitals and download TeraChem's output and scratch files.

How the codec talks to the server (tcpb docs: https://mtzgroup.github.io/tcpb-client/):

- The client connects to TCPB_HOST:TCPB_PORT (default 127.0.0.1:11111) and the file
  server at TCPB_FRONTEND_HOST:TCPB_FRONTEND_PORT (default 127.0.0.1:8080). Set these
  environment variables before running, or in the script before ``compute`` as below.
- ``model.method`` must be one of the methods the server protocol knows: "hf",
  "b3lyp", "pbe0", "wb97x", "wb97xd3", "camb3lyp", "blyp", "pbe", "svwn", ...
  Do not prefix "u" for unrestricted; set ``"restricted": False`` (and
  ``"closed_shell": False`` for open shells) in ``keywords`` instead.
- All other ``keywords`` are sent as tc.in options with ``str(value)``, so write
  TeraChem's own values: "yes"/"no", not True/False.
- Starting orbitals: put TeraChem's ``c0`` file (or ``ca0`` and ``cb0``) as bytes in
  ``ProgramInput.files``; the client uploads it and sets the ``guess`` keyword.
- Only energies and gradients are supported.
"""

import os

from qccompute import compute
from qcdata import CalcType, Model, ProgramInput, Structure

calctype = CalcType.gradient  # or CalcType.energy

# Where the TeraChem frontend listens; set before compute() imports the tcpb client.
os.environ.setdefault("TCPB_HOST", "127.0.0.1")
os.environ.setdefault("TCPB_PORT", "11111")
os.environ.setdefault("TCPB_FRONTEND_HOST", "127.0.0.1")
os.environ.setdefault("TCPB_FRONTEND_PORT", "8080")

# Coordinates are in bohr (Structure.from_xyz / Structure.open read angstrom files).
structure = Structure(
    symbols=["O", "H", "H"],
    geometry=[[0.0, 0.0, 0.0], [0.524, 1.687, 0.48], [1.146, -0.45, -1.354]],
    charge=0,
    multiplicity=1,
)

prog_input = ProgramInput(
    program="terachem-fe",
    calctype=calctype,
    structure=structure,
    model=Model(
        method="wb97xd3", basis="def2-svp"
    ),  # wB97X-D3: TeraChem has no wB97X-D3BJ
    keywords={
        # tc.in options, as strings TeraChem understands:
        "purify": "no",
        "convthre": "1e-6",  # SCF convergence
        "maxit": "100",  # SCF iterations
        # "pcm": "cosmo",  # implicit solvent
        # "epsilon": "78.39",
        #
        # Open shells (also set structure multiplicity):
        # "restricted": False,  # unrestricted (UHF/UKS)
        # "closed_shell": False,
    },
    # Starting orbitals from an earlier TeraChem run:
    # files={"c0": open("c0", "rb").read()},
)

output = compute(prog_input)

results = output.results
print("Energy (Hartree):", results.energy)
if results.gradient is not None:
    print("Gradient (Hartree/bohr):\n", results.gradient)
print("Mulliken charges:", results.extras.get("charges"))
print("Files from the server:", sorted(results.files))
```

### `terachem-pbs`: energy and gradient

[`examples/terachem-pbs/single_point.py`](<https://github.com/atomsforhumanity/qccodec/blob/master/examples/terachem-pbs/single_point.py>)

```python
"""TeraChem protocol-buffer server single point: energy or gradient.

Requires: ``pip install "qccompute" "qccodec[tcpb]"`` (the tcpb client) and a running
TeraChem server; this machine needs no TeraChem install. TeraChem itself runs on a
machine with an NVIDIA CUDA GPU and a TeraChem license. The codec refuses tcpb 0.16.0,
which predates the current qcdata models; it needs a newer tcpb release.

Start the server on the GPU machine with ``terachem -s 11111`` (the port), or with the
Docker image at https://hub.docker.com/r/mtzgroup/terachem. The server keeps
TeraChem and its GPU state loaded between calculations, so repeated single points
(dynamics, scans, optimizers driving TeraChem) skip TeraChem's start-up cost.

How the codec talks to the server (tcpb docs: https://mtzgroup.github.io/tcpb-client/):

- The client connects to TCPB_HOST:TCPB_PORT (default 127.0.0.1:11111). Set these
  environment variables before running, or in the script before ``compute`` as below.
  An SSH tunnel (``ssh -L 11111:localhost:11111 gpu-host``) reaches a remote server.
- ``model.method`` must be one of the methods the server protocol knows: "hf",
  "b3lyp", "pbe0", "wb97x", "wb97xd3", "camb3lyp", "blyp", "pbe", "svwn", ...
  (``tcpb.terachem_server_pb2.JobInput.MethodType``). Do not prefix "u" for
  unrestricted; set ``"restricted": False`` (and ``"closed_shell": False`` for open
  shells) in ``keywords`` instead.
- All other ``keywords`` are sent as tc.in options with ``str(value)``, so write
  TeraChem's own values: "yes"/"no", not True/False.
- Only energies and gradients are supported; for Hessians and optimizations run
  TeraChem directly (``program="terachem"``) or drive this server with geomeTRIC.
"""

import os

from qccompute import compute
from qcdata import CalcType, Model, ProgramInput, Structure

calctype = CalcType.gradient  # or CalcType.energy

# Where the TeraChem server listens; set before compute() imports the tcpb client.
os.environ.setdefault("TCPB_HOST", "127.0.0.1")
os.environ.setdefault("TCPB_PORT", "11111")

# Coordinates are in bohr (Structure.from_xyz / Structure.open read angstrom files).
structure = Structure(
    symbols=["O", "H", "H"],
    geometry=[[0.0, 0.0, 0.0], [0.524, 1.687, 0.48], [1.146, -0.45, -1.354]],
    charge=0,
    multiplicity=1,
)

prog_input = ProgramInput(
    program="terachem-pbs",
    calctype=calctype,
    structure=structure,
    model=Model(
        method="wb97xd3", basis="def2-svp"
    ),  # wB97X-D3: TeraChem has no wB97X-D3BJ
    keywords={
        # tc.in options, as strings TeraChem understands:
        "purify": "no",
        "convthre": "1e-6",  # SCF convergence
        "maxit": "100",  # SCF iterations
        # "pcm": "cosmo",  # implicit solvent
        # "epsilon": "78.39",
        #
        # Open shells (also set structure multiplicity):
        # "restricted": False,  # unrestricted (UHF/UKS)
        # "closed_shell": False,
        #
        # Extra results from the server:
        # "bond_order": True,  # Meyer bond orders in results.extras
        # "mo_output": True,  # MO coefficients and AO data in results.extras
    },
)

output = compute(prog_input)  # timeout=... does not apply: the call runs in Python

results = output.results
print("Energy (Hartree):", results.energy)
if results.gradient is not None:
    print("Gradient (Hartree/bohr):\n", results.gradient)
print("Mulliken charges:", results.extras.get("charges"))
```
