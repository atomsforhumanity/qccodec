# qccodec

qccodec knows how to talk to quantum chemistry programs. For each program it has one **codec** that turns a [qcdata](<https://qcdata.docs.afh.org/>) `ProgramInput` into the program's native input files and command, and turns the program's output back into structured qcdata results.

Each codec is also a program that [qccompute](<https://qccompute.docs.afh.org/>) runs: qccodec registers it under qccompute's `qccompute.programs` entry points, and its adapter (`qccodec.CodecProgram`) encodes the input, runs the program in a scratch directory with its output captured and a deadline, and decodes the result. qccompute finds it by name, runs it on its thread count, and stores results. A thread request larger than the calculation's count (ORCA `pal`, Psi4 `-n`) is lowered to the count, with a `resource_capped` warning. An ML potential granted no GPU runs on the CPU; it warns `backend_fallback` only when it was granted one and still ran on the CPU. A calculation with nothing to converge (ML potentials, GFN-FF and non-SCC DFTB single points) meets an accuracy target (the shared keyword `accuracy`) as it is and records it as met, with no thresholds; every other codec refuses one with kind `unsupported`, since none turns a target into its program's thresholds yet.

## Install

```sh
python -m pip install "qccompute[qccodec]"
```

You also need the program itself; each [program page](<https://qccodec.docs.afh.org/next/programs/index.md>) says how to install it and get it found.

## Run a calculation

```python
from qcdata import CalcType, Model, ProgramInput, Structure
from qccompute import compute

prog_input = ProgramInput(
    program="psi4",
    calctype=CalcType.gradient,
    structure=Structure(
        symbols=["O", "H", "H"],
        geometry=[[0.0, 0.0, 0.0], [0.524, 1.687, 0.48], [1.146, -0.45, -1.354]],
    ),
    model=Model(method="wb97x-d3bj", basis="def2-tzvp"),
    keywords={"d_convergence": 1e-8},  # Psi4's own option names
)
output = compute(prog_input)
print(output.results.energy, output.results.gradient)
```

Every program page has complete, runnable scripts like this one for each calculation type it supports, with every common option shown and the program's quirks explained. Copy one, delete what you don't need, and run it.

## Supported programs

| `program` | Calculation types | Notes |
| --- | --- | --- |
| [`crest`](<https://qccodec.docs.afh.org/next/programs/crest/index.md>) | energy, gradient, hessian, optimization, conformer\_search | GFN-xTB and GFN-FF built in |
| [`dftbplus`](<https://qccodec.docs.afh.org/next/programs/dftbplus/index.md>) | energy, gradient, hessian, optimization | DFTB3, SCC-DFTB, DFTB, and xTB; parameter-set settings from qcref |
| [`geometric`](<https://qccodec.docs.afh.org/next/programs/geometric/index.md>) | optimization, transition\_state, irc | Drives any gradient program (`qccodec[geometric]`) |
| [`sella`](<https://qccodec.docs.afh.org/next/programs/sella/index.md>) | optimization, transition\_state, irc | Drives any gradient program; optional Hessian program (`qccodec[sella]`) |
| [`orca`](<https://qccodec.docs.afh.org/next/programs/orca/index.md>) | energy, gradient, hessian, optimization, transition\_state |  |
| [`psi4`](<https://qccodec.docs.afh.org/next/programs/psi4/index.md>) | energy, gradient, hessian, optimization, transition\_state | Any Psi4 method; point charges for QM/MM |
| [`terachem`](<https://qccodec.docs.afh.org/next/programs/terachem/index.md>) | energy, gradient, hessian, optimization | GPU quantum chemistry |
| [`terachem-fe`, `terachem-pbs`](<https://qccodec.docs.afh.org/next/programs/terachem-servers/index.md>) | energy, gradient | TeraChem servers through tcpb (`qccodec[tcpb]`) |
| [`xtb`](<https://qccodec.docs.afh.org/next/programs/xtb/index.md>) | energy, gradient, hessian, optimization | GFN0/1/2-xTB, GFN-FF, g-xTB; point charges for QM/MM |
| [`tblite`](<https://qccodec.docs.afh.org/next/programs/tblite/index.md>) | energy, gradient | GFN1/GFN2/IPEA1-xTB as a Python library |
| [`aimnet2`](<https://qccodec.docs.afh.org/next/programs/aimnet2/index.md>) | energy, gradient, hessian | AIMNet2 machine-learned potentials |
| [`fairchem`](<https://qccodec.docs.afh.org/next/programs/fairchem/index.md>) | energy, gradient, hessian | UMA and eSEN (gated weights) |
| [`mace`](<https://qccodec.docs.afh.org/next/programs/mace/index.md>) | energy, gradient, hessian | MACE-OFF, MACE-MP, MACE-OMOL, custom models |
| [`orb`](<https://qccodec.docs.afh.org/next/programs/orb/index.md>) | energy, gradient | Orb v3 and OrbMol |
| [`torchani`](<https://qccodec.docs.afh.org/next/programs/torchani/index.md>) | energy, gradient, hessian | ANI-2x, ANI-1ccx, ... |

## Without qccompute

qccodec also works on its own: [decode output you already have](<https://qccodec.docs.afh.org/next/guides/decoding/index.md>) into qcdata objects, or [write a codec](<https://qccodec.docs.afh.org/next/guides/writing-a-codec/index.md>) for a program that isn't supported yet.

## The QC Suite

- [qcref](<https://github.com/atomsforhumanity/qcref>): physical constants, conversion factors, the periodic table, and solvent properties, each with its source.
- [qcdata](<https://qcdata.docs.afh.org/>): data structures for quantum chemistry inputs and results.
- [qcinf](<https://github.com/atomsforhumanity/qcinf>): cheminformatics algorithms for qcdata structures.
- **qccodec**: program-specific encoders and parsers (this site).
- [qccompute](<https://qccompute.docs.afh.org/>): runs programs and returns structured results.
- [qcstore](<https://github.com/atomsforhumanity/qcstore>): keeps results under their calculation key: immutable runs, tags, and an optional index.
- [BigChem](<https://github.com/mtzgroup/bigchem>) and [ChemCloud](<https://github.com/mtzgroup/chemcloud-client>): distributed and cloud execution of qccompute calculations.
