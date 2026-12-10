# ASE workflows

ASE-based tools (ASE's optimizers, NEB, molecular dynamics, Sella run by hand) get energies and forces from an ASE calculator. `qccodec.ase.ProgramCalculator` is one whose every request is a calculation of any qccodec program: give it a `ProgramSpec` and a function that computes a `ProgramInput`, such as `qccompute.compute`. The program runs through its codec, so its results, failures, and provenance are the same as anywhere else in qc\*.

```python
from ase.io import read
from ase.optimize import BFGS
from qccompute import compute
from qcdata import CalcType, Model, ProgramSpec

from qccodec.ase import ProgramCalculator

spec = ProgramSpec(program="xtb", calctype=CalcType.gradient, model=Model(method="gfn2"))
atoms = read("water.xyz")
atoms.calc = ProgramCalculator(spec, compute, charge=0, multiplicity=1)
BFGS(atoms).run(fmax=0.01)

print(atoms.get_potential_energy())  # eV
print(len(atoms.calc.outputs), "calculations")  # every ProgramOutput, in order
```

- You pass `compute`: `qccompute.compute`, or any function taking a `ProgramInput` and returning a `ProgramOutput` (or raising `qcdata.ProgramError` with the failed output).
- Units are converted at the boundary: positions in angstrom, energies in eV, forces in eV/angstrom, as ASE expects.
- Charge and multiplicity come from `charge` and `multiplicity`, or from a `structure=` whose charge, multiplicity, and identifiers every calculation keeps.
- A failed calculation raises ASE's `CalculationFailed`, with the failed `ProgramOutput` as its `.output`, and joins `outputs`.
- Each request is one calculation, so ASE workflows do not get qccompute's batching or parallel lists. For optimizations and transition states, the [sella](<https://qccodec.docs.afh.org/next/programs/sella/index.md>) and [geomeTRIC](<https://qccodec.docs.afh.org/next/programs/geometric/index.md>) codecs run the whole optimization as one calculation instead. Requires ASE (`pip install ase`; `qccodec[sella]` includes it).

## `qccodec.ase.ProgramCalculator(spec: ProgramSpec, compute: Compute, *, charge: int = 0, multiplicity: int = 1, structure: Structure | None = None, structures: dict[str, Structure] | None = None, **kwargs: Any)`

An ASE calculator running a qccodec program for every energy and force.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `outputs` | `list[ProgramOutput[ProgramInput, Data]]` | Every output computed, in order, including a failed one. |

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `spec` | `ProgramSpec` | The program, model, and keywords; `calctype` `gradient` gives energies and forces, `energy` only energies. | *required* |
| `compute` | `Compute` | Runs one input and returns its output, such as `qccompute.compute`. | *required* |
| `charge` | `int` | Total charge, when no `structure` is given. | `0` |
| `multiplicity` | `int` | Spin multiplicity, when no `structure` is given. | `1` |
| `structure` | `Structure \| None` | A structure whose charge, multiplicity, and identifiers every calculation keeps; its elements must match the atoms'. | `None` |
| `structures` | `dict[str, Structure] \| None` | Named structures for the program, such as QM/MM environments. | `None` |
| `**kwargs` | `Any` | Passed to `ase.calculators.calculator.Calculator`. | `{}` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | `spec` is not an energy or gradient calculation. |
