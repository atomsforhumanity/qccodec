# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [unreleased]

### Changed

- Examples and docs use ωB97X-D3BJ/def2-TZVP (Psi4 `wb97x-d3bj`, ORCA `wB97X-D3BJ`) instead of ωB97X-D/def2-SVP and ωB97X-D3/def2-SVP. TeraChem has no ωB97X-D3BJ, so its examples keep `wb97xd3`/def2-SVP (def2-TZVP needs a TeraChem build with f functions), and say so. The decoding guide encodes an ORCA input.
- The Psi4 docs and examples say that D3 dispersion (`wb97x-d3bj`) needs `dftd3-python` beside Psi4; the integration workflow installs it.
- The docs are built with [afh-docs](https://github.com/atomsforhumanity/afh-docs), AFH's shared setup on Zensical, and are versioned: [qccodec.docs.afh.org](https://qccodec.docs.afh.org/) redirects to `latest/` (the newest release), each minor release has its own copy (`X.Y/`) and `next/` follows the `next` branch, with a version selector. Every site publishes `llms.txt`, `llms-full.txt` and a Markdown copy of each page for agents. Links to the old unversioned pages redirect to `latest/`.

## [0.22.0] - 2026-11-19

The final release of the 0.22.0 alphas and release candidate: their entries below make up its changes since 0.21. Since 0.22.0rc1:

### Changed

- Requires qcdata 0.24.0 and qccompute 0.23.0 or later; the README and docs install the final releases and link to the stable docs.

## [0.22.0rc1] - 2026-11-18

The release candidate: these are the final interfaces; only bug fixes follow before 0.22.0.

### Changed

- **Breaking:** a program runs on the calculation's thread count unless its input asks for fewer (qccompute's [Threads](https://qccompute.docs.afh.org/threads/) page). `CodecProgram(threads=)` is now the program's own cap (default none): xtb caps at 1 (it nests OpenMP), ORCA at 1 unless `pal` is set (parallel ORCA needs MPI).
- **Breaking:** `CodecProgram.plan` states GPUs only; geomeTRIC and Sella plan their child's GPUs only.
- A batch input rerun alone gets its `threads` keyword, else its share of the batch's threads.
- Requires qccompute 0.23.0rc1.

### Added

- xtb Hessians carry the energy and gradient from the same run (`--hess --grad`); the Hessian is unchanged.
- ORCA Hessians carry the gradient when asked (`keywords={"engrad": True}`). It is not the default because it tightens ORCA's SCF and moves the Hessian slightly.

## [0.22.0a7] - 2026-11-18

### Fixed

- A Python program that runs subprograms (Sella in a worker) holds its own BLAS, OpenMP and PyTorch thread pools at one thread. They were at the call's threads, the whole grant for a Psi4 or CREST child, and idle OpenBLAS threads spinning after each call oversubscribed the CPUs beside the child.

## [0.22.0a6] - 2026-11-17

### Added

- `run_subprocess(..., interrupt=)`: a check made about once a second while the program runs; an exception it returns kills the program and every process it started. One watcher thread makes this check and kills the program at its deadline, replacing the timer.

### Fixed

- A cancelled or stopped calculation ends its external program within about a second instead of waiting for it to finish. A stop fails with kind `stopped` (`qccodec.exceptions.StoppedError`) and keeps what the codec recovers from the output so far; a cancel fails with kind `timeout`. Through a runner, a submitted 31 s program ended 0.45 s after a cancel or a stop.

## [0.22.0a5] - 2026-11-17

### Changed

- **Breaking:** Hessians are never projected. xtb's (GFN1, GFN2, g-xTB, GFN-FF) are read from `hessian.out`, which xtb writes before it projects: against finite differences of the gradient, 1.6e-3–1.9e-2 Eh/bohr² before, 1.6e-5–1.2e-4 after. Psi4 refuses `fd_project true` for Hessians. Every other codec was checked unprojected at a displaced geometry.
- **Breaking:** Psi4's `vibrational_analysis.projection` and `external` follow what Psi4 actually projected (it keeps rotations when the gradient rms is ≥ 1e-2).
- **Breaking:** ORCA and Psi4 Hessians whose response (CP-SCF/CPHF) equations did not converge fail with `convergence`/`response_not_converged`; both programs carry on silently otherwise.
- **Breaking:** a TeraChem SCF that does not converge is `convergence`/`scf_not_converged` (was `internal`), with its last energy. ORCA and Psi4 SCF failures keep the last iterate's energy (Psi4 also its orbitals).
- **Breaking:** Psi4's in-core density-fitting `required_gib` is the `--memory` at which it fits.
- Requires qcdata 0.24.0a8 and qccompute 0.23.0a6.

### Added

- `loosely_converged` warnings: ORCA `ConvIgnored true`, Psi4 `fail_on_maxiter false`, DFTB+ `ConvergentSCCOnly No`. Codecs warn from successful outputs through `@codec.warning` and `Codec.warnings()`.
- CREST names "Calculation exited with error" (still kind `internal`; CREST exits 0 with a zero energy).
- Integration checks of Hessians against finite differences for xtb, ORCA, Psi4, TeraChem and CREST.


## [0.22.0a4] - 2026-11-17

### Changed

- **Breaking:** `CodecProgram(gpu=)` and the `gpu` capability are removed (qccompute 0.23.0a4). ML potentials run on the GPU that `ctx.device_ordinals()` names, or the CPU when none was granted; `resolved.settings` records `cuda`. A granted GPU the process can't see fails with kind `environment`.
- **Breaking:** calculations with no convergence settings (ML potentials, GFN-FF, non-SCC DFTB single points) accept an `accuracy` target, as keyword or session request, and record it as met (`{"target": ..., "thresholds": {}, "estimate": {...: 0.0}}`); the program never sees the keyword. Codecs with convergence settings still refuse it as `unsupported` (#41).
- **Breaking:** out-of-memory failures in ORCA, Psi4 and TeraChem are kind `resource` (`host_memory` or `device_memory`), with `required_gib` and `available_gib` in `ErrorInfo.details` where the output gives them (#45). Psi4's `--memory` below its minimum was `internal`; TeraChem's CUDA out-of-memory was `backend`.
- `backend_fallback` is warned only when a GPU was granted and the program still ran on the CPU, not on machines without GPUs.
- Python libraries in a worker apply each call's threads (`torch.set_num_threads`, and `threadpoolctl` for BLAS and OpenMP), since workers are now shared by calls with different threads. New dependency: `threadpoolctl`.
- Batch outputs leave `execution.threads` to the runner, which fills in each input's share (#52).
- Requires qcdata 0.24.0a5 and qccompute 0.23.0a4.

### Added

- `Codec.accuracy`, `qccodec.codec.accuracy_record`, `PythonInput.device_keyword`, `run_python(device=, threads=)`, `call_python(device=)`, `qccodec.run.thread_limits`, `CalculationError.details`; failure hooks may return `(message, details)`, and fixture `case.json` takes `details`.


## [0.22.0a3] - 2026-11-17

### Changed

- **Breaking:** `scf_dipole_moment` and `scf_quadrupole_moment` are `dipole_moment` and `quadrupole_moment` (qcdata 0.24.0a4). Psi4 fills `dipole_moment` only for HF and DFT: after MP2, Psi4's SCF dipole is still the Hartree-Fock one.
- **Breaking:** every codec refuses the shared `accuracy` keyword before running: `unsupported` where the program has convergence settings that don't take targets yet, `input`/`no_effect` where it has none (ML potentials, GFN-FF and non-SCC DFTB single points). `Codec(converges=)` declares which.
- **Breaking:** tblite's accuracy factor is the keyword `acc` (it was `accuracy`, now the shared target), matching xtb's `--acc`.
- **Breaking:** AIMNet2, MACE and FAIR-Chem numerics include the weights file's sha256 when it is on disk; a container program's numerics is `<version> image sha256:<image id>`; a FileInput's is the sha256 of its command's executable. `executable_digest` is now `file_digest`.
- Numerics inputs are read once per process: identities cost 3-10 µs per output (were 26-84 µs).
- In `compute_batch`, an input that can't be batched runs with its own threads, capped at the batch's grant.

### Added

- `provenance.program_commit` for xtb (it tells the g-xTB build from upstream 6.7.1), CREST, ORCA 6.1 and later, TeraChem and DFTB+ development builds.
- ML potentials record the device they ran on, and warn `backend_fallback` when a planned GPU wasn't there.
- `CodecProgram(image=, weights=, keywords=)` and `QCCODEC_<PROGRAM>_IMAGE`; `settings_schema` lists the keys a codec knows (xtb, tblite, geomeTRIC, Sella, ML potentials), plus `threads`.


## [0.22.0a2] - 2026-11-17

### Changed

- **Breaking:** failures are classified. Each codec maps its programs' known failures to a kind and code: SCF non-convergence is `convergence`/`scf_not_converged`; an optimizer out of iterations is `convergence`/`max_iter`; overlapping atoms, an impossible multiplicity, or an unknown method, basis or solvent is `input`; an unknown keyword is `input`/`unknown_key`; an IRC started away from a saddle is `input`/`not_first_order_saddle`. `internal` is left for failures nobody anticipated. `EncoderError` and `CalculationError` take `kind` and `code`; `Codec` gains `errors=`, `add_error` and `classify`.
- **Breaking:** unknown keywords fail at once, with a did-you-mean: xtb flags, tblite, geomeTRIC parameters, Sella, CREST tables and the ML codecs are checked by the codec; Psi4 names each option it refuses; ORCA and DFTB+ refusals are reported as `unknown_key`. TeraChem keywords stay unchecked.
- **Breaking:** an adapter's `version()` is the program's version (`<exe> --version`, or the library's), not qccodec's. Its `numerics` is the bare version for a library and `<version> sha256:<hex>` for an executable, so runs stored with 0.22.0a1 identities don't match.
- **Breaking:** every adapter takes the shared `threads` keyword and writes it in the program's own spelling (`pal`, `-n`, `parallel`, `threads`, or `OMP_NUM_THREADS`). Plans state each program's default: Psi4 and CREST ask for the whole runner; ORCA (parallel needs MPI), TeraChem (its work is on GPUs), xtb, tblite and the ML potentials plan 1.
- **Breaking:** geomeTRIC runs in process and is thread-safe (no working-directory or stream changes), so a program registered in the caller's process works as its subprogram. Subprograms are sized from their own plans. tblite, Sella and the ML potentials still run in workers.
- **Breaking:** ORCA optimizations that run out of cycles fail (they returned a success), and ORCA SCF failures are reported as such.
- Psi4 records whether alpha and beta orbitals are shared, which decides `Orbitals.spin`.
- Examples print optimization frames as frames (structures evaluated), not steps.

### Added

- `PythonInput.directory_keyword` and `qccodec.run.call_python`: run a Python-library codec in process without changing the working directory.
- `qccodec.reject_unknown`, for codec writers; a guide to writing a codec.

### Fixed

- geomeTRIC no longer warns `copy_scratch not implemented` for every gradient.


## [0.22.0a1] - 2026-11-17

The first alpha of qccodec as the add-on that brings external programs into qccompute
(`pip install qccompute[qccodec]`, or `pip install qccodec`). Every codec is a program
that qccompute runs like any other. Breaking changes come without compatibility shims.

### Added

- `qccodec.program.CodecProgram`: each codec as a program registered under the `qccompute.programs` entry points. It handles input files, subprocesses with output capture and timeouts, file collection and parsing (`qccodec.run`, moved from qccompute). Codecs of Python libraries say `in_process=False` and run in qccompute's worker processes. geomeTRIC and Sella run their subprograms through the run context, and hand themselves to `qccompute.compute` when called directly.
- `numerics(spec)`: an adapter's numerics identity is its executable's sha256, or the library's version.
- `Codec.cap_threads`: an explicit thread request (ORCA `pal`, Psi4 `-n`, xtb `parallel`, CREST `threads`) larger than the calculation's grant is capped to the grant, with a `resource_capped` warning; `execution.threads` records what ran.

### Changed

- **Breaking:** qccodec depends on qccompute.
- **Breaking:** executables are overridden with `QCCODEC_<PROGRAM>_EXECUTABLE` (was `QCCOMPUTE_*`), or `CodecProgram(executable=, environment=)`. A native `threads` of None means no request: the program runs with its grant.
- **Breaking:** parsers write frequencies and modes to `vibrational_analysis` and Psi4's orbitals to `Orbitals` (qcdata 0.24). CREST rotamers are requested with keywords (`{"output": {"rotamers": true}}`).
- `ProgramCalculator` accepts a `ProgramError` raised by its compute function.

### Removed

- **Breaking:** wavefunction propagation and file collection on `ProgramInput`s.


### Fixed (since 0.21.0)

- Installed codecs are found from package metadata once per process instead of on every lookup. The scan cost about 1.3 ms per `compute` call, most of the per-step overhead of fast in-process programs: a g-xTB gradient through `qccompute.compute` drops from 1.7 to 0.5 ms. A codec package installed after the first lookup needs a new process.

### Added (since 0.21.0)

- `geometric` codec: `CalcType.irc`. geomeTRIC's IRC (forward, then backward, each finished by minimizing) returns a `PathData` of the points it accepted, from the backward end through the transition state (`ts_index`, with geomeTRIC's finite-difference Hessian attached) to the forward end; rejected trial steps are left out. New example `examples/geometric/irc.py`; HCN ⇌ HNC with CREST's GFN2-xTB gives the same 53.2 and 73.2 kcal/mol barriers as the Sella IRC.
- `PythonInput.children_callback` and the `ComputeChildren` protocol (`qccodec.native`): a driver that needs many independent child calculations per step (a path optimization's images) names a keyword into which the runner injects `compute_children(inputs) -> outputs`, so the runner can batch machine-learned potentials and run programs side by side. Runners that do not support it leave the keyword out; drivers fall back to `child_callback`.

### Changed (since 0.21.0)

- IRC paths from both `geometric` and `sella` are aligned outward from the transition state by a shared mass-weighted best fit (`programs/_common.py::align_path`), which also rotates Hessians. geomeTRIC's internal-coordinate steps drifted by up to 10% rigid motion and 2.4e-3 bohr in the center of mass on HCN; aligned, both are zero.
- Moved documentation from `qccodec.docs.atomsforhumanity.org` to `qccodec.docs.afh.org`.

### Fixed (since 0.21.0)

- geomeTRIC received its working directory as a `Path`, which its IRC edits as text between branches (`TypeError: Path.replace()`); it now gets a string.

## [0.21.1] - 2026-11-17

### Added

- `geometric` codec: `CalcType.irc`. geomeTRIC's IRC (forward, then backward, each finished by minimizing) returns a `PathData` of the points it accepted, from the backward end through the transition state (`ts_index`, with geomeTRIC's finite-difference Hessian attached) to the forward end; rejected trial steps are left out. New example `examples/geometric/irc.py`; HCN ⇌ HNC with CREST's GFN2-xTB gives the same 53.2 and 73.2 kcal/mol barriers as the Sella IRC.
- `PythonInput.children_callback` and the `ComputeChildren` protocol (`qccodec.native`): a driver that needs many independent child calculations per step (a path optimization's images) names a keyword into which the runner injects `compute_children(inputs) -> outputs`, so the runner can batch machine-learned potentials and run programs side by side. Runners that do not support it leave the keyword out; drivers fall back to `child_callback`.

### Changed

- Requires `qcdata<0.24`. The next releases of the qc* stack change these interfaces without compatibility, so this release line keeps resolving to a working set.
- IRC paths from both `geometric` and `sella` are aligned outward from the transition state by a shared mass-weighted best fit (`programs/_common.py::align_path`), which also rotates Hessians. geomeTRIC's internal-coordinate steps drifted by up to 10% rigid motion and 2.4e-3 bohr in the center of mass on HCN; aligned, both are zero.
- Moved documentation from `qccodec.docs.atomsforhumanity.org` to `qccodec.docs.afh.org`.

### Fixed

- geomeTRIC received its working directory as a `Path`, which its IRC edits as text between branches (`TypeError: Path.replace()`); it now gets a string.

## [0.21.0] - 2026-10-23

### Added

- `sella` codec: `CalcType.irc` (qcdata 0.23). Both directions run from the transition state in `structure` with one Sella `IRC`; the result is a `PathData` from the reverse end through the transition state (`ts_index`) to the forward end, with the optional `hessian` subprogram's Hessian on the transition-state frame. The codec removes Sella's rigid drift (mass-weighted alignment of each frame onto the previous) and ends a branch on the vibrations' curvature, so Sella no longer spins a molecule at its minimum until `steps` runs out. New example `examples/sella/irc.py`. On HCN ⇌ HNC with GFN2-xTB it gives barriers of 53.2 and 73.2 kcal/mol, as ORCA's XTB2 IRC does.

### Changed

- Requires `qcdata>=0.23.1`, whose `Frame` replaces per-step `ProgramOutput`s. Optimization trajectories are `results.frames` (each step's `structure` and `results`, without a copy of the child's input); conformer searches return `conformers`/`rotamers` as frames. Native parsers (xtb, CREST, ORCA, Psi4, TeraChem, DFTB+) build frames directly instead of inventing a per-step input, and geomeTRIC and Sella record each child output as a frame. Codecs read `inp.require_structure()`. Fixture `expected.json` files are re-saved in the new format.

## [0.20.1] - 2026-10-23

### Changed

- Requires `qcdata<0.23`: qcdata 0.23 changes trajectories to frames and makes `ProgramInput.structure` optional, which this release does not handle. qccodec 0.21 supports it.

## [0.20.0] - 2026-10-23

### Added

- `sella` codec (`pip install qccodec[sella]`): Sella minimizations (`optimization`) and transition-state searches (`transition_state`) driving any gradient program in `subprograms`, like `geometric`. Keywords are Sella's own, passed unchanged (`fmax` and `steps` to `Sella.run`, the rest to `Sella`), with Sella's defaults. An optional `hessian` subprogram becomes Sella's `hessian_function`, so a search can start from xtb's or a machine-learned potential's Hessian; `constraints` maps Sella's `Constraints` methods (`fix_translation`, `fix_bond`, `fix_angle`, `fix_dihedral`) to their calls. The trajectory holds one frame per step, Hessians are attached to their frames, and a run that uses up `steps` fails with its trajectory.
- `qccodec.ase.ProgramCalculator`: an ASE calculator whose energies and forces are calculations of any qccodec program, run by a `compute` function the caller passes (such as `qccompute.compute`). ASE-based tools (ASE optimizers, NEB, MD) can compute through qc* this way; the `sella` codec uses it with its child-calculation callback. See the new "ASE workflows" guide.

- `many_calculations.py` examples, run in CI like the others: AIMNet2, TorchANI, MACE, Orb, and FAIR-Chem evaluate a 20-point bond scan in one batch and compare it with computing each structure alone; xtb runs 20 gradients side by side within the thread budget, with `ComputeErrors` handling; geomeTRIC runs four optimizations side by side in worker processes. Every codec that batches must have one (`tests/test_examples.py`).

### Changed

- The integration test group requires `qccompute>=0.21.0` (batched lists).

## [0.19.0] - 2026-10-23

### Added

- A batch hook on `Codec`: `encode_batch(inputs) -> PythonInput`, whose function returns one native value per input, and `batch_key(input)`, under which inputs may share a batch (`None`: computed alone), plus `max_batch` (default 32). Each value is decoded with the codec's ordinary decoder, so every structure keeps its own result. qccompute will batch lists of such inputs.
- AIMNet2, TorchANI, MACE, Orb, and FAIR-Chem evaluate energies and gradients of several structures in one pass: concatenated atoms with a molecule index (AIMNet2), padded arrays (TorchANI), and batched graphs (MACE, Orb, FAIR-Chem). Batched results match single evaluations to the models' precision; structures may differ in size, and in charge where the model reads it. Hessians stay one structure at a time.

## [0.18.0] - 2026-10-22

### Added

- The machine-learned-potential codecs declare one GPU (`gpus=1`) unless `device` is `"cpu"`, so qccompute gives each calculation of a list its own GPU instead of loading a model per worker onto one; an explicit index such as `"cuda:1"` declares none and opts out of pinning.
- geomeTRIC declares the threads and GPUs of its gradient child, so lists of optimizations share the machine correctly.

## [0.17.0] - 2026-10-21

### Added

- `SubprocessInput` and `PythonInput` declare the resources a calculation uses: `threads` (CPU threads, default 1) and `gpus` (default 0). The codecs fill them from what they encode: CREST's `threads` (including its default of all cores, at most 16), ORCA's `pal`, Psi4's `-n`/`--nthread`, xtb's `parallel`, and TeraChem's `gpus` (1 by default). qccompute uses them to run lists of calculations without oversubscribing cores or sharing a GPU. `invocation()` takes `threads` and `gpus`.

## [0.16.1] - 2026-10-21

### Added

- Supports Python 3.15; CI tests the oldest (3.11) and newest (3.15) supported versions.

## [0.16.0] - 2026-10-21

### Changed

- 🚨 Requires Python 3.11 or newer. Python 3.10 reached end of life in October 2026.

## [0.15.0] - 2026-10-20

### Added

- Codecs for programs that are Python libraries, run inside the calling process (install the library next to qccompute; nothing goes on `PATH`):
  - `tblite`: GFN2-xTB, GFN1-xTB, and IPEA1-xTB energies and gradients, with partial charges and the dipole. Keywords are tblite's own calculator settings (`accuracy`, `max-iter`, `temperature` in Hartree, ...) and interactions (`alpb-solvation`, `gbsa-solvation`, `ddX-solvation`, `electric-field`, `spin-polarization`, ...).
  - `aimnet2`: AIMNet2 energies, gradients, and Hessians (automatic differentiation) with partial charges; `aimnet2-nse` takes open shells, and the closed-shell models refuse them.
  - `torchani`: ANI-2x, ANI-1ccx, and the other `torchani.models` energies, gradients, and Hessians, in float64 by default; neutral closed-shell molecules only.
  - `mace`: MACE-OFF, MACE-MP, MACE-OMOL (the one family that reads charge and spin), and `.model` files; energies, gradients, and Hessians.
  - `orb`: Orb v3 and OrbMol energies and gradients; OMol25 models read charge and spin.
  - `fairchem`: UMA, eSEN, and AllScAIP energies, gradients, and Hessians. The task head is the checkpoint's only one, or `omol` for UMA, unless `task` says otherwise; it is recorded in `extras["fairchem_task"]`. Models run uncompiled by default, so any molecule is ready in seconds; `inference_settings` takes a fairchem preset or `InferenceSettings` fields. The weights are gated on Hugging Face.

  MACE, Orb, and FAIR-Chem are called below their ASE calculators (MACE's raw model, Orb's model on its adapter's graph, FAIR-Chem's predict unit), so no calculator state carries over between calculations and the models can later take batches; AIMNet2 and TorchANI are called directly too. `device` picks the hardware (a GPU when PyTorch sees one, by default), unknown keywords are rejected, and results are converted to Hartree and bohr. Library errors raise `CalculationError` naming the exception. Run them under `geometric` for optimizations and transition states.
- `qccodec.clear_model_cache()` and the `qccodec.model_cache` module: loaded models stay in memory for later calculations in the same process, up to `QCCODEC_MAX_MODELS` of them (2 by default; 0 turns caching off), least recently used unloaded first, with GPU memory handed back to the driver.
- A `dftbplus` codec for DFTB+: energies, gradients, Hessians (`SecondDerivatives`; no energy or gradient at the input geometry, and `SCCTolerance` tightened to 1e-8), and optimizations (LBFGS, every step's structure and energy) with `DFTB3`, `SCC-DFTB`, `DFTB`, and DFTB+'s `GFN2-xTB`, `GFN1-xTB`, and `IPEA1-xTB`. `model.basis` names the Slater-Koster parameter set (`3ob-3-1`, `mio-1-1`), whose per-element settings (angular momenta, DFTB3 Hubbard derivatives, H-bond damping) come from `qcref.dftb_parameter_sets`; the files are found under the `slater_koster_dir` keyword or `QCCODEC_DFTB_PARAMETERS`. Keywords are DFTB+'s HSD input as nested dictionaries, merged into the generated input. DFTB+ errors, including the input it did not recognize, raise `CalculationError`.
- `xtb` takes point charges for QM/MM electrostatic embedding in the `external_potentials` keyword, in the Psi4 codec's `[charge, [x, y, z]]` form (bohr), optionally with the atomic number whose hardness damps each charge. Gradients fill `point_charge_gradient` from xtb's `pcgrad`. The codec rejects point charges with GFN0, GFN-FF, and g-xTB, which xtb 6.7.1 silently ignores them for.
- `terachem` optimizations take a `constraints` keyword: the geomeTRIC codec's constraint dictionary (`freeze` and `set`; `xyz`, `distance`, `angle`, `dihedral`; 0-based atoms; distances in bohr), written as TeraChem's `$constraint_freeze` and `$constraint_set` groups with 1-based atoms and distances in angstrom.
- `terachem` Hessians fill `freqs_wavenumber` and `normal_modes_cartesian` from `scr.*/Frequencies.dat`.
- Example scripts and documentation pages for the new codecs, and integration tests that check every library codec's gradient (and Hessian) against finite differences.

### Changed

- Require `qcref>=0.4.0` for `dftb_parameter_sets`, and `qcdata>=0.20.2` for its definition of normal modes.
- Normal modes follow qcdata's definition in every codec: unit-length Cartesian displacements in the input's frame and atom order. Psi4's already did; TeraChem's are now scaled to unit length.

### Fixed

- xtb and CREST normal modes were wrong. Both read `g98.out`, where xtb writes mass-weighted vectors, but the codecs treated them as Cartesian displacements in angstrom (scaling by 1.89) and returned vectors that were not the normal modes (overlap 0.84 to 0.89). CREST's were also in its own reoriented frame. They are now converted with the atomic masses, rotated onto the input structure, and scaled to unit length. The hand-assembled CREST Hessian fixtures, whose `g98.out` files did not belong to their inputs, are replaced by recorded runs.
- `orca` Hessians fill `freqs_wavenumber` and `normal_modes_cartesian` from `<basename>.hess`, leaving out translations and rotations; ORCA's modes are already unit-length Cartesian displacements, and the codec checks they are in the input's frame.
- `qccodec.testing.check_normal_modes(data, symbols)` checks that modes have unit length and are eigenvectors of the mass-weighted Hessian at the reported frequencies; every recorded case with modes runs it.

## [0.14.0] - 2026-10-15

### Added

- A runnable example script for every program and calculation type in `examples/<program>/` (`single_point.py`, `optimization.py`, `transition_state.py`, `conformer_search.py`), showing every common option (implicit solvent, parallelism, convergence, program extras) and each program's quirks. The integration suite runs every script, and `tests/test_examples.py` fails if a program lacks one.
- A documentation site at https://qccodec.docs.atomsforhumanity.org: a page per program (the codec module's docstring plus its example scripts), guides to decoding output and writing a codec, and an API reference. A Docs workflow builds it on pull requests and publishes it on release tags or by hand. The README now points there.
- A `psi4` codec: energy, gradient, hessian (with frequencies and normal modes), optimization, and transition_state (optking, with energies and gradients for every step; transition states set `opt_type ts` and, unless given, `full_hess_every 0`) for any Psi4 method. Psi4 runs a small driver script with its own interpreter (`psi4 input.py -k`), so the calling environment never imports Psi4, and results come back as JSON instead of parsed text. Keywords pass to `psi4.set_options` unchanged, except driver arguments (`external_potentials` for QM/MM point charges in bohr, `dertype`, `project_trans`, `project_rot`) and the molecule's `symmetry`. The molecule keeps the input's frame (`no_com`, `no_reorient`); Psi4 detects only symmetry that frame already has, and `symmetry: c1` turns it off. Results also fill `atomic_charges` (Mulliken), `point_charge_gradient`, orbital energies and occupations, the dipole, and every scalar Psi4 variable in `extras["psi4_variables"]`. Psi4 errors raise `CalculationError` with Psi4's own message. Point charges are rejected for hessian, optimization, and transition_state, which Psi4 1.11 gets wrong (Hessians fail or disagree with finite differences of its gradients; optimizations never leave the starting geometry); run geomeTRIC with Psi4 gradients for QM/MM optimizations.
- AGENTS.md and CONTRIBUTING.md require every codec to keep results in the input structure's frame.
- Recorded integration cases replace this machine's home directory and hostname in text files.
- An `xtb` codec that runs the xtb program on the command line: energies, gradients, Hessians (with frequencies and normal modes), and optimizations with GFN0-, GFN1-, GFN2-xTB, GFN-FF, and g-xTB. Keywords pass through as xtb's own command-line flags; partial charges fill `atomic_charges`. xtb errors, unknown command-line options (which xtb only warns about, for example `--gxtb` on a build without g-xTB), and optimizations that run out of cycles raise `CalculationError`, although xtb exits 0 for the last two.
- A "Supported programs" README section, including when to run xTB through `xtb` or `crest`.
- Integration tests in `tests/integration/` that run CREST, xtb, Psi4, TeraChem, ORCA, geomeTRIC, and every example script through qccompute (a test-only dependency group). They are deselected by default (`pytest -m integration`), skip when a program is missing, and can save runs as fixture cases with `--record-cases`. A new Integration workflow runs them nightly on GitHub-hosted runners (CREST, geomeTRIC) and on a self-hosted runner for private and GPU programs (TeraChem, ORCA) once one is configured.

### Removed

- The xtb-python codec and the `xtb` extra. xtb-python has had no release since 2022 and has no wheels for current Python; `program="xtb"` now runs the xtb program instead.

### Changed

- Examples and documentation use ωB97X with dispersion and def2-SVP (Psi4 `wb97x-d`, ORCA `wB97X-D3`, TeraChem `wb97xd3`) instead of HF/STO-3G.
- When a program exits with an error and the codec's failure hook explains why, `Codec.decode` now raises `CalculationError` with that explanation and the recovered data, instead of returning partial data whose only trace of the failure was the exit status. `parse(..., failed=True)` still recovers quietly; its new `report_failure` argument raises the explanation on request.
- Require `qcdata>=0.20.1` for `SinglePointData.atomic_charges`.

### Fixed

- geomeTRIC trajectories included every finite-difference gradient behind a Hessian (2 x 3N per Hessian), so a transition-state search on ammonia reported 27 "steps". The trajectory now holds one frame per optimizer step, and each Hessian geomeTRIC computes is attached to the frame at its geometry (`hessian="first+last"` puts one on the final frame).
- geomeTRIC's `coordsys="hdlc"` ran TRIC; it now adds Cartesian coordinates as geomeTRIC's own interface does.
- CREST optimization trajectories were shifted to the center of mass; they are now in the input's frame.
- ORCA: `{"numgrad": False}` still requested numerical gradients, and scalar keywords such as `{"tightscf": True}` were dropped silently. `True` now adds a simple-input word, `False`/`None` leaves it out, and any other non-dictionary value is an error.
- TeraChem optimizations from newer builds (2026.10 confirmed), which write `optim_trajectory.xyz` with the energy inside a `frame N SCF Energy = ...` comment instead of `optim.xyz`.

## [0.13.1] - 2026-10-14

### Changed

- Development tooling: shared ruff (including Google docstring rules), mypy (fully typed library code), and pytest settings; pre-commit hooks that run the locked tools through `uv run`; one CI workflow; a tag-driven release workflow with `scripts/prepare_release.py` and an approval-gated PyPI deployment. Added CONTRIBUTING.md and AGENTS.md.
- Depend on `qcref` instead of the deprecated `qcconst`.

## [0.13.0] - 2026-10-14

- Require `qcdata>=0.20.0`.

### Changed

- One `Codec` object per program, defined in a single module under `qccodec/programs/`. A codec holds the program name, supported calculation types, declared decode `options`, an encoder, either decorated parsers or a `decode` function, and an optional `propagate_wfn` function. Hooks attach with `@codec.encoder`, `@codec.parser(...)`, `@codec.failure`, and `@codec.decoder`.
- `encode()` returns a complete `SubprocessInput` or `PythonInput`; nothing is executed by qccodec. Program-specific execution details (commands, environment defaults, restart translation, native Python bindings for xTB, geomeTRIC, and tcpb) live here, not in qccompute.
- Parsers read `"stdout"` (default), a named file or glob relative to the calculation directory, a file named by a function of the `Context`, or `"directory"`. Directory parsers receive a single `Context` with `stdout`, `directory`, `input_data`, `failed`, `path()`, `read()`, and `decode()` for nested decoding.
- The decode pipeline runs every applicable parser before raising, so partial data on errors is as complete as possible. A program failure hook recovers partial data and raises `CalculationError` with it attached, in both execution and standalone `decode()`.
- Added `qccodec.register(codec)` / `unregister(name)` so scripts can add or override codecs by program name for the current process, including as children of optimizers.
- `get_codec()` accepts a program name or an input object (`FileInput` resolves to the pass-through file codec).
- Decode options are declared per codec with defaults and passed per call: `decode(..., options={"collect_rotamers": True})`. Parsers read them from `Context.options`; unknown names raise `EncoderError`.
- `codec.propagate_wfn(output, input_data)` moves a previous output's wavefunction onto the next input (TeraChem: `c0`/`ca0`/`cb0` plus the `guess` keyword), replacing the `restart` hook.
- `qccodec.utils` provides `re_search` and `re_finditer`.
- Added `qccodec.testing`: fixture cases under `tests/data/<program>/<case>/` (`input.json`, `expected.json`, stdout, output files, optional `case.json` and `encoded/`), `cases()`/`run_case()` to check encoding, decoding, and each parser against them, `assert_data_equal()`, and `check_codec()` for the structural contract every codec must satisfy. The built-in parser tests now use this convention; the hand-maintained `answers/` modules are gone.
- Parsers can be limited to program versions with `@codec.parser(..., versions=">=6.0")` (PEP 440 specifiers). The version parser runs first and selects which parsers apply; parsers without `versions` run on every version, and same-target alternatives are allowed when each declares versions. `Codec(version_key=...)` adapts non-PEP 440 version strings (TeraChem compares builds by release date). `parse`/`decode` accept `version=` for logs that never print one. Adds a `packaging` dependency.
- Third-party packages can publish codecs as entry points in the `qccodec.codecs` group (`myprog = "mypackage.codec:codec"`); `get_codec` and `supported_programs` discover them.

### Removed

- The QCEngine/QCElemental compatibility codec and the `qccodec[qcengine]` extra. Programs without a codec raise `CodecNotFoundError`; add native codecs instead (Psi4 is the first candidate).
- `CodecDefinition`, `ParserSpec.explicit_calctypes`, `iter_files`, the per-program `*FileType` enums, `DataCollector`, and the `encoders/`, `parsers/`, and `codecs/` packages. The `Codec` protocol is replaced by the concrete `Codec` class.
- Per-program `make_codec` factories and `get_codec(name, **options)`; use decode `options` instead.
- geomeTRIC's `gradient_codec` option; register the gradient codec with `qccodec.register` instead.

### Breaking behavior changes

- `required=True` parsers always require their file or value; previously parsers registered for all calculation types tolerated a missing artifact.
- TeraChem standalone `decode(..., directory=...)` takes the run directory containing `scr*/`, not the `scr*` directory itself. A TeraChem log without a `Job finished:` line is reported as a `CalculationError` with the recoverable data attached.
- CREST rotamers are not parsed unless requested with `options={"collect_rotamers": True}`, for both execution and standalone decoding.


## [0.12.0] - 2026-09-16

### Changed

- Regenerate `uv.lock` before release commits and tags; restore it with the version and changelog if release preparation fails.
- Use qcdata’s shared data-type lookup and preserve partial scientific values on failed executions.
- Add `decode(..., failed=True)` and CLI `--failed` for recovering partial data; keep CREST energy-only trajectory snapshots successful when no gradient is available.

#### Breaking changes for qcdata 0.19.0

- `encode(input_data)` selects the encoder from `input_data.program`.
- Decoded scientific data now carries its own `provenance.program` and `provenance.program_version`, including partial data on parser errors. Unknown versions remain `None`.
- Trajectories use `ProgramOutput.results` and `execution`, preserving the input's requested executor separately from the parsed producer.
- CREST intermediate optimization records contain actual energies without fabricated gradients; the final record uses the parsed gradient when available.
- Leaf encoders reject a missing model with an intentional `EncoderError`.

## [0.11.2] - 2026-08-28

### Fixed

- `decode()` no longer fails on ORCA Hessian calculations. Analytic Hessian jobs don't print a `CARTESIAN GRADIENT` block in ORCA stdout, so gradient parsing for `hessian` calctype now uses a dedicated, non-required `parse_gradient_hessian` parser instead of the `gradient`-calctype parser.
- ORCA optimization trajectory parsing now passes `charge` and `multiplicity` from `input_data.structure` into each `Structure` parsed from the `_trj.xyz` file instead of silently defaulting to `(0, 1)`.
- ORCA `parse_hessian()` recognizes that the final Hessian block entry may only contain a single column. See `tests/data/orca/single_column.hess` for an example.

## [0.11.1] - 2026-08-26

- Updated GitHub references from `coltonbh` to `atomsforhumanity`.

## [0.11.0] - 2026-07-15

### Fixed

- `decode()` now raises a parser error when output artifacts required by parser specs for the requested calculation type are missing, while preserving any partial data parsed from available artifacts.

## [0.10.2] - 2026-06-10

- Marked ORCA `parse_natoms` as `required=False` to fix parsing of xTB log files.
- Fixed gradient regex to account for arbitrary number of stars in log file.

## [0.10.1] - 2026-05-02

### Fixed

- ORCA encoder no longer writes `None` if no basis (e.g., when no basis is needed for an XTB calculation). [#42](https://github.com/atomsforhumanity/qccodec/pull/42) by [TroyNSmith](https://github.com/TroyNSmith)

## [0.10.0] - 2026-03-26

### Changed

- Updated the codebase, tests, and documentation to use `qcdata` in place of `qcio`. [#41](https://github.com/atomsforhumanity/qccodec/pull/41)
- Replaced deprecated `Results` usage with `ProgramOutput` in parser trajectories and test fixtures. [#41](https://github.com/atomsforhumanity/qccodec/pull/41)

## [0.9.1] - 2025-11-14

### Added

- Parsers and encoders for ORCA (by [@avcopan](https://github.com/avcopan)) [#33](https://github.com/atomsforhumanity/qccodec/pull/33), [#36](https://github.com/atomsforhumanity/qccodec/pull/36), and [#40](https://github.com/atomsforhumanity/qccodec/pull/40).

## [0.9.0] - 2025-10-09

### Changed

- Updated to `qcio` 0.16.0 which reverts input data structure names.

## [0.8.1] - 2025-10-07

### Fixed

- Correctly propagate `Structure` charge and multiplicity through TeraChem optimization trajectory parsing.

## [0.8.0] - 2025-10-06

### Removed

- 🚨Python 3.9 support. Minimum supported version is now 3.10. [#37](https://github.com/atomsforhumanity/qccodec/pull/37).

### Changed

- 🚨 Updated to `qcio>=0.15.0` which incorporates new `qcio` nomenclature. [#37](https://github.com/atomsforhumanity/qccodec/pull/37)
- Changed TeraChem encoder `Enum` lookups to compare `Enums` directly instead of string value.
- Updated `prog_inp` pytest fixture to have no keywords so that it can be reused in other outside of TeraChem.

### Added

- Test matrix that runs off a "pip" installed version of `qccodec`.

## [0.7.8] - 2025-07-07

### Fixed

- `crest` parsers imported missing `qcio.constants` module. Updated to `qcconst.constants`.

### Changed

- Bumped minimum `qcconst` version from `0.1.2` to `0.2.1` to fix `mypy` issue.

## [0.7.7] - 2025-06-23

### Changed

- TeraChem trajectory parsing now splits the optimization stdout into sections for each gradient call and runs `decode(...)` on each chunk. This fixes the excited state parsing bug mentioned in `Fixed` and setups up parser to be better isolated for their calculation type (e.g., no more `parse_gradients` but rather just `parse_gradient` for all cases of a single point calculation, even within an optimization workflow).
- TeraChem logs for each gradient call in an optimization calculation are now added to each `ProgramOutput` in `OptimizationResults.trajectory`.

### Fixed

- Excited state parsing bug within an optimization calculation that would result in all excited states for the whole optimization calculation being added to each `ProgramOutput` in the `.trajectory`.

### Removed

- `terachem.parse_gradients` function now that that gradient parsing is done gradient call-by-gradient call for optimizations instead of in one batch.

## [0.7.6] - 2025-04-01

### Added

- Logging to `decode` clearly detail what parsing actions are being taken and why on various filetypes.

### Changed

- Renamed package from `qcparse` -> `qccodec`.
- Removed `poetry` in favor of `hatchling` build system and `uv` for project management.
- 🚨 Refactored top-level `parse` function to a new signature `decode(program: str, calctype: CalcType, *, stdout: Optional[str] = None, directory: Optional[Union[str, Path]] = None, input_data: Optional[StructuredInputs] = None) -> StructureResults`.
- Changed parsers to no longer set data on a data collector object but to rather be pure functions returning their parsed data.
- Renamed `@parser` decorator to `@register` and accept `target` kwarg that tells the registry where to place the parsed data on the data collector object.
- `DataCollector` now inherits from `dict` rather than being a `SimpleNamespace`.
- Switched classes from pydantic `BaseModel` to `dataclasses` since I'm not using any advanced validation logic.

### Removed

- 🚨 `get_file_contents` function since we no longer pass filenames to top-level `decode` (formerly `parse`) function.
- 🚨 `parse_results` function previously kept for backwards compatibility.
- `pydantic` dependency.

## [0.7.5] - 2025-03-24

### Added

- TeraChem `parse_excited_states` function.

## [0.7.4] - 2025-02-25

### Changed

- CREST encoder now selects `min(os.cpu_count(), 16)` for `threads` if not set by the user.

## [0.7.3] - 2025-02-08

### Fixed

- Bug in parsing CREST's `g98.out` file for more than three frequencies.

## [0.7.2] - 2025-02-05

### Added

- Parse CREST's `numhess` g98.out file for frequency and normal mode displacement vectors.

## [0.7.1] - 2025-01-15

### Changed

- More flexibly defined `qcio` dependency version from `^0.11.8` to `>=0.12.1` to account for the missing `eval_type_backport` package.

## [0.7.0] - 2024-12-20

### Changed

- 🚨 Dropped Python 3.8 support.

### Removed

- `black` and `isort` in favor of `ruff`.

## [0.6.4] - 2024-10-01

### Added

- Encoders and parsers for CREST to support `energy`, `gradient`, `hessian`, and `optimization` calculations.

## [0.6.3] - 2024-09-12

### Added

- `parse_optimization_dir(...) -> OptimizationResults` for TeraChem.

## [0.6.2] - 2024-08-13

### Added

- `CREST` encoder and directory parser for conformer search output directories.

## [0.6.1] - 2024-08-08

### Added

- Program version parser for `CREST` stdout.

## [0.6.0] - 2024-06-10

### Changed

- Updated to `qcio 0.10.0` to use new `Structure` rather than `Molecule` nomenclature.

## [0.5.3] - 2024-04-04

### Changed

- TeraChem `parse_git_commit` updated to `parse_version_control_details` to accommodate older versions of TeraChem compiled from the `Hg` days.

### Removed

- TeraChem `parse_version` parser. It was unused given the switch to only parsing `SinglePointResults` objects and not `Provenance` objects as well. The `parse_version_string` function is used by `qcop` to get the version of the program. We do not need to set the version of the program at `SinglePointResults.extras.program_version` anymore.

## [0.5.2] - 2023-09-27

### Removed

- All input parsing details from the library.

### Added

- `encode` top level function and encoder for TeraChem input files.

### Changed

- Added `FileType.stdout` as default `filetype` argument to `parse` decorator to reduce boilerplate in parsers.

## [0.5.1] - 2023-09-19

### Changed

- Dropped Python dependency from `^3.8.1` to `^3.8`. Can't remember what older dependency required `3.8.1` but it's not needed anymore.

## [0.5.0] - 2023-08-31

### Changed

- Updated `pydantic` from `v1` -> `v2`.

## [0.4.1] - 2023-07-19

### Changed

- Updated `qcio` from `0.3.0` -> `0.4.0`.

## [0.4.0] - 2023-07-17

### Changed

- Updated to used `qcio>=0.3.0` flattened models and the `SinglePointResults`object.

## [0.3.2] - 2023-06-29

### Fixed

- Updated package description in pyproject.toml from TeraChem specific parsing and MolSSI to all QC packages and qcio.

## [0.3.1] - 2023-06-29

### Added

- Git commit parsing for TeraChem as part of version parsing

### Changed

- `qcio` `>=0.1.0` -> `>=0.2.0`

## [0.3.0] - 2023-06-28

### Changed

- Dropped support for `QCSchema` models and changed to `qcio` (now [qcdata](https://github.com/atomsforhumanity/qcdata)) data models.
- `parse` function now raises `NotImplementedError` and the default use case is to use `parse_computed_prop` instead and ignore inputs and provenance data. This is the minimum spec since QC programs can be powered using structured inputs and [qcop](https://github.com/atomsforhumanity/qccompute). I may go back to parsing entire `SinglePointSuccess/FailedOutput` objects if use cases arise.

## [0.2.1] - 2023-03-25

### Changed

- Generalized `CUDA error:` regex to catch all CUDA errors.

## [0.2.0] - 2023-03-24

### Added

- `cli` interface for parsing TeraChem outputs from the command line.
- `parse_natoms`, `parse_nmo`, `parse_total_charge`, `parse_spin_multiplicity`

### Removed

- Removed Hessian matrix dimension checking from `parse_hessian`. Dimension validation is already done via `pydantic` on the `AtomicResult` object.

## [0.1.0] - 2023-03-23

### Added

- Basic parsers for energy, gradient, Hessian (frequencies) calculations.
- Can return either `AtomicResult` or `FailedOperation` objects depending on whether calculation succeeded or failed.
- Tests for all parsers and the main `parse` function.

[unreleased]: https://github.com/atomsforhumanity/qccodec/compare/0.22.0...HEAD
[0.22.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.22.0
[0.21.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.21.0
[0.20.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.20.1
[0.20.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.20.0
[0.19.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.19.0
[0.18.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.18.0
[0.17.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.17.0
[0.16.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.16.1
[0.16.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.16.0
[0.15.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.15.0
[0.14.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.14.0
[0.13.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.13.1
[0.13.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.13.0
[0.12.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.12.0
[0.11.2]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.11.2
[0.11.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.11.1
[0.11.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.11.1
[0.11.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.11.0
[0.10.2]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.10.2
[0.10.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.10.1
[0.10.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.10.0
[0.9.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.9.1
[0.9.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.9.0
[0.8.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.8.1
[0.8.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.8.0
[0.7.8]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.8
[0.7.7]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.7
[0.7.6]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.6
[0.7.5]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.5
[0.7.4]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.4
[0.7.3]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.3
[0.7.2]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.2
[0.7.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.1
[0.7.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.7.0
[0.6.4]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.6.4
[0.6.3]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.6.3
[0.6.2]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.6.2
[0.6.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.6.1
[0.6.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.6.0
[0.5.3]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.5.3
[0.5.2]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.5.2
[0.5.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.5.1
[0.5.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.5.0
[0.4.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.4.1
[0.4.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.4.0
[0.3.2]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.3.2
[0.3.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.3.1
[0.3.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.3.0
[0.2.1]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.2.1
[0.2.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.2.0
[0.1.0]: https://github.com/atomsforhumanity/qccodec/releases/tag/0.1.0
