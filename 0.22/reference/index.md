# API reference

## Encoding and decoding

## `qccodec.encode(input_data: Inputs) -> NativeInput`

Prepare a complete native invocation for an input without executing it.

## `qccodec.decode(program: str, calctype: CalcType | str, *, stdout: str | None = None, directory: Any = None, input_data: ProgramInput | None = None, failed: bool = False, options: Mapping[str, Any] | None = None, version: str | None = None) -> StructuredData`

Decode saved program output into structured data without running anything.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `str` | Name of the program that produced the output. | *required* |
| `calctype` | `CalcType \| str` | The type of calculation that was run. | *required* |
| `stdout` | `str \| None` | The program's captured output. | `None` |
| `directory` | `Any` | The calculation directory holding output files. | `None` |
| `input_data` | `ProgramInput \| None` | The input used for the calculation, for parsers that need it. | `None` |
| `failed` | `bool` | Recover available data from a failed calculation. | `False` |
| `options` | `Mapping[str, Any] \| None` | Overrides for the codec's declared decode options. | `None` |
| `version` | `str \| None` | The program version, when the output does not print it. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `StructuredData` | The qcdata model matching `calctype`. |

## Codecs

## `qccodec.get_codec(program: str | Inputs) -> Codec`

Resolve the codec for a program name or input object.

Resolution order: codecs passed to `register`, built-ins, then codecs installed by other packages under the `qccodec.codecs` entry point group. A `FileInput` resolves to the pass-through file codec.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `str \| Inputs` | A program name, or an input whose program should be resolved. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `CodecNotFoundError` | No codec is available for the program. |

## `qccodec.register(codec: Codec) -> Codec`

Make a codec resolvable by its program name for this process.

A registered codec takes precedence over a built-in with the same name, so scripts can both add new programs and override shipped integrations. The codec is returned so this can be used as a decorator-style one-liner.

## `qccodec.unregister(program: str) -> None`

Remove a codec registered with `register`; built-ins are unaffected.

## `qccodec.supported_programs() -> tuple[str, ...]`

Built-in and installed plugin program names plus any registered in this process.

## `qccodec.Codec(program: str, calctypes: Collection[CalcType | str], *, options: Mapping[str, Any] | None = None, encode: Encoder | None = None, decode: Decoder | None = None, failure: Failure | None = None, propagate_wfn: PropagateWfn | None = None, version_key: VersionKey | None = None, parsers: Iterable[ParserSpec] = (), encode_batch: BatchEncoder | None = None, batch_key: BatchKey | None = None, max_batch: int = 32, cap_threads: CapThreads | None = None, errors: Iterable[ErrorRule] = (), converges: bool | Converges = True)`

Program-specific translation between qcdata objects and native inputs/outputs.

A codec encodes a `ProgramInput` into a `SubprocessInput` or `PythonInput` and decodes the native output back into a qcdata `*Data` object. File-based programs register small parsers with `@codec.parser(...)`; Python-native programs supply a `decode` function instead.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `str` | Name matched against `ProgramInput.program`. | *required* |
| `calctypes` | `Collection[CalcType \| str]` | Calculation types this codec can encode. | *required* |
| `options` | `Mapping[str, Any] \| None` | Decode options and their defaults, e.g. what to collect. Values passed to `decode`/`parse` are validated against these keys and reach parsers as `Context.options`. | `None` |
| `encode` | `Encoder \| None` | Translate an input into a native invocation. See `encoder`. | `None` |
| `decode` | `Decoder \| None` | Translate native output into data. See `decoder`. | `None` |
| `failure` | `Failure \| None` | Detect a failure the program reported. See `failure`. | `None` |
| `propagate_wfn` | `PropagateWfn \| None` | `(output, input_data) -> ProgramInput` placing the wavefunction from a previous output onto the next input as a guess. | `None` |
| `version_key` | `VersionKey \| None` | Turns the program's version string into a PEP 440 version for matching parser `versions`. Not needed when the program already prints versions like `6.1.0`. | `None` |
| `encode_batch` | `BatchEncoder \| None` | Encodes several inputs as one `PythonInput` whose function returns a list with one native value per input, in order. Each value is decoded on its own with this codec's decoder, as if its input had run alone. For libraries that evaluate many structures in one pass, such as machine-learned potentials. Requires `batch_key`. | `None` |
| `batch_key` | `BatchKey \| None` | Returns a key for an input: inputs with equal keys may share a batch; `None` means the input is computed alone. | `None` |
| `max_batch` | `int` | The most inputs one batch may hold. | `32` |
| `cap_threads` | `CapThreads \| None` | `(input_data, threads) -> ProgramInput`: the input with its thread request (ORCA `pal`, Psi4 `-n`) lowered to `threads`, for a runner that grants fewer threads than the input asks for. | `None` |
| `errors` | `Iterable[ErrorRule]` | The program's known failures, as `(pattern, kind, code)` rules matched in order against the message of a `CalculationError` (the failure hook's explanation, or a decoder's): the first rule whose regular expression is found gives the failure its `qcdata.ErrorKind` and code (`scf_not_converged`, `max_iter`, `unknown_key`, ...). A failure no rule matches is kind `internal`. Kinds decide which stored failures a store reuses, so map every failure the program reports. | `()` |
| `converges` | `bool \| Converges` | Whether a calculation has convergence settings an accuracy target could set (an SCF): True, False (a force field, an ML potential), or a function of the input (xtb: not for GFN-FF). It decides what becomes of the shared keyword `accuracy` (`accuracy`): a calculation without convergence settings meets any target as it is; one with them refuses it, since no codec maps targets onto its program's thresholds yet. | `True` |
| `parsers` | `Iterable[ParserSpec]` | Pre-built parser specifications. | `()` |

Raises:

| Type | Description |
| --- | --- |
| `RegistryError` | Only one of `encode_batch` and `batch_key` is given, `max_batch` is not positive, or an error rule names no `qcdata.ErrorKind` or holds an invalid regular expression. |

### `encoder(func: F) -> F`

Register `func(input_data) -> SubprocessInput | PythonInput`.

### `decoder(func: F) -> F`

Register `func(input_data, native_output) -> Data` in place of parsers.

Raises:

| Type | Description |
| --- | --- |
| `RegistryError` | The codec has parsers or options, which only the parser pipeline uses. |

### `failure(func: F) -> F`

Register `func(ctx)` returning a message if the program failed, else None.

A message makes decoding recover partial data and then raise `CalculationError` with that data attached. A failure with structured facts returns `(message, details)` instead: `details` becomes the error's `qcdata.ErrorInfo.details` (for `host_memory` and `device_memory`, `required_gib` and `available_gib`, as qcdata's conventions name them).

### `warning(func: F) -> F`

Register `func(ctx)` returning the warnings a run's output gives.

For results a program delivered but the caller should know about, such as an SCF it accepted unconverged (code `loosely_converged`). It runs on every output, failed or not, and returns an empty list when there is nothing to say.

### `warnings(input_data: ProgramInput, *, stdout: str | None = None, directory: str | Path | None = None) -> list[ProgramWarning]`

The warnings the codec's warning hook finds in a run's output.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `input_data` | `ProgramInput` | The input that produced the output. | *required* |
| `stdout` | `str \| None` | The program's captured output. | `None` |
| `directory` | `str \| Path \| None` | The calculation directory holding output files. | `None` |

### `add_error(pattern: str, kind: str, code: str | None = None) -> None`

Classify failures whose message matches `pattern` (see `errors`).

Raises:

| Type | Description |
| --- | --- |
| `RegistryError` | `kind` is not a `qcdata.ErrorKind` or `pattern` is not a regular expression. |

### `classify(message: str) -> tuple[str, str | None]`

Return the kind and code of a failure from its message.

Returns:

| Type | Description |
| --- | --- |
| `str` | The kind and code of the first `errors` rule whose pattern is found in |
| `str \| None` | `message`; `("internal", None)` when none is. |

### `parser(*, target: Target | None = None, calctypes: Collection[CalcType | str] | None = None, file: FileRef = STDOUT, required: bool = True, versions: str | None = None) -> Callable[[F], F]`

Register a parser function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `target` | `Target \| None` | Result field to fill, or a tuple for a nested field. Directory parsers may omit it and return a mapping merged into the result. | `None` |
| `calctypes` | `Collection[CalcType \| str] \| None` | Calculation types this parser applies to; all when omitted. | `None` |
| `file` | `FileRef` | `"stdout"` (default), `"directory"` (the parser receives a `Context`), a file name/glob relative to the directory, or a function of the `Context` returning such a name. | `STDOUT` |
| `required` | `bool` | If True, a missing file or `MatchNotFoundError` fails decoding unless partial data is being recovered. | `True` |
| `versions` | `str \| None` | Program versions this parser applies to, as a PEP 440 specifier such as `">=6.0"` or `">=5.0,<6.0"`; every version when omitted. Parsers for the same target may coexist when each declares `versions`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Callable[[F], F]` | The original function, unchanged, so it can be called and tested directly. |

### `encode(input_data: Inputs) -> NativeInput`

Translate an input into a native invocation without executing it.

The shared keyword `accuracy` is checked here for every codec (`accuracy`) and left out before the codec's encoder sees the input: the program never sees it.

Raises:

| Type | Description |
| --- | --- |
| `EncoderError` | The codec has no encoder, the input's program or calculation type is not supported, the input sets an `accuracy` the calculation cannot honour, or the encoder returned something other than a `SubprocessInput` or `PythonInput`. |

### `accuracy(inp: ProgramInput) -> Accuracy | None`

Read the input's accuracy target, refusing one the calculation cannot honour.

The shared keyword `accuracy` is read with `qcdata.Accuracy.from_keywords`, as every program reads it; `null` sets no target. A calculation without convergence settings (`converges` false: an ML potential, a GFN-FF or non-SCC DFTB single point) meets any target as it is, so it accepts one and records it as met (`accuracy_record`). One with convergence settings refuses it, since no codec turns a target into its program's thresholds yet.

Returns:

| Type | Description |
| --- | --- |
| `Accuracy \| None` | The target the calculation accepts, or None when it sets none. |

Raises:

| Type | Description |
| --- | --- |
| `EncoderError` | Kind `input` for a value that is not a target (the reader's code: `unknown_key`, `no_effect` for an object with no target); kind `unsupported` for a target of a calculation with convergence settings. |

### `batch_key(input_data: Inputs) -> Hashable | None`

Return the key under which an input may share a batch, or None.

None when the codec cannot batch, the input is not a `ProgramInput` this codec computes, or the codec computes this input alone (for example a Hessian, where libraries take one structure at a time), or the input sets an `accuracy` the codec refuses, so that its refusal names the input.

### `encode_batch(inputs: Sequence[ProgramInput]) -> PythonInput`

Encode inputs that share a batch key as one Python invocation.

Its function returns a list of native values, one per input in order; decode each with `decode(input, PythonOutput(value=...))`.

Raises:

| Type | Description |
| --- | --- |
| `EncoderError` | The codec cannot batch, the list is empty or longer than `max_batch`, or the inputs do not share one batch key. |

### `decode(input_data: Inputs, native_output: NativeOutput, options: Mapping[str, Any] | None = None) -> Data`

Interpret native output, returning data or raising with partial data.

When the run failed (for example a nonzero exit status), whatever can be parsed is recovered, and if the codec's failure hook explains the failure `CalculationError` carries that explanation and the recovered data.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `input_data` | `Inputs` | The input that produced the output. | *required* |
| `native_output` | `NativeOutput` | What the runner observed. | *required* |
| `options` | `Mapping[str, Any] \| None` | Overrides for this codec's declared `options`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `CalculationError` | The program failed and the failure hook (or the decoder) says why; its kind and code come from the codec's `errors`. |
| `ParserError` | A required output is missing or malformed in a run that did not fail. |

### `parse(calctype: CalcType | str, *, stdout: str | None = None, directory: str | Path | None = None, input_data: ProgramInput | None = None, failed: bool = False, options: Mapping[str, Any] | None = None, version: str | None = None, as_dict: bool = False, check_failure: bool = True, report_failure: bool | None = None) -> StructuredData | dict[str, Any]`

```python
parse(calctype: CalcType | str, *, stdout: str | None = None, directory: str | Path | None = None, input_data: ProgramInput | None = None, failed: bool = False, options: Mapping[str, Any] | None = None, version: str | None = None, as_dict: Literal[True], check_failure: bool = True, report_failure: bool | None = None) -> dict[str, Any]
```

```python
parse(calctype: CalcType | str, *, stdout: str | None = None, directory: str | Path | None = None, input_data: ProgramInput | None = None, failed: bool = False, options: Mapping[str, Any] | None = None, version: str | None = None, as_dict: Literal[False] = False, check_failure: bool = True, report_failure: bool | None = None) -> StructuredData
```

Run this codec's parsers over saved artifacts without running the program.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `calctype` | `CalcType \| str` | The type of calculation that produced the artifacts. | *required* |
| `stdout` | `str \| None` | The program's captured output. | `None` |
| `directory` | `str \| Path \| None` | The calculation directory holding output files. | `None` |
| `input_data` | `ProgramInput \| None` | The input used for the calculation, for parsers that need it. | `None` |
| `failed` | `bool` | Recover what is available from a failed calculation. Missing files and values are tolerated; malformed values still fail. | `False` |
| `options` | `Mapping[str, Any] \| None` | Overrides for this codec's declared `options`. | `None` |
| `version` | `str \| None` | The program version, when the output does not print it or should be overridden. Otherwise the version parser supplies it. | `None` |
| `as_dict` | `bool` | Return the collected values instead of a validated model. | `False` |
| `check_failure` | `bool` | Run the codec's failure hook first. Nested decodes of partial logs turn this off. | `True` |
| `report_failure` | `bool \| None` | Raise `CalculationError` when the failure hook explains a failure. Defaults to `not failed`, so recovery mode returns partial data quietly; `decode` passes True so a program that exited with an error still reports why. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `StructuredData \| dict[str, Any]` | The qcdata model for `calctype`, or a dictionary when `as_dict`. |

Raises:

| Type | Description |
| --- | --- |
| `ParserError` | A required file is missing or a value is malformed. |
| `MatchNotFoundError` | A required parser found no match. |
| `CalculationError` | The failure hook explained a failure and `report_failure` is true; its kind and code come from the codec's `errors`. Recovered data is attached to every exception as `.data`. |

## `qccodec.Context(codec: Codec, calctype: CalcType, stdout: str | None = None, directory: Path | None = None, input_data: ProgramInput | None = None, failed: bool = False, options: dict[str, Any] = dict(), version: str | None = None)`

Everything a parser may need beyond the contents of one file.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `codec` | `Codec` | The codec running the decode; used for nested decoding. |
| `calctype` | `CalcType` | The calculation type being decoded. |
| `stdout` | `str \| None` | Captured program output, if available. |
| `directory` | `Path \| None` | The calculation directory, if available. |
| `input_data` | `ProgramInput \| None` | The input used for the calculation, if available. |
| `failed` | `bool` | Whether partial data is being recovered from a failed run. |
| `options` | `dict[str, Any]` | The codec's options merged with those passed for this decode. |
| `version` | `str \| None` | The program version string, once known. |

### `path(pattern: str) -> Path`

Resolve a file name or glob pattern to exactly one path in the directory.

Raises:

| Type | Description |
| --- | --- |
| `FileNotFoundError` | No directory is available or nothing matches. |
| `ParserError` | The pattern matches more than one file. |

### `read(pattern: str) -> str`

Read the text of the single file matching a name or glob pattern.

### `contents(spec: ParserSpec) -> Any`

Return what a parser receives: stdout, this context, or a file's text.

Raises:

| Type | Description |
| --- | --- |
| `FileNotFoundError` | The parser's input is not available. |

### `decode(calctype: CalcType | str, *, stdout: str | None = None, directory: str | Path | None = None) -> StructuredData`

Parse another set of artifacts with this codec, e.g. one trajectory step.

The failure hook is not run again: the whole run was already checked before this parser was called, and partial logs such as one optimization step would not pass a whole-run check.

## `qccodec.ParserSpec(parser: Callable[..., Any], file: FileRef, calctypes: frozenset[CalcType], required: bool, target: Target | None, versions: SpecifierSet | None = None)`

A registered parser and the metadata that decides when it runs.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `parser` | `Callable[..., Any]` | The parser function. It receives file contents, or a `Context` when `file` is `"directory"`. |
| `file` | `FileRef` | `"stdout"`, `"directory"`, a file name or glob pattern relative to the calculation directory, or a function of the `Context` that returns such a name. |
| `calctypes` | `frozenset[CalcType]` | Calculation types for which this parser runs. |
| `required` | `bool` | Whether a missing file or value fails decoding. |
| `target` | `Target \| None` | Where the parsed value is stored on the result. A tuple creates nested fields. `None` is permitted only for directory parsers, which then return a mapping merged into the result. |
| `versions` | `SpecifierSet \| None` | Program versions this parser applies to, as a PEP 440 specifier set; `None` means every version. |

## Native inputs and outputs

## `qccodec.SubprocessInput(command: tuple[str, ...], files: Mapping[str, str | bytes] = dict(), wavefunction_files: tuple[str, ...] = (), environment: Mapping[str, str] = dict(), threads: int | None = None, gpus: int = 0)`

A command and the files it needs, to run inside a calculation directory.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `command` | `tuple[str, ...]` | The argument vector; the executable is the first element. |
| `files` | `Mapping[str, str \| bytes]` | Files written to the calculation directory before running. |
| `wavefunction_files` | `tuple[str, ...]` | Relative glob patterns of restart files worth keeping. |
| `environment` | `Mapping[str, str]` | Environment defaults required by the program. |
| `threads` | `int \| None` | CPU threads the calculation requests (ORCA `pal`, Psi4 `-n`), so a runner computing several at once can keep their total within the available cores. None: no request; it runs with the runner's grant (through `OMP_NUM_THREADS`) and counts one thread when packed. |
| `gpus` | `int` | GPUs the calculation uses; a runner gives each calculation its own. |

## `qccodec.PythonInput(function: Callable[..., Any], args: tuple[Any, ...] = (), kwargs: Mapping[str, Any] = dict(), files: Mapping[str, str | bytes] = dict(), child_callback: str | None = None, children_callback: str | None = None, directory_keyword: str | None = None, device_keyword: str | None = None, loggers: tuple[str, ...] = (), wavefunction_files: tuple[str, ...] = (), environment: Mapping[str, str] = dict(), threads: int | None = None, gpus: int = 0)`

A Python callable with its arguments, to run inside a calculation directory.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `function` | `Callable[..., Any]` | The callable to invoke. |
| `args` | `tuple[Any, ...]` | Positional arguments. |
| `kwargs` | `Mapping[str, Any]` | Keyword arguments. |
| `files` | `Mapping[str, str \| bytes]` | Files written to the calculation directory before running. |
| `child_callback` | `str \| None` | Keyword name into which the runner injects a function that computes child calculations synchronously; only for integrations such as optimizers that drive other programs. |
| `children_callback` | `str \| None` | Keyword name into which the runner injects a function that computes several independent child calculations at once and returns their outputs in order (`ComputeChildren`), so a runner can batch or parallelize them; for drivers that need many structures per step, such as a path optimization's images. A runner that does not support it leaves the keyword out, so the function should fall back to `child_callback` one input at a time. |
| `directory_keyword` | `str \| None` | Keyword name into which the runner injects the calculation directory (an absolute `Path`). Naming it declares that the function writes its files there and reports only through `loggers`, so the runner calls it without changing the working directory, environment or output streams (`qccodec.run.call_python`), and it may run in the caller's process; `environment` is then not applied. |
| `device_keyword` | `str \| None` | Keyword name into which the runner injects the device it granted a calculation that uses GPUs (`gpus`): `cuda:N`, the first granted GPU as this process's CUDA device (`RunContext.device_ordinals <qccompute.program.RunContext.device_ordinals>`), or `cpu` when it granted none. Left out when the function is called without a runner, so the library chooses. |
| `loggers` | `tuple[str, ...]` | Python logger names whose output should be captured: the loggers that emit the records, since a logger's own filters do not see its children's. |
| `wavefunction_files` | `tuple[str, ...]` | Relative glob patterns of restart files worth keeping. |
| `environment` | `Mapping[str, str]` | Environment defaults required by the library. |
| `threads` | `int \| None` | CPU threads the calculation requests; None: the runner's grant. |
| `gpus` | `int` | GPUs the calculation uses; a runner gives each calculation its own. |

## `qccodec.SubprocessOutput(stdout: str = '', directory: Path | None = None, returncode: int | None = None, error: Exception | None = None, traceback: str | None = None)`

What a subprocess produced; `stdout` holds merged stdout and stderr.

### `failed: bool`

Whether launching or running the process failed.

## `qccodec.PythonOutput(value: Any = None, stdout: str = '', directory: Path | None = None, error: Exception | None = None, traceback: str | None = None)`

What a Python callable produced: its return value, merged logs, or an error.

### `failed: bool`

Whether invoking the callable raised an exception.

## Parsing helpers

## `qccodec.re_search(regex: str, contents: str, flags: int = 0) -> re.Match[str]`

Return the first match of `regex` in `contents`.

Raises:

| Type | Description |
| --- | --- |
| `MatchNotFoundError` | No match is found. |

## `qccodec.re_finditer(regex: str, contents: str, flags: int = 0) -> list[re.Match[str]]`

Return all matches of `regex` in `contents`.

Raises:

| Type | Description |
| --- | --- |
| `MatchNotFoundError` | No match is found. |

## Checking keywords

## `qccodec.reject_unknown(program: str, keywords: Iterable[str], known: Collection[str], *, where: str = 'keyword') -> None`

Refuse names that are not settings of the program, so typos fail at once.

Every setting given must affect the calculation, and a misspelled one would otherwise be ignored or reach the program as something else.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `str` | The program, for the message. | *required* |
| `keywords` | `Iterable[str]` | The names given. | *required* |
| `known` | `Collection[str]` | The names the program accepts here. | *required* |
| `where` | `str` | What the names are, for the message (`keyword`, `block`, `option in group 'calculation'`). | `'keyword'` |

Raises:

| Type | Description |
| --- | --- |
| `EncoderError` | Kind `input`, code `unknown_key`, naming each unknown name with the closest known one, or listing the known names when none is close. |

## Exceptions

Exceptions raised by codecs, parsers, and the registry.

## `BaseError`

Base class for qccodec exceptions.

## `DecoderError`

Raised when native output cannot be decoded.

## `EncoderError(message: str, *, kind: str = 'input', code: str | None = None)`

An input the codec refuses before anything runs.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `message` | `str` | Why, naming the setting and, for a misspelled key, the closest one. | *required* |
| `kind` | `str` | The `qcdata.ErrorKind` of the refusal: `input` (settings or a structure the program cannot run as given) or `unsupported` (a valid request the program does not implement). | `'input'` |
| `code` | `str \| None` | The shared code refining it, if one applies: `unknown_key`, `not_applicable`, `no_effect` or `not_modeled`. | `None` |

## `ParserError(message: str, data: StructuredData | None = None)`

Base class for parser failures; `data` holds any recovered results.

## `MatchNotFoundError(regex: str, contents: str)`

Raised when a parser finds no match for its pattern.

## `RegistryError`

Raised when a codec or parser registration is invalid.

## `DataCollectorError`

Raised when two parsers fill the same result field.

## `CodecNotFoundError(message: str, *, kind: str = 'input', code: str | None = None)`

No built-in integration is available for this name.

## `CalculationError(message: str, data: StructuredData | None = None, *, kind: str = 'internal', code: str | None = None, details: dict[str, Any] | None = None)`

The program reported failure; data holds any recovered scientific results.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `message` | `str` | The program's explanation. | *required* |
| `data` | `StructuredData \| None` | The results recovered from the failed run. | `None` |
| `kind` | `str` | The `qcdata.ErrorKind` of the failure. A codec classifies the failures it knows (`Codec` `errors`); anything else stays `internal`. | `'internal'` |
| `code` | `str \| None` | A code refining the kind (`scf_not_converged`, `max_iter`, `unknown_key`), if one applies. | `None` |
| `details` | `dict[str, Any] \| None` | Structured facts about the failure, as plain JSON (`qcdata.ErrorInfo.details`): `required_gib` and `available_gib` for `host_memory` and `device_memory`. | `None` |

## `DependencyNotFoundError`

A codec explicitly reports an unavailable execution dependency.

## `StoppedError`

A program killed because its caller asked its calculation to stop.

Its calculation fails with kind `stopped`, keeping what the codec recovers from the program's output so far.

## Testing codecs

Test helpers for codecs: fixture cases, a case runner, and a codec contract check.

A *case* is a directory holding one program run and what a codec must make of it::

```text
tests/data/<program>/<case>/
    input.json      ProgramInput used for the run (program, calctype, structure, ...)
    expected.json   the qcdata *Data object the codec must produce
    stdout          captured program output (optional)
    <files>         output files at their real relative paths, e.g. scr.geom/optim.xyz
    case.json       optional settings: {"options": {...}, "failed": true,
                    "raises": "CalculationError", "kind": "convergence",
                    "code": "scf_not_converged", "details": {...},
                    "warnings": ["loosely_converged"], "directory": true}
    encoded/        optional: command.txt (one argument per line) and the native
                    input files codec.encode(input) must generate
```

`cases(root)` discovers every such directory below `root`; `run_case` checks encoding, the full decode, and each registered parser on its own file against the matching slice of `expected.json`; `check_codec` verifies the structural contract every codec must satisfy, with or without fixtures.

Typical test module::

```text
import pytest
from qccodec import get_codec
from qccodec.testing import cases, run_case

@pytest.mark.parametrize("case", cases("tests/data"), ids=str)
def test_case(case):
    run_case(get_codec(case.input_data.program), case)
```

## `Case(path: Path, name: str, input_data: ProgramInput, expected: StructuredData | None, stdout: str | None, directory: Path | None, options: dict[str, Any] = dict(), failed: bool = False, raises: str | None = None, kind: str | None = None, code: str | None = None, details: dict[str, Any] | None = None, warnings: list[str] = list(), encoded: Path | None = None)`

One fixture directory, loaded.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `path` | `Path` | The case directory; output files live here. |
| `name` | `str` | `<program>/<case>` for test ids. |
| `input_data` | `ProgramInput` | The input that produced the run. |
| `expected` | `StructuredData \| None` | The data the codec must produce, or the partial data attached to the expected exception. `None` when no `expected.json` exists. |
| `stdout` | `str \| None` | Captured output, if the case has a `stdout` file. |
| `directory` | `Path \| None` | `path` when output files should be visible to parsers. |
| `options` | `dict[str, Any]` | Decode options passed to the codec. |
| `failed` | `bool` | Decode in recovery mode. |
| `raises` | `str \| None` | Name of the exception class the decode must raise, if any. |
| `kind` | `str \| None` | The error kind the raised exception must carry (`CalculationError` and `EncoderError` have one), if any. |
| `code` | `str \| None` | The error code it must carry, if `kind` is given. |
| `details` | `dict[str, Any] \| None` | The details a raised `CalculationError` must carry (`required_gib`, ...), if given. |
| `warnings` | `list[str]` | The codes of the warnings the codec's warning hook must give, in order; none unless given. |
| `encoded` | `Path \| None` | The `encoded/` directory with expected native inputs, if present. |

## `load_case(path: str | Path) -> Case`

Load one case directory.

## `cases(root: str | Path) -> list[Case]`

Discover every case directory below `root` (any directory holding input.json).

## `assert_data_equal(actual: Any, expected: Any, *, rtol: float = 1e-09, atol: float = 0.0, where: str = 'data') -> None`

Compare qcdata objects, arrays, or containers structurally.

Numbers compare within `rtol`/`atol`; `execution` metadata and `qcdata_version` are ignored because they vary between runs.

Raises:

| Type | Description |
| --- | --- |
| `AssertionError` | Describing the first difference found. |

## `check_encoding(codec: Codec, case: Case, *, rtol: float = 1e-09) -> None`

Compare `codec.encode(case.input_data)` against the case's `encoded/` files.

## `check_parsers(codec: Codec, case: Case, *, rtol: float = 1e-09, atol: float = 0.0) -> None`

Call every applicable parser directly and compare with its expected slice.

## `run_case(codec: Codec, case: Case, *, rtol: float = 1e-09, atol: float = 0.0) -> None`

Check a codec against one fixture case.

Verifies, in order: the encoded native inputs when `encoded/` exists; the warnings the codec gives, which must have the codes `case.json` lists (none by default); the full decode, which must produce `expected.json` or raise the exception named in `case.json` (with its `kind`, `code` and `details`, when given) with `expected.json` attached as partial data; and each registered parser applied directly to its own file.

Raises:

| Type | Description |
| --- | --- |
| `AssertionError` | With a description of the first mismatch. |

## `check_codec(codec: Codec, *, inputs: Iterable[ProgramInput] = (), calctypes: Collection[CalcType] | None = None) -> None`

Verify the structural contract every codec must satisfy.

Checks that parser targets name real result fields for every calculation type they apply to, that decoding nothing in recovery mode yields a typed empty result and in strict mode raises with typed partial data, that option defaults are well formed, and that encoding each of `inputs` yields a native invocation whose files stay inside the calculation directory.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `codec` | `Codec` | The codec to check. | *required* |
| `inputs` | `Iterable[ProgramInput]` | Inputs the codec must be able to encode. | `()` |
| `calctypes` | `Collection[CalcType] \| None` | Calculation types to exercise; defaults to `codec.calctypes`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `AssertionError` | Listing every problem found. |

## `check_normal_modes(data: Any, symbols: list[str], *, min_overlap: float = 0.97, rtol: float = 0.01) -> None`

Verify normal modes follow qcdata's definition and match the Hessian.

Each mode must have unit length, there must be one per frequency, and, when the data has a Hessian, each mode weighted by the square root of the atomic masses must be (nearly) an eigenvector of the mass-weighted Hessian whose eigenvalue gives the reported frequency. This catches modes in the wrong frame, the wrong atom order, or a mass-weighted convention.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Any` | A `SinglePointData` with a `vibrational_analysis`. | *required* |
| `symbols` | `list[str]` | The input structure's element symbols. | *required* |
| `min_overlap` | `float` | Smallest acceptable overlap with the Hessian's eigenvector; below 1 for programs that print modes with few digits. | `0.97` |
| `rtol` | `float` | Relative tolerance between reported and Hessian frequencies. | `0.01` |

Raises:

| Type | Description |
| --- | --- |
| `AssertionError` | Listing every problem found. |
