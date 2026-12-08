# Gradient Estimation


  The calculation of analytical gradients in parameterized quantum circuits is an essential tool for optimizing variational quantum algorithms, allowing for the efficient evaluation of cost function derivatives with respect to circuit parameters since they facilitate the updating of parameters during the optimization process. This work studies, implements, and evaluates algorithms for calculating analytical gradients using the Ket platform, which provides support for simulating quantum algorithms on classical hardware. The adopted methodology involves studying the main quantum differentiation methods found in the scientific literature, with a focus on Parameter Shift Rule and Hadamard Test algorithms, and then implementing them, validating through the comparison between analytically calculated gradients and those obtained by implementing the algorithms. The work provides a theoretical and practical basis for studying algorithms for gradient calculation in quantum computing, providing a comparison between the main existing methods and their practical applications, demonstrating that the evaluated methods are accurate, and showing the computational advantage of the Hadamard Test in most of the analyzed cases.

## Project structure

```text
src/gradients/
├── hadamard_test/
│   ├── hadamard.py          # Direct and grouped Hadamard Test
│   └── reversed_hadamard.py # Reversed-circuit Hadamard Test
├── psr/
│   ├── advanced.py          # Circuit-level PSR and spectral shift rules
│   └── main.py              # Scalar PSR utilities
├── tests/
│   ├── test_basic.py        # Scalar PSR cases
│   ├── test_advanced.py     # Circuit-level PSR cases
│   ├── test_hadamard.py     # Hadamard and reversed-Hadamard correctness
│   ├── test_performance.py  # Gradient and grouping benchmarks
│   ├── test_qaoa_maxcut.py  # Max-Cut QAOA comparisons and plots
│   └── test_qaoa_qubo.py    # QUBO QAOA comparisons and plots
└── utils/
    └── utils.py             # Shared types, circuit helpers, and shift rules
```

The QAOA tests compare the Python implementations with both native KET gradient strategies: `ParameterShiftRule` and `HadamardTest`. The test circuits use exact state-vector simulation; these results do not include finite-shot sampling noise.

## Requirements

- Python 3.14 or newer
- [`uv`](https://docs.astral.sh/uv/)
- The dependencies declared in `pyproject.toml` (including Ket and NumPy)
- Rust/Cargo only if building the optional local Ket backend libraries

## Install

From the repository root, synchronize the project environment:

```bash
uv sync
```

## Run tests and benchmarks

Each test file can be run directly. For example:

```bash
uv run python src/gradients/tests/test_basic.py
uv run python src/gradients/tests/test_advanced.py
uv run python src/gradients/tests/test_hadamard.py
uv run python src/gradients/tests/test_performance.py
uv run python src/gradients/tests/test_qaoa_maxcut.py
uv run python src/gradients/tests/test_qaoa_qubo.py
```

The QAOA scripts run correctness and performance comparisons and write interactive Plotly reports to the current directory:

- `qaoa_maxcut_training.html`
- `qaoa_maxcut_circuit_budget.html`
- `qaoa_qubo_training.html`
- `qaoa_qubo_circuit_budget.html`

These output files are overwritten when the corresponding script is run again.

## Optional: use locally built Ket libraries

When testing changes to the local Rust backend, build `libket` before `kbw`:

```bash
cargo build --release --manifest-path libket/Cargo.toml
cargo build --release --manifest-path kbw/Cargo.toml
```

On macOS, point the Python bindings to those builds when running a test:

```bash
LIBKET_PATH="$PWD/libket/target/release/libket.dylib" \
KBW_PATH="$PWD/kbw/target/release/libkbw.dylib" \
uv run python src/gradients/tests/test_qaoa_maxcut.py
```

Use the platform-specific shared-library filenames on Linux or Windows. The `libket` and `kbw` libraries must be built from compatible revisions and used together.
