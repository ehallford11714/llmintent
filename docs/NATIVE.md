# Native SDK and operating systems

LLMIntent 1.19.0rc2 includes a Rust crate, C ABI 1, C++17 headers, a CMake package and optional NumPy bindings. They all use the same CPU kernels. A separate tool bridge lets Rust and C++ call Python features such as prompt compilation, trajectory analysis and model inspection.

## Choose an installation

| Use case | Requirements |
| --- | --- |
| Existing Python analysis | Python 3.10+ and the usual llmintent dependencies |
| Rust numerical analysis | Stable Rust with Cargo and a system linker. The crate has no third-party dependencies. |
| C++ numerical analysis | C++17 with a matching SDK build, or Cargo and CMake 3.20+ to build it |
| Python calling the native kernels | A matching library built locally or obtained from a trusted SDK build |
| Rust or C++ calling Python tools | An interpreter with this version of llmintent installed |

The wheel and source distribution contain the SDK **source**. A normal Python install does not compile or load native code. The [Native SDK workflow](https://github.com/ehallford11714/llmintent/actions/workflows/native.yml) provides downloadable built SDKs for successful jobs. Use matching OS, CPU architecture, C runtime and compiler targets. Linux binaries depend on a compatible glibc. Rebuild on the target machine if in doubt.

| System | Build and runtime notes |
| --- | --- |
| Ubuntu and Debian Linux | Install GCC or Clang with the system linker, CMake and stable Rust. Ubuntu CI covers x86-64 and ARM64. |
| Windows x64 | Install Visual Studio C++ Build Tools with the Windows SDK, CMake and Rust for MSVC. Run builds from a Developer PowerShell. Keep the DLL beside the application or on its PATH. |
| macOS | Use Xcode Command Line Tools, CMake and stable Rust. Match Rust and CMake architectures. For deployment, include the dylib on the executable's runtime search path. |
| WSL 2 | Build or install the Linux SDK inside the distribution. Windows DLLs are for Windows processes. |
| Other hosts | The Rust kernels use the standard library. Other distributions, BSD, musl, mobile systems and cross-compilation are outside the tested matrix. PyTorch availability is a separate requirement for Python. |

The workflow uses CPU execution. It does not verify GPU kernels, distributed execution or large pretrained weights.

## Try Python

```sh
python -m pip install "llmintent==1.19.0rc2"
python -m llmintent doctor
python -m llmintent.native build --out ./local-sdk
```

The build command uses Cargo offline, writes to the specified directory and prints the shared library path. Use that path in `NativeEngine(path)` or set `LLMINTENT_NATIVE_LIB` to a trusted absolute path. In a Python session the same build and a controlled edit look like this.

```python
import numpy as np
from llmintent.native import NativeEngine, build

engine = NativeEngine(build("local-sdk"))
state = np.array([1., 2.])
weights = np.eye(2)
edited = engine.patch(state, [4., 5.], [0])
for row in (state, edited):
    print(engine.summarize_logits(engine.readout(row, weights)))
```

The top index changes from 1 to 0. For a real trace pass one captured residual vector and a compatible output matrix. Apply any required final normalization separately. These CPU calls use real float64 arrays and return new arrays. They do not preserve autograd or tensor device placement. Keep using the Torch backend for gradient experiments.

The `doctor` command reports the OS, Linux distribution, WSL status, Python interpreter, CPU architecture, hardware and compiler paths. Compiler discovery checks PATH only. For model loading, `--device auto` selects CUDA, then Apple Metal where PyTorch exposes MPS, then CPU. An explicit `--device cpu` overrides the environment. Some models require a particular backend or dtype.

## Try Rust

From the repository root run the standalone example. The optional trailing argument is a trusted Python interpreter. Without it the example stays entirely native.

```sh
cargo run --locked --offline --manifest-path src/llmintent/native/Cargo.toml --example intervene
cargo run --locked --offline --manifest-path src/llmintent/native/Cargo.toml --example intervene -- python
```

For a separate Cargo project, add a path dependency pointing to the checkout or the `source` directory printed by `python -m llmintent.native doctor`.

```toml
[dependencies]
llmintent-native = { path = "../llmintent/src/llmintent/native" }
```

```rust
use llmintent_native::{patch, readout, summarize_logits};

fn main() -> Result<(), llmintent_native::Error> {
    let edited = patch(&[1., 2.], Some(&[4., 5.]), &[0])?;
    let logits = readout(&edited, &[1., 0., 0., 1.])?;
    assert_eq!(summarize_logits(&logits)?.top_index, 0);
    Ok(())
}
```

## Try C++17

From the repository root build and install the SDK to a local prefix. The same commands work in PowerShell, macOS Terminal and Linux shells.

```sh
cmake -S src/llmintent/native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
cmake --install build/native --config Release --prefix sdk
```

Point your project's `CMAKE_PREFIX_PATH` at the absolute SDK directory at configuration time. With the prebuilt artifact, use the extracted directory containing `include` and `lib`.

```cmake
cmake_minimum_required(VERSION 3.20)
project(example LANGUAGES CXX)
find_package(llmintent CONFIG REQUIRED)
add_executable(example main.cpp)
target_link_libraries(example PRIVATE llmintent::native)
if(WIN32)
  add_custom_command(TARGET example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:llmintent::native>" "$<TARGET_FILE_DIR:example>")
endif()
```

```cpp
#include <llmintent.hpp>
#include <iostream>

int main() {
    const auto edited = llmintent::patch({1, 2}, {4, 5}, {0});
    const auto logits = llmintent::readout(edited, {1, 0, 0, 1});
    std::cout << llmintent::summarize_logits(logits).top_index << '\n';
}
```

## Call a Python tool

Pass the path of a trusted Python executable, the name of a registered `li_` tool and a serialized JSON object. The bridge starts one process per call and sends JSON through standard input without invoking a shell. A successful call returns the tool's JSON payload. Errors surface as Rust I/O errors or C++ exceptions. Tools can load models, use configured endpoints or write files according to their normal behavior. Only invoke tools and arguments you trust.

```rust
let json = llmintent_native::call_tool("python", "li_compile", r#"{"text":"I hear a song"}"#)?;
```

```cpp
auto json = llmintent::call_tool("python", "li_compile", R"({"text":"I hear a song"})");
```

Use `li_status` with `{}` to discover tools. For long-lived model sessions use the Python API or the stdio MCP server.

## Numerical contract

| Function | Behavior |
| --- | --- |
| `sso_score`, `cosine_intensity` | Semantic-structural orthogonality and absolute cosine similarity |
| `entropy`, `kl_divergence` | Natural logs and a 1e-10 probability floor. Nonnegative inputs must sum to one within 1e-6. |
| `summarize_logits` | Stable softmax, first maximum index, top probability and entropy |
| `readout` | One vector times a bias-free vocabulary-by-hidden projection. Rust and C++ take flattened row-major weights. |
| `steer`, `project_out` | Add a scaled direction or remove its one-dimensional projection. A zero projection direction leaves the input unchanged. |
| `patch`, `ablate` | Edit zero-based feature indices. Rust uses `patch(state, None, indices)` for zero ablation. Empty indices leave the input unchanged. |

Inputs must be finite and rows nonempty. The C header defines error codes and buffer ownership. Rust returns `Result`, C++ throws standard exceptions and Python raises exceptions for invalid inputs.

### Migration from rc1

Offline `Model.array()` now derives its synthetic inputs from a stable UTF-8 digest. The PCA benchmark evaluates reconstructions relative to the fitted mean. Regenerate old synthetic reference results before comparing them across processes or platforms. Pretrained weights are unchanged.
