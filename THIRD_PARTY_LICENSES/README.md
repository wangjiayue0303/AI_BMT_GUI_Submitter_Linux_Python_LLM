# Third-party licenses

The Python code in this repository is licensed under the Apache License 2.0 (see `../LICENSE`).

The AI-BMT runtime (`bin/`, `lib/`, `plugins/`), distributed as GitHub Release assets, contains the
third-party components below. Their license texts are in this directory.

| Component | Version | License | Where it is used | Files |
|---|---|---|---|---|
| Qt | 6.7.3 | LGPL-3.0 | shared libraries in `lib/libQt6*.so*` and `plugins/` (dynamically linked) | [Qt/](Qt/README.md) |
| ICU | 73.2 | Unicode License (ICU) | shared libraries in `lib/libicu*.so*` (used by Qt) | [ICU/LICENSE](ICU/LICENSE) |
| pybind11 | 2.13.6 | BSD-3-Clause | compiled into `bin/ai_bmt_interface_python.*.so` | [pybind11/LICENSE](pybind11/LICENSE) |
| tokenizers-cpp | c586c52 | Apache-2.0 | statically linked into `lib/libAI_BMT_GUI_Library.so` (local token counting for LLM Serving) | [tokenizers-cpp/LICENSE](tokenizers-cpp/LICENSE) |
| Hugging Face tokenizers and other Rust crates | tokenizers 0.21.4 | MIT / Apache-2.0 / BSD / Zlib / BSL-1.0 / Unicode-3.0 / Unlicense (per crate) | statically linked, part of tokenizers-cpp | [rust-crates.md](rust-crates.md) |
| Oniguruma | 6.9.10 (via onig_sys 69.9.3) | BSD-2-Clause | statically linked, used by the tokenizers crate | [oniguruma/COPYING](oniguruma/COPYING) |
| SentencePiece | 0.2.2 | Apache-2.0 | statically linked, part of tokenizers-cpp | [sentencepiece/LICENSE](sentencepiece/LICENSE) |
| Abseil | 20260107.1 | Apache-2.0 | statically linked, used by SentencePiece | [abseil-cpp/LICENSE](abseil-cpp/LICENSE) |
| protobuf-lite | bundled with SentencePiece | BSD-3-Clause | statically linked, used by SentencePiece | [protobuf-lite/LICENSE](protobuf-lite/LICENSE) |
| Darts-clone | bundled with SentencePiece | BSD-2-Clause | statically linked, used by SentencePiece | [darts_clone/LICENSE](darts_clone/LICENSE) |
| esaxx | bundled with SentencePiece | MIT | statically linked, used by SentencePiece | [esaxx/LICENSE](esaxx/LICENSE) |
| msgpack-c | bundled with tokenizers-cpp | BSL-1.0 | header-only, part of tokenizers-cpp | [msgpack-c/LICENSE_1_0.txt](msgpack-c/LICENSE_1_0.txt) |

The AI-BMT benchmark core (`lib/libAI_BMT_GUI_Library.so`) itself is distributed in binary form only.
