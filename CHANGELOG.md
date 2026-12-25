# Change Log

All notable changes to this project will be documented in this file. This project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.4] - 2026-12-25

### Changed
- Quoted-printable bodies are decoded in blocks of 64 bytes: `decode` takes 70 to 84% less time on x86_64 and 37 to 63% less on aarch64, `decoded_len` 85 to 91% and 61 to 72% less.
- `decoded_len` of the lenient base64 engines, such as `base64::MIME`, counts the symbols instead of decoding them: 72% less time on x86_64 and 52 to 54% less on aarch64.
- Builds for `x86-64-v2` no longer split the 32-byte loads of the AVX2 kernels in two: base64 decoding takes 6 to 15% less time and encoding 11% less.
- Base64 encoding and strict decoding of short values, such as tokens, takes 14 to 32% less time on x86_64 and 18 to 26% less on aarch64 in Cargo's default release profile.
- Base32 `encode` and `decode` take 8% less time on x86_64 and 5% less on aarch64, and the vector that `decode` returns is allocated with its exact size.

### Fixed
- RFC 2047: removing the empty ISO-2022-JP designation between adjacent encoded words (1.0.3) also removed bytes from words in other charsets, so an `ESC ( B` at the end of a UTF-8 word was lost when the next word began with an escape sequence. It now only applies to the ISO-2022 charsets.

## [1.0.3] - 2026-11-23

### Fixed
- RFC 2047: joining adjacent ISO-2022-JP encoded words no longer leaves an empty designation (`ESC ( B` followed by `ESC $ B`) that decoders replace with U+FFFD.

## [1.0.2] - 2026-10-02

### Added
- AVX2 base32 kernel.

### Changed

### Fixed

## [1.0.1] - 2026-09-29

### Fixed
- `--cfg encodify_scalar` now forces the portable fallbacks: the build script read `CARGO_CFG_encodify_SCALAR`, but cargo exports cfg names uppercased (`CARGO_CFG_ENCODIFY_SCALAR`), so the SIMD kernels stayed enabled.

## [1.0.0] - 2026-09-28

### Added
- Initial release.

### Changed

### Fixed
