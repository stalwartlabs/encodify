# Change Log

All notable changes to this project will be documented in this file. This project adheres to [Semantic Versioning](https://semver.org/).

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
