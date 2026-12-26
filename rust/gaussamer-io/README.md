# gaussamer-io

[![crates.io](https://img.shields.io/crates/v/gaussamer-io.svg)](https://crates.io/crates/gaussamer-io)
[![docs.rs](https://img.shields.io/docsrs/gaussamer-io)](https://docs.rs/gaussamer-io)

Load gaussian splat scenes from PLY, `.splat`, SPZ v4 (`.spz`) and PSPZ (`.pspz`).

```rust,no_run
use std::path::Path;

let scene = gaussamer_io::read_scene(Path::new("scene.ply"));
println!("{} splats", scene.count());
```

- `read_scene` picks the format from the file extension, and applies the scene's `.transform.txt` file if there is one
- `read_scene_bytes` does the same for data already in memory, including on wasm
- `read_scene_with_pose` also returns that file's transform and starting camera

These functions panic on malformed or unsupported files.

## Converting to PSPZ

[PSPZ](https://crates.io/crates/pspz) files can be shown while they download.

```sh
cargo install gaussamer-io
to_pspz scene.ply
```

Part of [Gaussamer](https://github.com/SConsul/gaussamer), a gaussian splat viewer and renderer.

## License

MIT or Apache-2.0, at your option.
