# gaussamer-types

[![crates.io](https://img.shields.io/crates/v/gaussamer-types.svg)](https://crates.io/crates/gaussamer-types)
[![docs.rs](https://img.shields.io/docsrs/gaussamer-types)](https://docs.rs/gaussamer-types)

The scene data types shared by the Gaussamer crates.

`Gaussians` stores a splat scene as one array per attribute: position, rotation, scale, opacity and spherical harmonics. `Gaussians::new` checks that the arrays agree in length.

```rust
use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;

let scene = Gaussians::new(
    vec![1.0],                  // opacity
    vec![Vec3::ZERO],           // positions
    vec![[1.0, 0.0, 0.0, 0.0]], // rotations
    vec![Vec3::splat(0.1)],     // scales
    vec![Vec3::ONE],            // base colour (SH DC)
    ShDegree::new(0),
    vec![],                     // higher-order SH
);
assert_eq!(scene.count(), 1);
```

Part of [Gaussamer](https://github.com/SConsul/gaussamer), a gaussian splat viewer and renderer.

## License

MIT or Apache-2.0, at your option.
