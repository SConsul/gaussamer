use bytemuck::Zeroable;

use super::device::{Buffer, Device, Kernel};
use super::params::Params;

/// Matches `BLOCK_ITEMS` in `kernels/sort.h`.
pub(super) const BLOCK_ITEMS: u32 = 2048;
const RADIX_DIGITS: u32 = 256;
const DIGIT_BITS: u32 = 8;

/// Key and value arrays with the scratch space to sort them.
pub(super) struct SortBuffers {
    capacity: u32,
    histogram: Buffer<u32>,
    keys: [Buffer<u32>; 2],
    sums: ScanSums,
    values: [Buffer<u32>; 2],
}

/// Where a sort left its output.
pub(super) struct Sorted {
    pub(super) keys: u64,
    pub(super) values: u64,
}

impl SortBuffers {
    pub(super) fn new(device: &Device, capacity: u32) -> Self {
        let histogram_len = RADIX_DIGITS * capacity.div_ceil(BLOCK_ITEMS).max(1);
        let array = || device.alloc(capacity as usize);
        Self {
            capacity,
            histogram: device.alloc(histogram_len as usize),
            keys: [array(), array()],
            sums: ScanSums::new(device, histogram_len),
            values: [array(), array()],
        }
    }

    pub(super) const fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The arrays to fill before [`Self::sort`].
    pub(super) fn input(&self, device: &Device) -> Sorted {
        Sorted {
            keys: device.address(&self.keys[0]),
            values: device.address(&self.values[0]),
        }
    }

    /// Sorts the first `count` pairs by the low `key_bits` of their keys, keeping ties in order.
    pub(super) fn sort(&self, device: &Device, count: u32, key_bits: u32) -> Sorted {
        assert!(count <= self.capacity);
        assert!((1..=u32::BITS).contains(&key_bits));
        let passes = key_bits.div_ceil(DIGIT_BITS);
        if count > 0 {
            for pass in 0..passes {
                self.pass(device, count, pass);
            }
        }
        let side = passes as usize % 2;
        Sorted {
            keys: device.address(&self.keys[side]),
            values: device.address(&self.values[side]),
        }
    }

    fn pass(&self, device: &Device, count: u32, pass: u32) {
        let blocks = count.div_ceil(BLOCK_ITEMS);
        let (src, dst) = (pass as usize % 2, (pass as usize + 1) % 2);
        let params = Params {
            count,
            dst_keys: device.address(&self.keys[dst]),
            dst_values: device.address(&self.values[dst]),
            histogram: device.address(&self.histogram),
            radix_blocks: blocks,
            radix_shift: pass * DIGIT_BITS,
            src_keys: device.address(&self.keys[src]),
            src_values: device.address(&self.values[src]),
            ..Params::zeroed()
        };
        device.launch(Kernel::RadixCount, blocks, &params);
        self.sums
            .scan(device, params.histogram, RADIX_DIGITS * blocks);
        device.launch(Kernel::RadixScatter, blocks, &params);
    }
}

/// Scratch space for an exclusive prefix sum: one array of block sums per level.
pub(super) struct ScanSums(Vec<Buffer<u32>>);

impl ScanSums {
    pub(super) fn new(device: &Device, capacity: u32) -> Self {
        let mut levels = Vec::new();
        let mut len = capacity;
        while len > BLOCK_ITEMS {
            len = len.div_ceil(BLOCK_ITEMS);
            levels.push(device.alloc(len as usize));
        }
        Self(levels)
    }

    /// Replaces the `count` values at `data` with their exclusive prefix sum.
    pub(super) fn scan(&self, device: &Device, data: u64, count: u32) {
        assert!(count > 0);
        let mut levels = vec![(data, count)];
        for sums in &self.0 {
            let &(scan, count) = levels.last().unwrap();
            if count <= BLOCK_ITEMS {
                break;
            }
            let blocks = count.div_ceil(BLOCK_ITEMS);
            let scan_sums = device.address(sums);
            device.launch(
                Kernel::ScanReduce,
                blocks,
                &Params {
                    count,
                    scan,
                    scan_sums,
                    ..Params::zeroed()
                },
            );
            levels.push((scan_sums, blocks));
        }
        let mut scan_sums = 0;
        for (scan, count) in levels.into_iter().rev() {
            assert!(scan_sums != 0 || count <= BLOCK_ITEMS);
            device.launch(
                Kernel::ScanApply,
                count.div_ceil(BLOCK_ITEMS),
                &Params {
                    count,
                    scan,
                    scan_sums,
                    ..Params::zeroed()
                },
            );
            scan_sums = scan;
        }
    }
}
