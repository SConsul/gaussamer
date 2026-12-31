//! Large buffer uploads that keep the browser's staging memory small.

/// Browsers keep staging memory for as much data as was ever in flight at once, so a whole tier
/// written in one call stays resident for the life of the page.
const PIECE_BYTES: usize = 4 << 20;

/// Writes `data` at byte `offset` of `buffer`, submitting after each piece so that staging memory
/// is reused.
pub(super) fn write_in_pieces(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    offset: usize,
    data: &[u8],
) {
    for (i, piece) in data.chunks(PIECE_BYTES).enumerate() {
        queue.write_buffer(buffer, (offset + i * PIECE_BYTES) as u64, piece);
        queue.submit([]);
    }
}
