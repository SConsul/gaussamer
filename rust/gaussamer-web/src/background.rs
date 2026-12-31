//! Decoding on the worker pool.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures_channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded};
use futures_channel::oneshot;
use pspz::{DecompressedTier, ProgHeader, TierDecompressor};

/// Runs `job` on a worker, or right away on pages that have no worker pool.
pub(super) fn run<T: Send + 'static>(
    job: impl FnOnce() -> T + Send + 'static,
) -> oneshot::Receiver<T> {
    let (sender, receiver) = oneshot::channel();
    spawn(move || assert!(sender.send(job()).is_ok()));
    receiver
}

fn spawn(job: impl FnOnce() + Send + 'static) {
    if rayon::current_num_threads() > 1 {
        rayon::spawn(job);
    } else {
        job();
    }
}

struct Piece {
    bytes: Vec<u8>,
    is_last: bool,
}

struct Worker {
    decompressor: Option<TierDecompressor>,
    done: Option<oneshot::Sender<DecompressedTier>>,
    pieces: UnboundedReceiver<Piece>,
}

struct Shared {
    /// Compressed bytes that no worker has consumed yet, over all tiers.
    backlog: Arc<AtomicUsize>,
    header: Arc<ProgHeader>,
    index: usize,
    is_running: AtomicBool,
    /// Pieces sent but not consumed.
    pending: AtomicUsize,
    /// Only workers lock this: the browser's main thread must never block.
    worker: Mutex<Worker>,
}

/// Decompresses one tier in the background while its bytes arrive.
pub(super) struct TierJob {
    pieces: UnboundedSender<Piece>,
    shared: Arc<Shared>,
}

impl TierJob {
    pub(super) fn new(
        header: Arc<ProgHeader>,
        index: usize,
        backlog: Arc<AtomicUsize>,
    ) -> (Self, oneshot::Receiver<DecompressedTier>) {
        let (sender, pieces) = unbounded();
        let (done, receiver) = oneshot::channel();
        let job = Self {
            pieces: sender,
            shared: Arc::new(Shared {
                backlog,
                header,
                index,
                is_running: AtomicBool::new(false),
                pending: AtomicUsize::new(0),
                worker: Mutex::new(Worker {
                    decompressor: None,
                    done: Some(done),
                    pieces,
                }),
            }),
        };
        (job, receiver)
    }

    pub(super) fn push(&self, bytes: Vec<u8>, is_last: bool) {
        self.shared.backlog.fetch_add(bytes.len(), Ordering::SeqCst);
        self.shared.pending.fetch_add(1, Ordering::SeqCst);
        self.pieces
            .unbounded_send(Piece { bytes, is_last })
            .unwrap();
        if !self.shared.is_running.swap(true, Ordering::SeqCst) {
            let shared = Arc::clone(&self.shared);
            spawn(move || shared.drain());
        }
    }
}

impl Shared {
    fn drain(&self) {
        loop {
            self.drain_available();
            self.is_running.store(false, Ordering::SeqCst);
            // A piece sent just before the store saw a running job and started none.
            if self.pending.load(Ordering::SeqCst) == 0
                || self.is_running.swap(true, Ordering::SeqCst)
            {
                return;
            }
        }
    }

    fn drain_available(&self) {
        let mut worker = self.worker.lock().unwrap();
        let Worker {
            decompressor,
            done,
            pieces,
        } = &mut *worker;
        while let Ok(Piece { bytes, is_last }) = pieces.try_recv() {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            decompressor
                .get_or_insert_with(|| TierDecompressor::new(&self.header, self.index))
                .push(&bytes);
            self.backlog.fetch_sub(bytes.len(), Ordering::SeqCst);
            if is_last {
                let tier = decompressor.take().unwrap().finish();
                assert!(done.take().unwrap().send(tier).is_ok());
            }
        }
    }
}
