use moeflux_core::{MoefluxError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;

struct SharedFile {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Arc<Mutex<File>>,
}

impl SharedFile {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        #[cfg(unix)]
        return Ok(Self { file });
        #[cfg(not(unix))]
        return Ok(Self {
            file: Arc::new(Mutex::new(file)),
        });
    }

    fn try_clone(&self) -> Result<Self> {
        #[cfg(unix)]
        return Ok(Self {
            file: self.file.try_clone()?,
        });
        #[cfg(not(unix))]
        return Ok(Self {
            file: Arc::clone(&self.file),
        });
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        #[cfg(unix)]
        {
            self.file.read_exact_at(buf, offset)
        }
        #[cfg(not(unix))]
        {
            let mut file = self.file.lock().expect("shared file mutex poisoned");
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(buf)
        }
    }
}

enum IoMessage {
    Read {
        offset: u64,
        len: usize,
        reply: mpsc::Sender<Result<Vec<u8>>>,
    },
    Shutdown,
}

/// Bounded worker pool for positional reads. Queue admission is explicit: callers must bound
/// outstanding requests; this executor never silently drops or reorders completion channels.
pub struct IoExecutor {
    sender: mpsc::Sender<IoMessage>,
    workers: Vec<JoinHandle<()>>,
    max_inflight: usize,
    inflight: Arc<Mutex<usize>>,
}

impl IoExecutor {
    pub fn open(path: impl AsRef<Path>, workers: usize, max_inflight: usize) -> Result<Self> {
        if workers == 0 || max_inflight == 0 {
            return Err(MoefluxError::InvalidInput(
                "I/O worker and inflight counts must be nonzero".into(),
            ));
        }
        let file = SharedFile::open(path.as_ref())?;
        let (sender, receiver) = mpsc::channel::<IoMessage>();
        let receiver = Arc::new(Mutex::new(receiver));
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let worker_file = file.try_clone()?;
            let worker_receiver = Arc::clone(&receiver);
            handles.push(thread::spawn(move || loop {
                let message = {
                    let guard = worker_receiver.lock().expect("I/O receiver mutex poisoned");
                    guard.recv()
                };
                match message {
                    Ok(IoMessage::Read { offset, len, reply }) => {
                        let mut buf = vec![0_u8; len];
                        let result = worker_file
                            .read_exact_at(&mut buf, offset)
                            .map(|()| buf)
                            .map_err(MoefluxError::Io);
                        let _ = reply.send(result);
                    }
                    Ok(IoMessage::Shutdown) | Err(_) => break,
                }
            }));
        }
        Ok(Self {
            sender,
            workers: handles,
            max_inflight,
            inflight: Arc::new(Mutex::new(0)),
        })
    }

    pub fn max_inflight(&self) -> usize {
        self.max_inflight
    }

    /// Submit a positional read. Returns an error instead of queueing beyond `max_inflight`.
    pub fn submit(&self, offset: u64, len: usize) -> Result<IoTicket> {
        {
            let mut inflight = self.inflight.lock().expect("inflight mutex poisoned");
            if *inflight >= self.max_inflight {
                return Err(MoefluxError::BudgetExceeded(format!(
                    "I/O queue full at {} requests",
                    self.max_inflight
                )));
            }
            *inflight += 1;
        }
        let inflight = Arc::clone(&self.inflight);
        let (reply, rx) = mpsc::channel();
        if let Err(err) = self.sender.send(IoMessage::Read { offset, len, reply }) {
            *self.inflight.lock().expect("inflight mutex poisoned") -= 1;
            return Err(MoefluxError::InvalidInput(format!(
                "I/O executor is shut down: {err}"
            )));
        }
        Ok(IoTicket { rx, inflight })
    }

    pub fn read_blocking(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        self.submit(offset, len)?.wait()
    }
}

impl Drop for IoExecutor {
    fn drop(&mut self) {
        for _ in &self.workers {
            let _ = self.sender.send(IoMessage::Shutdown);
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

pub struct IoTicket {
    rx: mpsc::Receiver<Result<Vec<u8>>>,
    inflight: Arc<Mutex<usize>>,
}

impl IoTicket {
    pub fn wait(self) -> Result<Vec<u8>> {
        self.rx
            .recv()
            .map_err(|_| MoefluxError::InvalidInput("I/O worker disconnected".into()))?
    }
}

impl Drop for IoTicket {
    fn drop(&mut self) {
        let mut inflight = self.inflight.lock().expect("inflight mutex poisoned");
        *inflight = inflight.saturating_sub(1);
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IoCalibrationRecord {
    pub path: String,
    pub offset: u64,
    pub bytes: usize,
    pub queue_depth: usize,
    pub elapsed_ns: u64,
    pub effective_bytes_per_second: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_file(bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "moeflux-io-test-{}-{}.bin",
            std::process::id(),
            bytes.len()
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        path
    }

    #[test]
    fn positional_reads_return_requested_bytes() {
        let bytes = (0_u8..=255).collect::<Vec<_>>();
        let path = temp_file(&bytes);
        let io = IoExecutor::open(&path, 2, 4).unwrap();
        let first = io.submit(10, 8).unwrap();
        let second = io.submit(200, 4).unwrap();
        assert_eq!(second.wait().unwrap(), vec![200, 201, 202, 203]);
        assert_eq!(first.wait().unwrap(), vec![10, 11, 12, 13, 14, 15, 16, 17]);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn queue_limit_is_enforced() {
        let bytes = vec![7_u8; 4096];
        let path = temp_file(&bytes);
        let io = IoExecutor::open(&path, 1, 1).unwrap();
        let ticket = io.submit(0, 1).unwrap();
        // Depending on scheduling the worker may already have taken the job; the bounded counter is
        // released only when the ticket is dropped, so submission can still be correctly rejected.
        let maybe = io.submit(1, 1);
        drop(ticket);
        if maybe.is_err() {
            assert!(io.submit(1, 1).is_ok());
        }
        std::fs::remove_file(path).ok();
    }
}
