use crate::{rope::YarnRope, GptOssConfig};
use moeflux_cache::{BoundedExpertCache, CacheMetrics, ExpertLease};
use moeflux_core::{ExpertKey, MoefluxError, QuantType, Result};
use moeflux_format::{GgufFile, GgufShardSet, TensorInfo};
use moeflux_kernels::{dequantize_row_mxfp4, dequantize_row_q8_0, dot_mxfp4_f32, dot_q8_0_f32};
use rayon::prelude::*;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub struct GptOssModel {
    shards: GgufShardSet,
    pub config: GptOssConfig,
    rope: YarnRope,
    expert_backend: ExpertBackend,
    #[cfg(feature = "gpu")]
    gpu_head: std::sync::Mutex<Option<GpuOutputHead>>,
    #[cfg(feature = "gpu")]
    gpu_experts: std::sync::Mutex<Option<GpuExpertTier>>,
}

/// Hot experts pinned in device-local VRAM as three persistent matvecs each.
/// Exactness note: identical original quantized weights; only the arithmetic unit
/// and summation order change, within the kernel-ordering noise already characterized.
/// Frequency-guided placement, never substitution: only residency changes.
#[cfg(feature = "gpu")]
pub struct GpuExpertTier {
    ctx: moeflux_vulkan::compute::VulkanContext,
    experts: std::collections::HashMap<(usize, usize), moeflux_vulkan::compute::ExpertGpuTriple>,
    vram_bytes: u64,
}

#[cfg(feature = "gpu")]
struct GpuOutputHead {
    ctx: moeflux_vulkan::compute::VulkanContext,
    matvec: moeflux_vulkan::compute::PersistentMatvec,
}

#[cfg(feature = "gpu")]
impl Drop for GpuOutputHead {
    fn drop(&mut self) {
        self.matvec.destroy(&self.ctx);
    }
}

enum ExpertBackend {
    Mmap,
    Streaming(StreamingExpertStore),
}

/// Exact quantized expert loader backed by positional file reads and a byte-bounded cache.
/// It never substitutes or predicts experts; every miss loads the originally selected expert bytes.
pub struct StreamingExpertStore {
    files: Vec<std::sync::Arc<File>>,
    /// Parallel O_DIRECT handles; None where the filesystem rejected direct I/O.
    direct_files: std::sync::Arc<Vec<Option<std::sync::Arc<File>>>>,
    cache: BoundedExpertCache,
    model_fingerprint: String,
    prefetch_tx: std::sync::mpsc::Sender<ExpertFetchSpec>,
    prefetch_workers: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    worker_count: usize,
    inflight: std::sync::Arc<(
        std::sync::Mutex<std::collections::HashSet<ExpertKey>>,
        std::sync::Condvar,
    )>,
    shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    worker_handles: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
}

/// Self-contained specification for fetching one exact quantized expert matrix.
#[derive(Clone)]
pub struct ExpertFetchSpec {
    pub file_index: usize,
    pub key: ExpertKey,
    pub data_offset: u64,
    pub byte_len: usize,
}

impl Drop for StreamingExpertStore {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Relaxed);
        for _ in 0..self.worker_count {
            let _ = self.prefetch_tx.send(ExpertFetchSpec {
                file_index: usize::MAX,
                key: ExpertKey {
                    model_fingerprint: String::new(),
                    layer: 0,
                    expert: 0,
                    quant: String::new(),
                },
                data_offset: 0,
                byte_len: 0,
            });
        }
        if let Ok(mut handles) = self.worker_handles.lock() {
            for handle in handles.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

impl StreamingExpertStore {
    pub fn open(paths: &[PathBuf], capacity_bytes: usize) -> Result<Self> {
        Self::open_with_workers(paths, capacity_bytes, 4)
    }

    pub fn open_with_workers(
        paths: &[PathBuf],
        capacity_bytes: usize,
        prefetch_threads: usize,
    ) -> Result<Self> {
        let files = paths
            .iter()
            .map(File::open)
            .collect::<std::io::Result<Vec<_>>>()?
            .into_iter()
            .map(std::sync::Arc::new)
            .collect::<Vec<_>>();
        let direct_files = paths
            .iter()
            .map(|path| open_direct(path).map(std::sync::Arc::new))
            .collect::<Vec<_>>();
        let model_fingerprint = paths
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join("|");
        let cache = BoundedExpertCache::new(capacity_bytes);
        let (tx, rx) = std::sync::mpsc::channel::<ExpertFetchSpec>();
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let workers = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let inflight = std::sync::Arc::new((
            std::sync::Mutex::new(std::collections::HashSet::new()),
            std::sync::Condvar::new(),
        ));
        let mut handles = Vec::new();
        let direct_files = std::sync::Arc::new(direct_files);
        let direct_files_field = direct_files.clone();
        for _ in 0..prefetch_threads.max(1) {
            let inflight = inflight.clone();
            let rx = rx.clone();
            let files = files.clone();
            let direct_files = direct_files.clone();
            let cache = cache.clone();
            let shutdown = shutdown.clone();
            let workers = workers.clone();
            handles.push(std::thread::spawn(move || {
                loop {
                    let spec = {
                        let Ok(guard) = rx.lock() else { break };
                        guard.recv()
                    };
                    let Ok(spec) = spec else { break };
                    if spec.file_index == usize::MAX
                        || shutdown.load(std::sync::atomic::Ordering::Relaxed)
                    {
                        // Wake other workers so every thread can observe shutdown.
                        break;
                    }
                    workers.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let already = {
                        let mut guard = inflight.0.lock().expect("inflight mutex poisoned");
                        cache.contains(&spec.key) || !guard.insert(spec.key.clone())
                    };
                    if !already {
                        if let Some(file) = files.get(spec.file_index) {
                            let mut bytes = vec![0_u8; spec.byte_len];
                            let direct = direct_files
                                .get(spec.file_index)
                                .and_then(|entry| entry.as_deref());
                            if read_region_impl(direct, file, &mut bytes, spec.data_offset).is_ok()
                            {
                                cache.record_disk_read(spec.byte_len as u64);
                                let _ = cache.insert(spec.key.clone(), bytes.into());
                            }
                        }
                        let mut guard = inflight.0.lock().expect("inflight mutex poisoned");
                        guard.remove(&spec.key);
                        drop(guard);
                        inflight.1.notify_all();
                    }
                    workers.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                }
            }));
        }
        Ok(Self {
            files,
            direct_files: direct_files_field,
            cache,
            model_fingerprint,
            prefetch_tx: tx,
            prefetch_workers: workers,
            worker_count: prefetch_threads.max(1),
            inflight,
            shutdown,
            worker_handles: std::sync::Mutex::new(handles),
        })
    }

    /// Non-blocking exact-expert prefetch hint. Router prediction may only warm the cache;
    /// compute always executes the actually selected experts.
    pub fn hint_prefetch(&self, spec: ExpertFetchSpec) {
        let inflight = self.inflight.0.lock().expect("inflight mutex poisoned");
        if !self.cache.contains(&spec.key) && !inflight.contains(&spec.key) {
            drop(inflight);
            let _ = self.prefetch_tx.send(spec);
        }
    }

    pub fn prefetch_workers_active(&self) -> usize {
        self.prefetch_workers
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn build_spec(
        &self,
        file_index: usize,
        tensor: &TensorInfo,
        expert: usize,
    ) -> Result<ExpertFetchSpec> {
        let input_len = tensor.dimensions[0] as usize;
        let output_len = tensor.dimensions[1] as usize;
        let row_bytes = tensor.quant_type.byte_len(input_len as u64)? as usize;
        let expert_len = row_bytes
            .checked_mul(output_len)
            .ok_or_else(|| MoefluxError::InvalidFormat("expert byte length overflow".into()))?;
        let layer = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|part| part.parse::<u32>().ok())
            .unwrap_or(0);
        let key = ExpertKey {
            model_fingerprint: self.model_fingerprint.clone(),
            layer,
            expert: expert as u32,
            quant: format!("{:?}:{}", tensor.quant_type, tensor.name),
        };
        let data_offset = tensor
            .data_offset
            .checked_add(
                (expert as u64)
                    .checked_mul(expert_len as u64)
                    .ok_or_else(|| MoefluxError::InvalidFormat("expert offset overflow".into()))?,
            )
            .ok_or_else(|| MoefluxError::InvalidFormat("expert offset overflow".into()))?;
        Ok(ExpertFetchSpec {
            file_index,
            key,
            data_offset,
            byte_len: expert_len,
        })
    }

    pub fn cache_metrics(&self) -> CacheMetrics {
        self.cache.metrics()
    }

    pub fn resident_bytes(&self) -> usize {
        self.cache.resident_bytes()
    }

    fn expert_matrix(
        &self,
        file_index: usize,
        tensor: &TensorInfo,
        expert: usize,
    ) -> Result<(ExpertLease, std::sync::Arc<[u8]>)> {
        let input_len = tensor.dimensions[0] as usize;
        let output_len = tensor.dimensions[1] as usize;
        let row_bytes = tensor.quant_type.byte_len(input_len as u64)? as usize;
        let expert_len = row_bytes
            .checked_mul(output_len)
            .ok_or_else(|| MoefluxError::InvalidFormat("expert byte length overflow".into()))?;
        let layer = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|part| part.parse::<u32>().ok())
            .unwrap_or(0);
        let key = ExpertKey {
            model_fingerprint: self.model_fingerprint.clone(),
            layer,
            expert: expert as u32,
            quant: format!("{:?}:{}", tensor.quant_type, tensor.name),
        };
        for _attempt in 0..400 {
            if self.cache.get(&key).is_some() {
                if let Ok(lease) = self.cache.pin(&key) {
                    if let Some(bytes) = lease.bytes() {
                        return Ok((lease, bytes));
                    }
                }
                continue;
            }
            // If a prefetch worker is already streaming this exact expert, wait for it
            // instead of duplicating disk traffic; bandwidth is the scarce resource.
            let in_flight = {
                let guard = self.inflight.0.lock().expect("inflight mutex poisoned");
                guard.contains(&key)
            };
            if in_flight {
                let guard = self.inflight.0.lock().expect("inflight mutex poisoned");
                let _ = self
                    .inflight
                    .1
                    .wait_timeout(guard, std::time::Duration::from_millis(250))
                    .expect("inflight mutex poisoned");
                continue;
            }
            let mut bytes = vec![0_u8; expert_len];
            let offset =
                tensor
                    .data_offset
                    .checked_add((expert as u64).checked_mul(expert_len as u64).ok_or_else(
                        || MoefluxError::InvalidFormat("expert offset overflow".into()),
                    )?)
                    .ok_or_else(|| MoefluxError::InvalidFormat("expert offset overflow".into()))?;
            self.read_region(file_index, &mut bytes, offset)?;
            self.cache.record_miss_bytes(expert_len as u64);
            self.cache.record_disk_read(expert_len as u64);
            let arc: std::sync::Arc<[u8]> = bytes.into();
            if self.cache.insert(key.clone(), arc).is_ok() {
                if let Ok(lease) = self.cache.pin(&key) {
                    if let Some(bytes) = lease.bytes() {
                        return Ok((lease, bytes));
                    }
                }
                continue;
            }
            if self.cache.contains(&key) {
                continue;
            }
            return Err(MoefluxError::BudgetExceeded(format!(
                "expert {} bytes could not be cached or pinned",
                key.expert
            )));
        }
        Err(MoefluxError::InvalidInput(format!(
            "expert {} cache lease could not be established after retries",
            key.expert
        )))
    }

    /// Read through the O_DIRECT handle when the filesystem supports it,
    /// falling back to cached-page positional reads plus fadvise otherwise.
    fn read_region(&self, file_index: usize, bytes: &mut [u8], offset: u64) -> Result<()> {
        let file = self.files.get(file_index).ok_or_else(|| {
            MoefluxError::InvalidFormat(format!("expert file index {file_index} out of range"))
        })?;
        let direct = self
            .direct_files
            .get(file_index)
            .and_then(|entry| entry.as_deref());
        read_region_impl(direct, file, bytes, offset)
    }

    /// Positional read of one exact expert matrix without touching the RAM cache.
    /// Used by the GPU pinning path so VRAM-resident experts do not duplicate into RAM.
    pub fn read_expert_bytes_uncached(
        &self,
        file_index: usize,
        tensor: &TensorInfo,
        expert: usize,
    ) -> Result<Vec<u8>> {
        let input_len = tensor.dimensions[0] as usize;
        let output_len = tensor.dimensions[1] as usize;
        let row_bytes = tensor.quant_type.byte_len(input_len as u64)? as usize;
        let expert_len = row_bytes
            .checked_mul(output_len)
            .ok_or_else(|| MoefluxError::InvalidFormat("expert byte length overflow".into()))?;
        let offset = tensor
            .data_offset
            .checked_add(
                (expert as u64)
                    .checked_mul(expert_len as u64)
                    .ok_or_else(|| MoefluxError::InvalidFormat("expert offset overflow".into()))?,
            )
            .ok_or_else(|| MoefluxError::InvalidFormat("expert offset overflow".into()))?;
        let file = self.files.get(file_index).ok_or_else(|| {
            MoefluxError::InvalidFormat(format!("expert file index {file_index} out of range"))
        })?;
        let _ = file;
        let mut bytes = vec![0_u8; expert_len];
        self.read_region(file_index, &mut bytes, offset)?;
        self.cache.record_disk_read(expert_len as u64);
        Ok(bytes)
    }

    /// Load one expert matrix into the cache if absent. Used for parallel layer prefetch;
    /// exact bytes of the originally selected expert, never a substitute.
    pub fn prefetch(&self, file_index: usize, tensor: &TensorInfo, expert: usize) -> Result<()> {
        let input_len = tensor.dimensions[0] as usize;
        let output_len = tensor.dimensions[1] as usize;
        let row_bytes = tensor.quant_type.byte_len(input_len as u64)? as usize;
        let expert_len = row_bytes
            .checked_mul(output_len)
            .ok_or_else(|| MoefluxError::InvalidFormat("expert byte length overflow".into()))?;
        let layer = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|part| part.parse::<u32>().ok())
            .unwrap_or(0);
        let key = ExpertKey {
            model_fingerprint: self.model_fingerprint.clone(),
            layer,
            expert: expert as u32,
            quant: format!("{:?}:{}", tensor.quant_type, tensor.name),
        };
        if self.cache.contains(&key) {
            return Ok(());
        }
        let mut bytes = vec![0_u8; expert_len];
        let offset = tensor
            .data_offset
            .checked_add(
                (expert as u64)
                    .checked_mul(expert_len as u64)
                    .ok_or_else(|| MoefluxError::InvalidFormat("expert offset overflow".into()))?,
            )
            .ok_or_else(|| MoefluxError::InvalidFormat("expert offset overflow".into()))?;
        let file = self.files.get(file_index).ok_or_else(|| {
            MoefluxError::InvalidFormat(format!("expert file index {file_index} out of range"))
        })?;
        let _ = file;
        self.read_region(file_index, &mut bytes, offset)?;
        self.cache.record_disk_read(expert_len as u64);
        self.cache.insert(key, bytes.into())
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, bytes: &mut [u8], offset: u64) -> Result<()> {
    file.read_exact_at(bytes, offset)?;
    Ok(())
}

/// 4096-aligned heap buffer for O_DIRECT reads.
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Result<Self> {
        let layout = std::alloc::Layout::from_size_align(len.max(1), 4096)
            .map_err(|_| MoefluxError::InvalidInput("aligned layout invalid".into()))?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(MoefluxError::Backend("aligned allocation failed".into()));
        }
        Ok(Self { ptr, len })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if let Ok(layout) = std::alloc::Layout::from_size_align(self.len.max(1), 4096) {
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

unsafe impl Send for AlignedBuf {}

/// Positional read bypassing the kernel page cache entirely (O_DIRECT).
/// Expert spans are not 4096-aligned, so the read covers the aligned enclosing
/// range and the wanted bytes are copied out. This is the honest memory-cap
/// mechanism: no expert byte persists as hidden page-cache memory.
#[cfg(unix)]
fn read_exact_at_direct(file: &File, bytes: &mut [u8], offset: u64) -> Result<()> {
    let align = 4096_u64;
    let start = offset / align * align;
    let head_skip = (offset - start) as usize;
    let total = head_skip + bytes.len();
    let total_aligned = total.div_ceil(align as usize) * align as usize;
    let mut scratch = AlignedBuf::new(total_aligned)?;
    let mut filled = 0_usize;
    while filled < total_aligned {
        let done = unsafe {
            libc::pread(
                std::os::unix::io::AsRawFd::as_raw_fd(file),
                scratch.as_mut_slice()[filled..].as_mut_ptr() as *mut libc::c_void,
                total_aligned - filled,
                (start + filled as u64) as libc::off64_t,
            )
        };
        if done < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        if done == 0 {
            break;
        }
        filled += done as usize;
    }
    let available = filled.saturating_sub(head_skip);
    if available < bytes.len() {
        return Err(MoefluxError::InvalidFormat(format!(
            "direct read short: got {available} of {} at offset {offset}",
            bytes.len()
        )));
    }
    bytes.copy_from_slice(&scratch.as_slice()[head_skip..head_skip + bytes.len()]);
    Ok(())
}

/// Direct-first read usable without a store reference (prefetch workers).
fn read_region_impl(
    direct: Option<&File>,
    fallback: &File,
    bytes: &mut [u8],
    offset: u64,
) -> Result<()> {
    #[cfg(unix)]
    if let Some(direct) = direct {
        return read_exact_at_direct(direct, bytes, offset);
    }
    let _ = direct;
    read_exact_at(fallback, bytes, offset)?;
    fadvise_dontneed(fallback, offset, bytes.len());
    Ok(())
}

#[cfg(unix)]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .ok()
}

#[cfg(not(unix))]
fn open_direct(_path: &Path) -> Option<File> {
    None
}

/// Drop the just-read file range from page cache. Streaming memory accounting only
/// stays honest if expert bytes do not also persist as hidden page-cache memory;
/// the bounded expert cache is the intended residency. Best-effort hint: errors
/// are ignored because correctness never depends on it.
#[cfg(unix)]
fn fadvise_dontneed(file: &File, offset: u64, len: usize) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off64_t,
            len as libc::off64_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(not(unix))]
fn fadvise_dontneed(_file: &File, _offset: u64, _len: usize) {}

#[cfg(not(unix))]
fn read_exact_at(file: &File, bytes: &mut [u8], offset: u64) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut clone = file.try_clone()?;
    clone.seek(SeekFrom::Start(offset))?;
    clone.read_exact(bytes)?;
    Ok(())
}

pub struct GptOssSession {
    pub position: usize,
    /// Ring slots per layer: sliding-window layers only need `sliding_window` positions.
    layer_slots: Vec<usize>,
    pub record_routing: bool,
    /// Flattened per-layer selected expert ids, in execution order (layer-major within each token).
    pub routing_log: Vec<Vec<usize>>,
    /// Previous completed token's per-layer routing, always maintained for prefetch prediction.
    pub previous_routing: Vec<Vec<usize>>,
    current_routing: Vec<Vec<usize>>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

impl GptOssSession {
    pub fn new(config: &GptOssConfig, max_positions: usize) -> Self {
        let width = config.attention_kv_heads * config.attention_key_length;
        let layer_slots = (0..config.block_count)
            .map(|layer| {
                if config.head_is_sliding_window(layer) {
                    max_positions.min(config.sliding_window)
                } else {
                    max_positions
                }
            })
            .collect::<Vec<_>>();
        let k_cache = layer_slots
            .iter()
            .map(|slots| vec![0.0; slots * width])
            .collect();
        let v_cache = layer_slots
            .iter()
            .map(|slots| vec![0.0; slots * width])
            .collect();
        Self {
            position: 0,
            layer_slots,
            record_routing: false,
            routing_log: Vec::new(),
            previous_routing: Vec::new(),
            current_routing: Vec::new(),
            k_cache,
            v_cache,
        }
    }
}

impl GptOssModel {
    pub fn open(paths: &[impl AsRef<Path>]) -> Result<Self> {
        let shards = GgufShardSet::open(paths)?;
        let config = GptOssConfig::from_gguf(&shards.files()[0])?;
        let rope = YarnRope::gpt_oss(
            config.attention_key_length,
            config.rope_original_context_length,
            config.rope_frequency_base,
            config.rope_scaling_factor,
        );
        let model = Self {
            shards,
            config,
            rope,
            expert_backend: ExpertBackend::Mmap,
            #[cfg(feature = "gpu")]
            gpu_head: std::sync::Mutex::new(None),
            #[cfg(feature = "gpu")]
            gpu_experts: std::sync::Mutex::new(None),
        };
        model.validate_required_tensors()?;
        Ok(model)
    }

    pub fn open_streaming_experts(
        paths: &[impl AsRef<Path>],
        cache_capacity_bytes: usize,
    ) -> Result<Self> {
        let pathbufs = paths
            .iter()
            .map(|path| path.as_ref().to_path_buf())
            .collect::<Vec<_>>();
        let shards = GgufShardSet::open(&pathbufs)?;
        let config = GptOssConfig::from_gguf(&shards.files()[0])?;
        let rope = YarnRope::gpt_oss(
            config.attention_key_length,
            config.rope_original_context_length,
            config.rope_frequency_base,
            config.rope_scaling_factor,
        );
        let streaming = StreamingExpertStore::open(&pathbufs, cache_capacity_bytes)?;
        let model = Self {
            shards,
            config,
            rope,
            expert_backend: ExpertBackend::Streaming(streaming),
            #[cfg(feature = "gpu")]
            gpu_head: std::sync::Mutex::new(None),
            #[cfg(feature = "gpu")]
            gpu_experts: std::sync::Mutex::new(None),
        };
        model.validate_required_tensors()?;
        Ok(model)
    }

    /// Upload the dense output head to a persistent GPU buffer. Exactness note: the same
    /// original quantized weights execute; only the arithmetic unit and summation order change,
    /// within the kernel-ordering noise already characterized against llama.cpp.
    #[cfg(feature = "gpu")]
    pub fn enable_gpu_output_head(&self) -> Result<()> {
        let ctx = moeflux_vulkan::compute::VulkanContext::create()?;
        let (file, tensor) = self.tensor_entry("output.weight")?;
        let rows = tensor.dimensions[1] as usize;
        let input_len = tensor.dimensions[0] as usize;
        let quant = match tensor.quant_type {
            QuantType::Q8_0 => moeflux_vulkan::compute::QuantKind::Q8_0,
            QuantType::Mxfp4 => moeflux_vulkan::compute::QuantKind::Mxfp4,
            other => {
                return Err(MoefluxError::Unsupported(format!(
                    "gpu output head does not support {other} yet"
                )))
            }
        };
        let bytes = file.tensor_bytes(tensor)?;
        let matvec =
            moeflux_vulkan::compute::PersistentMatvec::upload(&ctx, quant, bytes, rows, input_len)?;
        let mut slot = self
            .gpu_head
            .lock()
            .map_err(|_| MoefluxError::Backend("gpu head mutex poisoned".into()))?;
        *slot = Some(GpuOutputHead { ctx, matvec });
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub fn has_gpu_output_head(&self) -> bool {
        self.gpu_head
            .lock()
            .map(|slot| slot.is_some())
            .unwrap_or(false)
    }

    /// Pin hot experts in device-local VRAM, in the order given, until the byte
    /// budget is exhausted. Only residency changes: exact original quantized weights
    /// execute either way. Returns (pinned_count, vram_bytes).
    #[cfg(feature = "gpu")]
    pub fn enable_gpu_experts(
        &self,
        slots: &[(usize, usize)],
        vram_budget_bytes: u64,
    ) -> Result<(usize, u64)> {
        let ExpertBackend::Streaming(store) = &self.expert_backend else {
            return Err(MoefluxError::Unsupported(
                "gpu expert pinning requires the streaming expert backend".into(),
            ));
        };
        let ctx = moeflux_vulkan::compute::VulkanContext::create()?;
        let mut experts = std::collections::HashMap::new();
        let mut vram_bytes = 0_u64;
        let mut pinned = 0_usize;
        for &(layer, expert) in slots {
            let prefix = format!("blk.{layer}");
            let read_one = |suffix: &str| -> Result<(Vec<u8>, QuantType, u64, u64)> {
                let (file_index, _, tensor) =
                    self.tensor_entry_indexed(&format!("{prefix}.{suffix}"))?;
                let bytes = store.read_expert_bytes_uncached(file_index, tensor, expert)?;
                Ok((
                    bytes,
                    tensor.quant_type,
                    tensor.dimensions[0],
                    tensor.dimensions[1],
                ))
            };
            let (gate_bytes, gate_quant, gate_in, gate_out) = read_one("ffn_gate_exps.weight")?;
            let (up_bytes, up_quant, _, _) = read_one("ffn_up_exps.weight")?;
            let (down_bytes, down_quant, down_in, down_out) = read_one("ffn_down_exps.weight")?;
            let quant_of = |quant: QuantType| -> Result<moeflux_vulkan::compute::QuantKind> {
                match quant {
                    QuantType::Mxfp4 => Ok(moeflux_vulkan::compute::QuantKind::Mxfp4),
                    QuantType::Q8_0 => Ok(moeflux_vulkan::compute::QuantKind::Q8_0),
                    other => Err(MoefluxError::Unsupported(format!(
                        "gpu expert pinning does not support {other} yet"
                    ))),
                }
            };
            if up_quant != gate_quant {
                return Err(MoefluxError::Unsupported(
                    "mixed gate/up quantization unsupported".into(),
                ));
            }
            let triple = moeflux_vulkan::compute::ExpertGpuTriple::upload(
                &ctx,
                &moeflux_vulkan::compute::ExpertGpuTripleSpec {
                    quant_gate_up: quant_of(gate_quant)?,
                    quant_down: quant_of(down_quant)?,
                    gate_weights: &gate_bytes,
                    up_weights: &up_bytes,
                    down_weights: &down_bytes,
                    ffn_len: gate_out as usize,
                    embedding_len: gate_in as usize,
                },
            )?;
            let triple_bytes = triple.vram_bytes();
            if vram_bytes + triple_bytes > vram_budget_bytes {
                triple.destroy(&ctx);
                break;
            }
            debug_assert_eq!(down_in as usize, gate_out as usize);
            debug_assert_eq!(down_out as usize, gate_in as usize);
            vram_bytes += triple_bytes;
            experts.insert((layer, expert), triple);
            pinned += 1;
        }
        let tier = GpuExpertTier {
            ctx,
            experts,
            vram_bytes,
        };
        let mut slot = self
            .gpu_experts
            .lock()
            .map_err(|_| MoefluxError::Backend("gpu experts mutex poisoned".into()))?;
        *slot = Some(tier);
        Ok((pinned, vram_bytes))
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_expert_tier_bytes(&self) -> u64 {
        self.gpu_experts
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|tier| tier.vram_bytes))
            .unwrap_or(0)
    }

    /// Execute one expert MLP through the VRAM-resident tier if this expert is pinned.
    /// Returns None when the expert is not pinned (caller falls back to CPU streaming).
    #[cfg(feature = "gpu")]
    fn gpu_expert_forward(
        &self,
        layer: usize,
        expert: usize,
        input: &[f32],
        gate_bias: &[f32],
        up_bias: &[f32],
    ) -> Result<Option<Vec<f32>>> {
        let mut slot = self
            .gpu_experts
            .lock()
            .map_err(|_| MoefluxError::Backend("gpu experts mutex poisoned".into()))?;
        let Some(tier) = slot.as_mut() else {
            return Ok(None);
        };
        let Some(triple) = tier.experts.get(&(layer, expert)) else {
            return Ok(None);
        };
        let cfg = &self.config;
        let (gate, up) = triple.run_gate_up(&tier.ctx, input)?;
        let mut hidden = vec![0.0_f32; cfg.feed_forward_length];
        for i in 0..cfg.feed_forward_length {
            hidden[i] = swiglu_oai(gate[i] + gate_bias[i], up[i] + up_bias[i], 1.702, 7.0);
        }
        triple.run_down(&tier.ctx, &hidden).map(Some)
    }

    #[cfg(not(feature = "gpu"))]
    fn gpu_expert_forward(
        &self,
        _layer: usize,
        _expert: usize,
        _input: &[f32],
        _gate_bias: &[f32],
        _up_bias: &[f32],
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    pub fn expert_cache_metrics(&self) -> Option<CacheMetrics> {
        match &self.expert_backend {
            ExpertBackend::Mmap => None,
            ExpertBackend::Streaming(store) => Some(store.cache_metrics()),
        }
    }

    pub fn expert_cache_resident_bytes(&self) -> Option<usize> {
        match &self.expert_backend {
            ExpertBackend::Mmap => None,
            ExpertBackend::Streaming(store) => Some(store.resident_bytes()),
        }
    }

    /// Issue asynchronous exact-expert prefetch hints for one layer from predicted
    /// (previous-token) routing. Never affects which experts execute.
    pub fn hint_layer_experts(&self, layer: usize, experts: &[usize]) {
        let ExpertBackend::Streaming(store) = &self.expert_backend else {
            return;
        };
        let prefix = format!("blk.{layer}");
        for suffix in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            if let Ok((file_index, _, tensor)) =
                self.tensor_entry_indexed(&format!("{prefix}.{suffix}"))
            {
                for &expert in experts {
                    if let Ok(spec) = store.build_spec(file_index, tensor, expert) {
                        store.hint_prefetch(spec);
                    }
                }
            }
        }
    }

    /// Prefetch all gate/up/down matrices of the given experts for one layer in parallel.
    /// Exact selected experts only; a no-op for the mmap backend.
    pub fn prefetch_experts(&self, layer: usize, experts: &[usize]) {
        let ExpertBackend::Streaming(store) = &self.expert_backend else {
            return;
        };
        let prefix = format!("blk.{layer}");
        let mut jobs = Vec::new();
        for suffix in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            if let Ok((file_index, _, tensor)) =
                self.tensor_entry_indexed(&format!("{prefix}.{suffix}"))
            {
                for &expert in experts {
                    jobs.push((file_index, tensor, expert));
                }
            }
        }
        jobs.into_par_iter()
            .for_each(|(file_index, tensor, expert)| {
                let _ = store.prefetch(file_index, tensor, expert);
            });
    }

    fn validate_required_tensors(&self) -> Result<()> {
        for name in ["token_embd.weight", "output_norm.weight", "output.weight"] {
            self.tensor_entry(name)?;
        }
        for layer in 0..self.config.block_count {
            for suffix in [
                "attn_norm.weight",
                "attn_q.weight",
                "attn_q.bias",
                "attn_k.weight",
                "attn_k.bias",
                "attn_v.weight",
                "attn_v.bias",
                "attn_sinks.weight",
                "attn_output.weight",
                "attn_output.bias",
                "post_attention_norm.weight",
                "ffn_gate_inp.weight",
                "ffn_gate_inp.bias",
                "ffn_gate_exps.weight",
                "ffn_gate_exps.bias",
                "ffn_up_exps.weight",
                "ffn_up_exps.bias",
                "ffn_down_exps.weight",
                "ffn_down_exps.bias",
            ] {
                self.tensor_entry(&format!("blk.{layer}.{suffix}"))?;
            }
        }
        Ok(())
    }

    fn tensor_entry(&self, name: &str) -> Result<(&GgufFile, &TensorInfo)> {
        let (_, file, tensor) = self.tensor_entry_indexed(name)?;
        Ok((file, tensor))
    }

    fn tensor_entry_indexed(&self, name: &str) -> Result<(usize, &GgufFile, &TensorInfo)> {
        let (index, tensor) = self
            .shards
            .find_tensor(name)
            .ok_or_else(|| MoefluxError::InvalidFormat(format!("missing tensor {name}")))?;
        Ok((index, &self.shards.files()[index], tensor))
    }

    pub fn tensor_dimensions(&self, name: &str) -> Result<Vec<u64>> {
        Ok(self.tensor_entry(name)?.1.dimensions.clone())
    }

    fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let (file, tensor) = self.tensor_entry("token_embd.weight")?;
        let row = usize::try_from(token)
            .map_err(|_| MoefluxError::InvalidInput("token overflow".into()))?;
        dequant_row(file, tensor, row, tensor.dimensions[0] as usize)
    }

    fn matvec(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        let (file, tensor) = self.tensor_entry(name)?;
        matvec(file, tensor, input)
    }

    fn expert_matvec(&self, name: &str, expert: usize, input: &[f32]) -> Result<Vec<f32>> {
        let (file_index, file, tensor) = self.tensor_entry_indexed(name)?;
        match &self.expert_backend {
            ExpertBackend::Mmap => expert_matvec(file, tensor, expert, input),
            ExpertBackend::Streaming(store) => {
                let fetch_start = std::time::Instant::now();
                let (lease, bytes) = store.expert_matrix(file_index, tensor, expert)?;
                profile_add(&PROFILE_MOE_FETCH_NANOS, fetch_start);
                let output = expert_matvec_packed(tensor, &bytes, input);
                drop(lease);
                output
            }
        }
    }

    fn vector_row(&self, name: &str, row: usize) -> Result<Vec<f32>> {
        let (file, tensor) = self.tensor_entry(name)?;
        dequant_row(file, tensor, row, tensor.dimensions[0] as usize)
    }

    fn rms_norm(&self, input: &[f32], name: &str) -> Result<Vec<f32>> {
        let weights = self.vector_row(name, 0)?;
        Ok(rms_norm(input, &weights, self.config.norm_eps))
    }

    pub fn new_session(&self, max_positions: usize) -> GptOssSession {
        GptOssSession::new(&self.config, max_positions)
    }

    /// Execute one token at the session's next position and return output logits.
    /// This is a correctness-first scalar/AVX2 CPU vertical slice, not an optimized engine.
    pub fn forward_next(&self, session: &mut GptOssSession, token: u32) -> Result<Vec<f32>> {
        forward_token(self, session, token)
    }

    pub fn forward_prefill(&self, session: &mut GptOssSession, tokens: &[u32]) -> Result<Vec<f32>> {
        forward_batch_prefill(self, session, tokens)
    }
}

/// Batched MoE for prefill: groups positions per expert so each expert matrix is
/// dequantized/read once for all positions routed to it. Exact mode: identical experts,
/// weights and routing as the sequential path; only arithmetic batching order changes.
type BatchedMoeOutput = (Vec<Vec<f32>>, Vec<Vec<usize>>);

fn moe_batched(model: &GptOssModel, layer: usize, inputs: &[Vec<f32>]) -> Result<BatchedMoeOutput> {
    let cfg = &model.config;
    let prefix = format!("blk.{layer}");
    let n = inputs.len();

    let mut selected_per_pos = Vec::with_capacity(n);
    let mut weights_per_pos = Vec::with_capacity(n);
    for input in inputs {
        let mut router = model.matvec(&format!("{prefix}.ffn_gate_inp.weight"), input)?;
        add_bias(
            &mut router,
            &model.vector_row(&format!("{prefix}.ffn_gate_inp.bias"), 0)?,
        )?;
        validate_width(&router, cfg.expert_count, "router")?;
        let mut ranked = router.iter().copied().enumerate().collect::<Vec<_>>();
        ranked.sort_by(|(ia, a), (ib, b)| {
            b.partial_cmp(a)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| ia.cmp(ib))
        });
        let topk = {
            let override_k = EXPERIMENTAL_TOPK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
            if override_k > 0 && override_k < cfg.expert_used_count {
                override_k
            } else {
                cfg.expert_used_count
            }
        };
        let selected = ranked[..topk].to_vec();
        let max_logit = selected
            .iter()
            .map(|(_, value)| *value)
            .fold(f32::NEG_INFINITY, f32::max);
        let denominator = selected
            .iter()
            .map(|(_, value)| (*value - max_logit).exp())
            .sum::<f32>();
        let weights = selected
            .iter()
            .map(|(_, logit)| (logit - max_logit).exp() / denominator)
            .collect::<Vec<_>>();
        selected_per_pos.push(
            selected
                .iter()
                .map(|(expert, _)| *expert)
                .collect::<Vec<_>>(),
        );
        weights_per_pos.push(weights);
    }

    // Group positions per expert, preserving per-position routing weights.
    let mut groups: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
        std::collections::BTreeMap::new();
    for (pos_index, experts) in selected_per_pos.iter().enumerate() {
        for (slot, expert) in experts.iter().enumerate() {
            groups
                .entry(*expert)
                .or_default()
                .push((pos_index, weights_per_pos[pos_index][slot]));
        }
    }
    let all_experts = groups.keys().copied().collect::<Vec<_>>();
    model.prefetch_experts(layer, &all_experts);

    let mut outputs = vec![vec![0.0_f32; cfg.embedding_length]; n];
    let streaming = match &model.expert_backend {
        ExpertBackend::Streaming(store) => Some(store),
        ExpertBackend::Mmap => None,
    };

    for (expert, members) in groups {
        let member_inputs = members
            .iter()
            .map(|(pos_index, _)| inputs[*pos_index].as_slice())
            .collect::<Vec<_>>();
        let gate_name = format!("{prefix}.ffn_gate_exps.weight");
        let up_name = format!("{prefix}.ffn_up_exps.weight");
        let down_name = format!("{prefix}.ffn_down_exps.weight");
        let gate_bias = model.vector_row(&format!("{prefix}.ffn_gate_exps.bias"), expert)?;
        let up_bias = model.vector_row(&format!("{prefix}.ffn_up_exps.bias"), expert)?;
        let down_bias = model.vector_row(&format!("{prefix}.ffn_down_exps.bias"), expert)?;

        let compute_multi = |name: &str, input_refs: &[&[f32]]| -> Result<Vec<Vec<f32>>> {
            let (file_index, file, tensor) = model.tensor_entry_indexed(name)?;
            match streaming {
                Some(store) => {
                    let (lease, bytes) = store.expert_matrix(file_index, tensor, expert)?;
                    let out = expert_matvec_packed_multi(tensor, &bytes, input_refs);
                    drop(lease);
                    out
                }
                None => {
                    validate_expert_tensor(tensor, expert, input_refs[0].len())?;
                    let input_len = tensor.dimensions[0] as usize;
                    let outputs_len = tensor.dimensions[1] as usize;
                    let row_bytes = tensor.quant_type.byte_len(input_len as u64)? as usize;
                    let expert_len = row_bytes * outputs_len;
                    let start = expert * expert_len;
                    let all_bytes = file.tensor_bytes(tensor)?;
                    let bytes = all_bytes.get(start..start + expert_len).ok_or_else(|| {
                        MoefluxError::InvalidFormat(format!(
                            "{} expert range out of bounds",
                            tensor.name
                        ))
                    })?;
                    expert_matvec_packed_multi(tensor, bytes, input_refs)
                }
            }
        };

        let gates = compute_multi(&gate_name, &member_inputs)?;
        let ups = compute_multi(&up_name, &member_inputs)?;

        let mut hidden_inputs = Vec::with_capacity(members.len());
        for member in 0..members.len() {
            let mut hidden = vec![0.0; cfg.feed_forward_length];
            for i in 0..cfg.feed_forward_length {
                hidden[i] = swiglu_oai(
                    gates[member][i] + gate_bias[i],
                    ups[member][i] + up_bias[i],
                    1.702,
                    7.0,
                );
            }
            hidden_inputs.push(hidden);
        }
        let hidden_refs = hidden_inputs
            .iter()
            .map(|hidden| hidden.as_slice())
            .collect::<Vec<_>>();
        let downs = compute_multi(&down_name, &hidden_refs)?;

        for (member, (pos_index, routing_weight)) in members.iter().enumerate() {
            for (dst, value) in outputs[*pos_index]
                .iter_mut()
                .zip(downs[member].iter().zip(down_bias.iter()))
            {
                *dst += routing_weight * (value.0 + value.1);
            }
        }
    }
    Ok((outputs, selected_per_pos))
}

/// Coarse wall-clock phase profiler for critical-path analysis (P6.1).
/// Nanosecond accumulators, reset per run by the CLI. Approximate: the parallel
/// prefetch inside moe overlaps disk and compute by design, so moe_fetch counts
/// blocking time in the expert-weight access path only.
/// EXPERIMENTAL approximate-mode override: limit active experts per token below the
/// model's native top-k. NEVER exact mode — outputs must be labeled experimental and
/// quality-compared against the exact baseline. 0 = disabled (exact).
pub static EXPERIMENTAL_TOPK_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub static PROFILE_ATTENTION_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_MOE_FETCH_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_MOE_TOTAL_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_HEAD_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_PREFETCH_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub fn profile_reset() {
    for counter in [
        &PROFILE_ATTENTION_NANOS,
        &PROFILE_MOE_FETCH_NANOS,
        &PROFILE_MOE_TOTAL_NANOS,
        &PROFILE_HEAD_NANOS,
        &PROFILE_PREFETCH_NANOS,
    ] {
        counter.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn profile_snapshot() -> [u64; 5] {
    [
        PROFILE_ATTENTION_NANOS.load(std::sync::atomic::Ordering::Relaxed),
        PROFILE_MOE_FETCH_NANOS.load(std::sync::atomic::Ordering::Relaxed),
        PROFILE_MOE_TOTAL_NANOS.load(std::sync::atomic::Ordering::Relaxed),
        PROFILE_HEAD_NANOS.load(std::sync::atomic::Ordering::Relaxed),
        PROFILE_PREFETCH_NANOS.load(std::sync::atomic::Ordering::Relaxed),
    ]
}

fn profile_add(counter: &std::sync::atomic::AtomicU64, start: std::time::Instant) {
    counter.fetch_add(
        start.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub fn forward_token(
    model: &GptOssModel,
    session: &mut GptOssSession,
    token: u32,
) -> Result<Vec<f32>> {
    let cfg = &model.config;
    if token as usize >= cfg.vocab_size {
        return Err(MoefluxError::InvalidInput(format!(
            "token {token} outside vocabulary {}",
            cfg.vocab_size
        )));
    }
    let pos = session.position;
    if pos >= cfg.context_length {
        return Err(MoefluxError::InvalidInput(format!(
            "position {pos} outside context {}",
            cfg.context_length
        )));
    }
    let mut x = model.embedding(token)?;
    if x.len() != cfg.embedding_length {
        return Err(MoefluxError::InvalidFormat(format!(
            "embedding width {} does not match config {}",
            x.len(),
            cfg.embedding_length
        )));
    }

    for layer in 0..cfg.block_count {
        let prefix = format!("blk.{layer}");
        let residual = x.clone();
        let attn_input = model.rms_norm(&x, &format!("{prefix}.attn_norm.weight"))?;

        let mut q = model.matvec(&format!("{prefix}.attn_q.weight"), &attn_input)?;
        add_bias(
            &mut q,
            &model.vector_row(&format!("{prefix}.attn_q.bias"), 0)?,
        )?;
        let mut k = model.matvec(&format!("{prefix}.attn_k.weight"), &attn_input)?;
        add_bias(
            &mut k,
            &model.vector_row(&format!("{prefix}.attn_k.bias"), 0)?,
        )?;
        let mut v = model.matvec(&format!("{prefix}.attn_v.weight"), &attn_input)?;
        add_bias(
            &mut v,
            &model.vector_row(&format!("{prefix}.attn_v.bias"), 0)?,
        )?;

        validate_width(&q, cfg.q_width(), "q")?;
        validate_width(&k, cfg.kv_width(), "k")?;
        validate_width(&v, cfg.kv_width(), "v")?;

        rotate_heads(
            &model.rope,
            &mut q,
            pos,
            cfg.attention_heads,
            cfg.attention_key_length,
        );
        rotate_heads(
            &model.rope,
            &mut k,
            pos,
            cfg.attention_kv_heads,
            cfg.attention_key_length,
        );

        write_kv(session, layer, pos, cfg, &k, &v);
        let attn_phase_start = std::time::Instant::now();
        let sinks = model.vector_row(&format!("{prefix}.attn_sinks.weight"), 0)?;
        let attn_out = attention(model, session, layer, pos, &q, &sinks)?;
        let projected = model.matvec(&format!("{prefix}.attn_output.weight"), &attn_out)?;
        let mut projected = projected;
        add_bias(
            &mut projected,
            &model.vector_row(&format!("{prefix}.attn_output.bias"), 0)?,
        )?;
        for (dst, (a, b)) in x.iter_mut().zip(residual.iter().zip(projected.iter())) {
            *dst = a + b;
        }

        profile_add(&PROFILE_ATTENTION_NANOS, attn_phase_start);
        let residual = x.clone();
        let ffn_input = model.rms_norm(&x, &format!("{prefix}.post_attention_norm.weight"))?;
        let moe_start = std::time::Instant::now();
        let (moe_out, experts) = moe(model, layer, &ffn_input)?;
        profile_add(&PROFILE_MOE_TOTAL_NANOS, moe_start);
        let next_layer = layer + 1;
        if next_layer < cfg.block_count {
            if let Some(predicted) = session.previous_routing.get(next_layer) {
                model.hint_layer_experts(next_layer, predicted);
            }
        }
        if session.record_routing {
            session.routing_log.push(experts.clone());
        }
        if session.current_routing.len() == layer {
            session.current_routing.push(experts);
        }
        for (dst, (a, b)) in x.iter_mut().zip(residual.iter().zip(moe_out.iter())) {
            *dst = a + b;
        }
    }

    let final_norm = model.rms_norm(&x, "output_norm.weight")?;
    let head_start = std::time::Instant::now();
    #[cfg(feature = "gpu")]
    let logits = {
        let gpu_result = model.gpu_head.lock().ok().and_then(|slot| {
            slot.as_ref()
                .map(|head| head.matvec.run(&head.ctx, &final_norm))
        });
        match gpu_result {
            Some(Ok(logits)) => logits,
            Some(Err(error)) => return Err(error),
            None => model.matvec("output.weight", &final_norm)?,
        }
    };
    #[cfg(not(feature = "gpu"))]
    let logits = model.matvec("output.weight", &final_norm)?;
    profile_add(&PROFILE_HEAD_NANOS, head_start);
    std::mem::swap(&mut session.previous_routing, &mut session.current_routing);
    session.current_routing.clear();
    session.position += 1;
    Ok(logits)
}

/// Batched prefill: execute a slice of prompt tokens with position-parallel MoE
/// batching. Produces the logits of the final token and advances the session by
/// `tokens.len()` positions. Attention remains exact per-position causal; MoE uses
/// the same experts/weights with dequant-amortized batched arithmetic.
type QkvProjection = (usize, Vec<f32>, Vec<f32>, Vec<f32>);

pub fn forward_batch_prefill(
    model: &GptOssModel,
    session: &mut GptOssSession,
    tokens: &[u32],
) -> Result<Vec<f32>> {
    let cfg = &model.config;
    if tokens.is_empty() {
        return Err(MoefluxError::InvalidInput("empty prefill batch".into()));
    }
    if tokens.len() == 1 {
        return forward_token(model, session, tokens[0]);
    }
    let base = session.position;
    let n = tokens.len();
    let mut xs = Vec::with_capacity(n);
    for &token in tokens {
        if token as usize >= cfg.vocab_size {
            return Err(MoefluxError::InvalidInput(format!(
                "token {token} outside vocabulary {}",
                cfg.vocab_size
            )));
        }
        xs.push(model.embedding(token)?);
    }
    let mut token_routing: Vec<Vec<Vec<usize>>> = vec![Vec::new(); n];

    for layer in 0..cfg.block_count {
        let prefix = format!("blk.{layer}");
        // Attention phase: positions are independent given KV causality.
        let mut attn_inputs = Vec::with_capacity(n);
        for x in xs.iter() {
            attn_inputs.push(model.rms_norm(x, &format!("{prefix}.attn_norm.weight"))?);
        }
        // Position-parallel attention: q/k/v projections are independent per position.
        // KV writes then happen in order (cheap memcpy), and attention itself runs in
        // parallel — causality is preserved because every write precedes every read,
        // exactly as in the sequential path; per-position arithmetic is unchanged.
        let projected_inputs = (0..n)
            .into_par_iter()
            .map(|i| -> Result<QkvProjection> {
                let pos = base + i;
                let attn_input = &attn_inputs[i];
                let mut q = model.matvec(&format!("{prefix}.attn_q.weight"), attn_input)?;
                add_bias(
                    &mut q,
                    &model.vector_row(&format!("{prefix}.attn_q.bias"), 0)?,
                )?;
                let mut k = model.matvec(&format!("{prefix}.attn_k.weight"), attn_input)?;
                add_bias(
                    &mut k,
                    &model.vector_row(&format!("{prefix}.attn_k.bias"), 0)?,
                )?;
                let mut v = model.matvec(&format!("{prefix}.attn_v.weight"), attn_input)?;
                add_bias(
                    &mut v,
                    &model.vector_row(&format!("{prefix}.attn_v.bias"), 0)?,
                )?;
                rotate_heads(
                    &model.rope,
                    &mut q,
                    pos,
                    cfg.attention_heads,
                    cfg.attention_key_length,
                );
                rotate_heads(
                    &model.rope,
                    &mut k,
                    pos,
                    cfg.attention_kv_heads,
                    cfg.attention_key_length,
                );
                Ok((i, q, k, v))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut qs = vec![Vec::new(); n];
        for (i, q, k, v) in projected_inputs {
            let pos = base + i;
            write_kv(session, layer, pos, cfg, &k, &v);
            qs[i] = q;
        }
        let sinks = model.vector_row(&format!("{prefix}.attn_sinks.weight"), 0)?;
        let attn_outputs = (0..n)
            .into_par_iter()
            .map(|i| -> Result<Vec<f32>> {
                let pos = base + i;
                let attn_out = attention(model, session, layer, pos, &qs[i], &sinks)?;
                let mut projected =
                    model.matvec(&format!("{prefix}.attn_output.weight"), &attn_out)?;
                add_bias(
                    &mut projected,
                    &model.vector_row(&format!("{prefix}.attn_output.bias"), 0)?,
                )?;
                Ok(projected)
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, x) in xs.iter_mut().enumerate() {
            let residual = x.clone();
            for (dst, (a, b)) in x
                .iter_mut()
                .zip(residual.iter().zip(attn_outputs[i].iter()))
            {
                *dst = a + b;
            }
        }

        // MoE phase: batched across positions.
        let mut ffn_inputs = Vec::with_capacity(n);
        for x in xs.iter() {
            ffn_inputs.push(model.rms_norm(x, &format!("{prefix}.post_attention_norm.weight"))?);
        }
        let residuals = xs.clone();
        let (moe_outs, selected) = moe_batched(model, layer, &ffn_inputs)?;
        for (i, x) in xs.iter_mut().enumerate() {
            for (dst, (a, b)) in x
                .iter_mut()
                .zip(residuals[i].iter().zip(moe_outs[i].iter()))
            {
                *dst = a + b;
            }
            token_routing[i].push(selected[i].clone());
        }
    }

    // Record routing in the same token-major order as the sequential path.
    for experts_by_layer in &token_routing {
        if session.record_routing {
            session.routing_log.extend(experts_by_layer.iter().cloned());
        }
        session.previous_routing = experts_by_layer.clone();
    }

    let final_norm = model.rms_norm(xs.last().expect("nonempty batch"), "output_norm.weight")?;
    #[cfg(feature = "gpu")]
    let logits = {
        let gpu_result = model.gpu_head.lock().ok().and_then(|slot| {
            slot.as_ref()
                .map(|head| head.matvec.run(&head.ctx, &final_norm))
        });
        match gpu_result {
            Some(Ok(logits)) => logits,
            Some(Err(error)) => return Err(error),
            None => model.matvec("output.weight", &final_norm)?,
        }
    };
    #[cfg(not(feature = "gpu"))]
    let logits = model.matvec("output.weight", &final_norm)?;
    session.position += n;
    Ok(logits)
}

fn validate_width(values: &[f32], expected: usize, name: &str) -> Result<()> {
    if values.len() != expected {
        return Err(MoefluxError::InvalidFormat(format!(
            "{name} width {} does not match {expected}",
            values.len()
        )));
    }
    Ok(())
}

fn write_kv(
    session: &mut GptOssSession,
    layer: usize,
    pos: usize,
    cfg: &GptOssConfig,
    k: &[f32],
    v: &[f32],
) {
    let width = cfg.kv_width();
    let slots = session.layer_slots[layer];
    let dst = (pos % slots) * width;
    session.k_cache[layer][dst..dst + width].copy_from_slice(k);
    session.v_cache[layer][dst..dst + width].copy_from_slice(v);
}

fn attention(
    model: &GptOssModel,
    session: &GptOssSession,
    layer: usize,
    pos: usize,
    q: &[f32],
    sinks: &[f32],
) -> Result<Vec<f32>> {
    let cfg = &model.config;
    let head_dim = cfg.attention_key_length;
    let kv_width = cfg.kv_width();
    if sinks.len() != cfg.attention_heads {
        return Err(MoefluxError::InvalidFormat(format!(
            "attention sink width {} does not match heads {}",
            sinks.len(),
            cfg.attention_heads
        )));
    }
    let sliding = cfg.head_is_sliding_window(layer);
    let first = if sliding {
        pos.saturating_sub(cfg.sliding_window.saturating_sub(1))
    } else {
        0
    };
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0; cfg.attention_heads * head_dim];
    let mut scores = vec![0.0_f32; pos + 1];
    let group = cfg.attention_heads / cfg.attention_kv_heads;

    for head in 0..cfg.attention_heads {
        let kv_head = head / group;
        let qhead = &q[head * head_dim..(head + 1) * head_dim];
        let mut max = sinks[head];
        let slots = session.layer_slots[layer];
        for p in first..=pos {
            let koff = (p % slots) * kv_width + kv_head * head_dim;
            let key = &session.k_cache[layer][koff..koff + head_dim];
            let score = dot_f32_local(qhead, key) * scale;
            scores[p - first] = score;
            max = max.max(score);
        }
        let mut sum = (sinks[head] - max).exp();
        for p in first..=pos {
            let value = (scores[p - first] - max).exp();
            scores[p - first] = value;
            sum += value;
        }
        let inv_sum = 1.0 / sum;
        let out = &mut output[head * head_dim..(head + 1) * head_dim];
        out.fill(0.0);
        for p in first..=pos {
            let weight = scores[p - first] * inv_sum;
            let voff = (p % slots) * kv_width + kv_head * head_dim;
            let value = &session.v_cache[layer][voff..voff + head_dim];
            for (dst, value) in out.iter_mut().zip(value.iter()) {
                *dst += weight * value;
            }
        }
    }
    Ok(output)
}

fn moe(model: &GptOssModel, layer: usize, input: &[f32]) -> Result<(Vec<f32>, Vec<usize>)> {
    let cfg = &model.config;
    let prefix = format!("blk.{layer}");
    let mut router = model.matvec(&format!("{prefix}.ffn_gate_inp.weight"), input)?;
    add_bias(
        &mut router,
        &model.vector_row(&format!("{prefix}.ffn_gate_inp.bias"), 0)?,
    )?;
    validate_width(&router, cfg.expert_count, "router")?;

    let mut ranked = router.iter().copied().enumerate().collect::<Vec<_>>();
    ranked.sort_by(|(ia, a), (ib, b)| {
        b.partial_cmp(a)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    let topk = {
        let override_k = EXPERIMENTAL_TOPK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
        if override_k > 0 && override_k < cfg.expert_used_count {
            override_k
        } else {
            cfg.expert_used_count
        }
    };
    let selected = ranked[..topk].to_vec();
    let max_logit = selected
        .iter()
        .map(|(_, value)| *value)
        .fold(f32::NEG_INFINITY, f32::max);
    let denominator = selected
        .iter()
        .map(|(_, value)| (*value - max_logit).exp())
        .sum::<f32>();

    let selected_experts = selected
        .iter()
        .map(|(expert, _)| *expert)
        .collect::<Vec<_>>();
    // Synchronous burst prefetch: measured superior to async pipelining on the
    // memory-capped 120B regime (0.60 vs 1.66 tok/s) — rayon-parallel loads saturate
    // the disk immediately with zero queue-ordering noise, then compute proceeds
    // with all weights resident. Recorded negative iteration, 2026-12-09.
    let prefetch_start = std::time::Instant::now();
    model.prefetch_experts(layer, &selected_experts);
    profile_add(&PROFILE_PREFETCH_NANOS, prefetch_start);

    let mut output = vec![0.0_f32; cfg.embedding_length];
    for (expert, logit) in selected {
        let routing_weight = (logit - max_logit).exp() / denominator;
        let gate_bias = model.vector_row(&format!("{prefix}.ffn_gate_exps.bias"), expert)?;
        let up_bias = model.vector_row(&format!("{prefix}.ffn_up_exps.bias"), expert)?;
        let down_bias = model.vector_row(&format!("{prefix}.ffn_down_exps.bias"), expert)?;
        if let Some(down) = model.gpu_expert_forward(layer, expert, input, &gate_bias, &up_bias)? {
            validate_width(&down, cfg.embedding_length, "expert down gpu")?;
            for (dst, value) in output.iter_mut().zip(down.iter().zip(down_bias.iter())) {
                *dst += routing_weight * (value.0 + value.1);
            }
            continue;
        }
        let gate = model.expert_matvec(&format!("{prefix}.ffn_gate_exps.weight"), expert, input)?;
        let up = model.expert_matvec(&format!("{prefix}.ffn_up_exps.weight"), expert, input)?;
        validate_width(&gate, cfg.feed_forward_length, "expert gate")?;
        validate_width(&up, cfg.feed_forward_length, "expert up")?;

        let mut hidden = vec![0.0; cfg.feed_forward_length];
        for i in 0..cfg.feed_forward_length {
            hidden[i] = swiglu_oai(gate[i] + gate_bias[i], up[i] + up_bias[i], 1.702, 7.0);
        }
        let down =
            model.expert_matvec(&format!("{prefix}.ffn_down_exps.weight"), expert, &hidden)?;
        validate_width(&down, cfg.embedding_length, "expert down")?;
        for (dst, value) in output.iter_mut().zip(down.iter().zip(down_bias.iter())) {
            *dst += routing_weight * (value.0 + value.1);
        }
    }
    Ok((output, selected_experts))
}

pub fn swiglu_oai(gate: f32, up: f32, alpha: f32, limit: f32) -> f32 {
    let x = gate.min(limit);
    let y = up.clamp(-limit, limit);
    let out_glu = x / (1.0 + (-alpha * x).exp());
    out_glu * (y + 1.0)
}

pub fn rms_norm(input: &[f32], weights: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(input.len(), weights.len());
    let mean_square = input.iter().map(|x| x * x).sum::<f32>() / input.len() as f32;
    let scale = 1.0 / (mean_square + eps).sqrt();
    input
        .iter()
        .zip(weights.iter())
        .map(|(x, w)| x * scale * w)
        .collect()
}

fn add_bias(output: &mut [f32], bias: &[f32]) -> Result<()> {
    if output.len() != bias.len() {
        return Err(MoefluxError::InvalidFormat(format!(
            "bias width {} does not match output {}",
            bias.len(),
            output.len()
        )));
    }
    for (dst, bias) in output.iter_mut().zip(bias.iter()) {
        *dst += bias;
    }
    Ok(())
}

fn rotate_heads(rope: &YarnRope, values: &mut [f32], pos: usize, heads: usize, head_dim: usize) {
    for head in 0..heads {
        rope.rotate_neox(&mut values[head * head_dim..(head + 1) * head_dim], pos);
    }
}

fn matvec(file: &GgufFile, tensor: &TensorInfo, input: &[f32]) -> Result<Vec<f32>> {
    let dims = matrix_dims(tensor, input.len())?;
    (0..dims.outputs)
        .into_par_iter()
        .map(|row| dot_row(file, tensor, row, input))
        .collect()
}

fn expert_matvec(
    file: &GgufFile,
    tensor: &TensorInfo,
    expert: usize,
    input: &[f32],
) -> Result<Vec<f32>> {
    validate_expert_tensor(tensor, expert, input.len())?;
    let input_len = tensor.dimensions[0] as usize;
    let outputs = tensor.dimensions[1] as usize;
    let row_bytes = tensor.quant_type.byte_len(input_len as u64)? as usize;
    let expert_len = row_bytes
        .checked_mul(outputs)
        .ok_or_else(|| MoefluxError::InvalidFormat("expert byte length overflow".into()))?;
    let start = expert
        .checked_mul(expert_len)
        .ok_or_else(|| MoefluxError::InvalidFormat("expert byte offset overflow".into()))?;
    let all_bytes = file.tensor_bytes(tensor)?;
    let bytes = all_bytes.get(start..start + expert_len).ok_or_else(|| {
        MoefluxError::InvalidFormat(format!("{} expert range out of bounds", tensor.name))
    })?;
    expert_matvec_packed(tensor, bytes, input)
}

fn validate_expert_tensor(tensor: &TensorInfo, expert: usize, input_len: usize) -> Result<()> {
    if tensor.dimensions.len() != 3 {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} is not a three-dimensional expert tensor",
            tensor.name
        )));
    }
    if expert >= tensor.dimensions[2] as usize {
        return Err(MoefluxError::InvalidInput(format!(
            "expert {expert} outside tensor {} expert count {}",
            tensor.name, tensor.dimensions[2]
        )));
    }
    if tensor.dimensions[0] as usize != input_len {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} input width {} does not match {}",
            tensor.name, tensor.dimensions[0], input_len
        )));
    }
    Ok(())
}

fn expert_matvec_packed(tensor: &TensorInfo, bytes: &[u8], input: &[f32]) -> Result<Vec<f32>> {
    validate_expert_tensor(tensor, 0, input.len())?;
    let input_len = tensor.dimensions[0] as usize;
    let outputs = tensor.dimensions[1] as usize;
    let row_bytes = tensor.quant_type.byte_len(input_len as u64)? as usize;
    if bytes.len() != row_bytes * outputs {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} packed expert length {} does not match expected {}",
            tensor.name,
            bytes.len(),
            row_bytes * outputs
        )));
    }
    (0..outputs)
        .into_par_iter()
        .map(|row| {
            let start = row
                .checked_mul(row_bytes)
                .ok_or_else(|| MoefluxError::InvalidFormat("expert row byte overflow".into()))?;
            let row_bytes_slice = bytes.get(start..start + row_bytes).ok_or_else(|| {
                MoefluxError::InvalidFormat(format!("{} row out of bounds", tensor.name))
            })?;
            quant_dot(tensor.quant_type, row_bytes_slice, input)
        })
        .collect()
}

struct MatrixDims {
    outputs: usize,
}

fn matrix_dims(tensor: &TensorInfo, input_len: usize) -> Result<MatrixDims> {
    if tensor.dimensions.len() != 2 {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} is not a two-dimensional matrix",
            tensor.name
        )));
    }
    if tensor.dimensions[0] as usize != input_len {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} input width {} does not match {input_len}",
            tensor.name, tensor.dimensions[0]
        )));
    }
    Ok(MatrixDims {
        outputs: tensor.dimensions[1] as usize,
    })
}

fn dot_row(file: &GgufFile, tensor: &TensorInfo, row: usize, input: &[f32]) -> Result<f32> {
    let row_bytes = tensor.quant_type.byte_len(input.len() as u64)? as usize;
    let bytes = file.tensor_bytes(tensor)?;
    let start = row
        .checked_mul(row_bytes)
        .ok_or_else(|| MoefluxError::InvalidFormat("matrix row byte overflow".into()))?;
    let row_slice = bytes
        .get(start..start + row_bytes)
        .ok_or_else(|| MoefluxError::InvalidFormat(format!("{} row out of bounds", tensor.name)))?;
    quant_dot(tensor.quant_type, row_slice, input)
}

fn dequant_row(file: &GgufFile, tensor: &TensorInfo, row: usize, len: usize) -> Result<Vec<f32>> {
    let row_bytes = tensor.quant_type.byte_len(len as u64)? as usize;
    let bytes = file.tensor_bytes(tensor)?;
    let start = row
        .checked_mul(row_bytes)
        .ok_or_else(|| MoefluxError::InvalidFormat("vector row byte overflow".into()))?;
    let row_slice = bytes
        .get(start..start + row_bytes)
        .ok_or_else(|| MoefluxError::InvalidFormat(format!("{} row out of bounds", tensor.name)))?;
    let mut out = vec![0.0; len];
    match tensor.quant_type {
        QuantType::F32 => {
            for (dst, src) in out.iter_mut().zip(row_slice.chunks_exact(4)) {
                *dst = f32::from_le_bytes(src.try_into().expect("row length checked"));
            }
        }
        QuantType::Q8_0 => dequantize_row_q8_0(row_slice, &mut out)?,
        QuantType::Mxfp4 => dequantize_row_mxfp4(row_slice, &mut out)?,
        quant => {
            return Err(MoefluxError::Unsupported(format!(
                "dequantizing {:?} row of {}",
                quant, tensor.name
            )))
        }
    }
    Ok(out)
}

fn quant_dot(quant: QuantType, packed: &[u8], input: &[f32]) -> Result<f32> {
    match quant {
        QuantType::F32 => {
            if packed.len() != input.len() * 4 {
                return Err(MoefluxError::InvalidFormat(format!(
                    "F32 packed row {} does not match {} elements",
                    packed.len(),
                    input.len()
                )));
            }
            let mut acc = 0.0;
            for (src, rhs) in packed.chunks_exact(4).zip(input.iter()) {
                acc += f32::from_le_bytes(src.try_into().expect("row length checked")) * rhs;
            }
            Ok(acc)
        }
        QuantType::Q8_0 => dot_q8_0_f32(packed, input),
        QuantType::Mxfp4 => dot_mxfp4_f32(packed, input),
        quant => Err(MoefluxError::Unsupported(format!(
            "matvec for quantized type {quant:?}"
        ))),
    }
}

#[inline]
fn dot32(values: &[f32; 32], input: &[f32]) -> f32 {
    debug_assert!(input.len() >= 32);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: features detected; slices are exactly 32 elements.
            return unsafe { dot32_avx2(values, input) };
        }
    }
    let mut sum = 0.0_f32;
    for (value, rhs) in values.iter().zip(input.iter()) {
        sum += value * rhs;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot32_avx2(values: &[f32; 32], input: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for lane in 0..4 {
        let v = _mm256_loadu_ps(values.as_ptr().add(lane * 8));
        let x = _mm256_loadu_ps(input.as_ptr().add(lane * 8));
        acc = _mm256_fmadd_ps(v, x, acc);
    }
    let mut lanes = [0.0_f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    lanes.iter().sum()
}

/// Dot one packed row against several inputs in a single pass over the packed bytes.
/// Dequantized block values are reused across inputs, amortizing dequantization and
/// packed-weight memory traffic in batched prefill. Scalar ordering per dot product.
fn quant_dot_multi(quant: QuantType, packed: &[u8], inputs: &[&[f32]]) -> Result<Vec<f32>> {
    let mut acc = vec![0.0_f32; inputs.len()];
    match quant {
        QuantType::Mxfp4 => {
            let (block_values, block_bytes) = QuantType::Mxfp4.block_layout();
            let (block_values, block_bytes) = (block_values as usize, block_bytes as usize);
            for (block_index, block) in packed.chunks_exact(block_bytes).enumerate() {
                let scale = moeflux_kernels::mxfp4::e8m0_to_f32_half(block[0]);
                let base = block_index * block_values;
                let mut values = [0.0_f32; 32];
                for (j, byte) in block[1..].iter().enumerate() {
                    values[j] = moeflux_kernels::mxfp4::KVALUES_MXFP4[(byte & 0x0f) as usize]
                        as f32
                        * scale;
                    values[j + 16] =
                        moeflux_kernels::mxfp4::KVALUES_MXFP4[(byte >> 4) as usize] as f32 * scale;
                }
                for (dst, input) in acc.iter_mut().zip(inputs.iter()) {
                    *dst += dot32(&values, &input[base..base + 32]);
                }
            }
        }
        QuantType::Q8_0 => {
            let (block_values, block_bytes) = QuantType::Q8_0.block_layout();
            let (block_values, block_bytes) = (block_values as usize, block_bytes as usize);
            for (block_index, block) in packed.chunks_exact(block_bytes).enumerate() {
                let scale = moeflux_kernels::q8_0::fp16_bits_to_f32(u16::from_le_bytes([
                    block[0], block[1],
                ]));
                let base = block_index * block_values;
                let mut values = [0.0_f32; 32];
                for (j, byte) in block[2..].iter().enumerate() {
                    values[j] = (*byte as i8) as f32 * scale;
                }
                for (dst, input) in acc.iter_mut().zip(inputs.iter()) {
                    *dst += dot32(&values, &input[base..base + 32]);
                }
            }
        }
        other => {
            return Err(MoefluxError::Unsupported(format!(
                "batched multi-input dot not implemented for {other}"
            )))
        }
    }
    Ok(acc)
}

/// Multi-input expert matvec: one pass over packed expert bytes serving several positions.
fn expert_matvec_packed_multi(
    tensor: &TensorInfo,
    bytes: &[u8],
    inputs: &[&[f32]],
) -> Result<Vec<Vec<f32>>> {
    let input_len = tensor.dimensions[0] as usize;
    let outputs = tensor.dimensions[1] as usize;
    let row_bytes = tensor.quant_type.byte_len(input_len as u64)? as usize;
    let per_row = (0..outputs)
        .into_par_iter()
        .map(|row| {
            let start = row * row_bytes;
            let row_slice = bytes
                .get(start..start + row_bytes)
                .ok_or_else(|| MoefluxError::InvalidFormat("multi row out of bounds".into()))?;
            quant_dot_multi(tensor.quant_type, row_slice, inputs)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut result = vec![vec![0.0_f32; outputs]; inputs.len()];
    for (row, values) in per_row.iter().enumerate() {
        for (input_index, value) in values.iter().enumerate() {
            result[input_index][row] = *value;
        }
    }
    Ok(result)
}

fn dot_f32_local(lhs: &[f32], rhs: &[f32]) -> f32 {
    debug_assert_eq!(lhs.len(), rhs.len());
    let mut acc = 0.0;
    for (lhs, rhs) in lhs.iter().zip(rhs.iter()) {
        acc += lhs * rhs;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_scales_by_weights() {
        let out = rms_norm(&[3.0, 4.0], &[2.0, 0.5], 0.0);
        let rms = (12.5_f32).sqrt();
        assert!((out[0] - 3.0 / rms * 2.0).abs() < 1e-5);
        assert!((out[1] - 4.0 / rms * 0.5).abs() < 1e-5);
    }

    #[test]
    fn swiglu_oai_matches_reference_formula() {
        let x = 8.0_f32.min(7.0);
        let y = (-9.0_f32).clamp(-7.0, 7.0);
        let expected = x / (1.0 + (-1.702 * x).exp()) * (y + 1.0);
        assert_eq!(swiglu_oai(8.0, -9.0, 1.702, 7.0), expected);
    }
}
