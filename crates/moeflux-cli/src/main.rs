use clap::{Parser, Subcommand};
use moeflux_core::{MoefluxError, Result};
use moeflux_format::{ExpertIndex, GgufShardSet};
use moeflux_kernels::{
    dequantize_row_mxfp4, dot_f32, dot_f32_scalar, dot_mxfp4_f32, dot_mxfp4_f32_scalar,
    quantize_row_mxfp4_ref, MXFP4_BLOCK_VALUES,
};
use moeflux_store::IoExecutor;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "moeflux", version, about = "MoEFlux research runtime tools")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print machine, OS, CPU, memory, GPU, filesystem and target-compatibility inventory as JSON.
    Doctor {
        #[arg(long)]
        json: bool,
    },
    /// Validate and inspect one or more GGUF shards without executing untrusted model code.
    Inspect {
        #[arg(long, required = true, num_args = 1..)]
        model: Vec<PathBuf>,
        #[arg(long)]
        full_tensor_list: bool,
    },
    /// Run deterministic scalar/SIMD MXFP4 numerical self-tests and a small synthetic timing probe.
    KernelSelftest,
    /// Non-destructive positional-read probe against an existing local file.
    BenchIo {
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = 4_406_400)]
        block_bytes: usize,
        #[arg(long, default_value_t = 128)]
        reads: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value_t = 16)]
        queue_depth: usize,
        #[arg(long)]
        sequential: bool,
    },
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Doctor { json: _ } => {
            let report = doctor();
            println!(
                "{}",
                serde_json::to_string_pretty(&report).expect("JSON serialization")
            );
        }
        Command::Inspect {
            model,
            full_tensor_list,
        } => inspect(&model, full_tensor_list)?,
        Command::KernelSelftest => kernel_selftest()?,
        Command::BenchIo {
            file,
            block_bytes,
            reads,
            workers,
            queue_depth,
            sequential,
        } => bench_io(&file, block_bytes, reads, workers, queue_depth, sequential)?,
    }
    Ok(())
}

#[derive(Serialize)]
struct DoctorReport {
    schema_version: u32,
    result_type: &'static str,
    target_validation: bool,
    os: BTreeMap<String, String>,
    cpu: CpuReport,
    memory: MemoryReport,
    gpu: GpuReport,
    storage: BTreeMap<String, String>,
    target_compatibility: TargetCompatibility,
}

#[derive(Serialize)]
struct CpuReport {
    model: Option<String>,
    logical_cpus: usize,
    relevant_flags: BTreeMap<String, bool>,
}

#[derive(Serialize)]
struct MemoryReport {
    total_kib: Option<u64>,
    available_kib: Option<u64>,
    swap_total_kib: Option<u64>,
    swap_free_kib: Option<u64>,
}

#[derive(Serialize)]
struct GpuReport {
    dev_dri_present: bool,
    lspci_display_lines: Vec<String>,
    vulkaninfo_available: bool,
    rx580_present: bool,
}

#[derive(Serialize)]
struct TargetCompatibility {
    is_ryzen_5_4600g: bool,
    has_rx580_linux_radv: bool,
    physical_memory_matches_16gib: bool,
    qualifying_target_hardware: bool,
    notes: Vec<String>,
}

fn doctor() -> DoctorReport {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let cpu_model = cpuinfo
        .lines()
        .find_map(|line| {
            line.strip_prefix("model name")
                .and_then(|v| v.split(':').nth(1))
        })
        .map(str::trim)
        .map(str::to_owned);
    let flags = cpuinfo
        .lines()
        .find_map(|line| line.strip_prefix("flags").and_then(|v| v.split(':').nth(1)))
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_owned)
        .collect::<std::collections::BTreeSet<_>>();
    let logical_cpus = cpuinfo
        .lines()
        .filter(|line| line.starts_with("processor"))
        .count()
        .max(1);
    let relevant_flags = ["avx2", "fma", "sse4_2", "bmi2", "prefetchw"]
        .into_iter()
        .map(|flag| (flag.to_owned(), flags.contains(flag)))
        .collect::<BTreeMap<_, _>>();

    let memory = MemoryReport {
        total_kib: meminfo_value(&meminfo, "MemTotal"),
        available_kib: meminfo_value(&meminfo, "MemAvailable"),
        swap_total_kib: meminfo_value(&meminfo, "SwapTotal"),
        swap_free_kib: meminfo_value(&meminfo, "SwapFree"),
    };

    let mut os = BTreeMap::new();
    if let Ok(os_release) = std::fs::read_to_string("/etc/os-release") {
        for line in os_release.lines() {
            if let Some((key, value)) = line.split_once('=') {
                os.insert(key.to_owned(), value.trim_matches('"').to_owned());
            }
        }
    }
    os.insert(
        "kernel_release".into(),
        command_stdout("uname", &["-r"]).unwrap_or_else(|| "unknown".into()),
    );

    let lspci_display_lines = command_stdout(
        "sh",
        &[
            "-c",
            "lspci 2>/dev/null | grep -Ei 'vga|3d|display' || true",
        ],
    )
    .unwrap_or_default()
    .lines()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    let rx580_present = lspci_display_lines.iter().any(|line| {
        line.to_ascii_lowercase().contains("rx 580")
            || line.to_ascii_lowercase().contains("polaris")
    });
    let mut storage = BTreeMap::new();
    storage.insert(
        "df_repo".into(),
        command_stdout("df", &["-hT", "."]).unwrap_or_else(|| "unavailable".into()),
    );
    storage.insert(
        "lsblk".into(),
        command_stdout("lsblk", &["-o", "NAME,MODEL,SIZE,TYPE,TRAN,MOUNTPOINTS"])
            .unwrap_or_else(|| "unavailable".into()),
    );

    let total_kib = memory.total_kib.unwrap_or(0);
    let memory_matches = (15 * 1024 * 1024..=17 * 1024 * 1024).contains(&total_kib);
    let is_ryzen = cpu_model
        .as_deref()
        .map(|model| model.contains("Ryzen 5 4600G"))
        .unwrap_or(false);
    let mut notes = Vec::new();
    if !is_ryzen {
        notes.push("current CPU is not the Ryzen 5 4600G target".into());
    }
    if !rx580_present {
        notes.push("no RX 580/Polaris display device detected".into());
    }
    if !memory_matches {
        notes.push("visible system memory does not match the 16 GiB target constraint".into());
    }
    notes.push(
        "this inventory is environment evidence only and not target hardware validation".into(),
    );

    DoctorReport {
        schema_version: 1,
        result_type: "hardware_inventory",
        target_validation: false,
        os,
        cpu: CpuReport {
            model: cpu_model,
            logical_cpus,
            relevant_flags,
        },
        memory,
        gpu: GpuReport {
            dev_dri_present: std::path::Path::new("/dev/dri").exists(),
            lspci_display_lines,
            vulkaninfo_available: command_stdout(
                "sh",
                &[
                    "-c",
                    "command -v vulkaninfo >/dev/null && echo yes || echo no",
                ],
            )
            .map(|v| v.trim() == "yes")
            .unwrap_or(false),
            rx580_present,
        },
        storage,
        target_compatibility: TargetCompatibility {
            is_ryzen_5_4600g: is_ryzen,
            has_rx580_linux_radv: rx580_present,
            physical_memory_matches_16gib: memory_matches,
            qualifying_target_hardware: false,
            notes,
        },
    }
}

fn meminfo_value(meminfo: &str, key: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let (name, rest) = line.split_once(':')?;
        if name != key {
            return None;
        }
        rest.split_whitespace().next()?.parse().ok()
    })
}

fn command_stdout(command: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(command)
        .args(args)
        .output()
        .ok()?;
    if output.status.success() {
        Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    } else {
        None
    }
}

fn inspect(paths: &[PathBuf], full_tensor_list: bool) -> Result<()> {
    let shards = GgufShardSet::open(paths)?;
    let mut expert_spans = Vec::new();
    let mut files = Vec::new();
    for (file_index, file) in shards.files().iter().enumerate() {
        let index = ExpertIndex::from_gguf_with_file_index(file, file_index)?;
        expert_spans.extend(index.spans);
        let mut metadata = BTreeMap::new();
        for key in [
            "general.architecture",
            "general.name",
            "general.file_type",
            "gpt-oss.block_count",
            "gpt-oss.embedding_length",
            "gpt-oss.expert_count",
            "gpt-oss.expert_used_count",
            "gpt-oss.attention.head_count",
            "gpt-oss.attention.head_count_kv",
            "gpt-oss.attention.sliding_window",
        ] {
            if let Some(value) = file.metadata_value(key) {
                metadata.insert(
                    key,
                    serde_json::to_value(value).unwrap_or(serde_json::Value::Null),
                );
            }
        }
        files.push(serde_json::json!({
            "path": file.path(),
            "version": file.header().version,
            "architecture": file.architecture(),
            "tensor_count": file.header().tensor_count,
            "metadata_count": file.header().metadata_kv_count,
            "data_start": file.data_start(),
            "alignment": file.alignment(),
            "selected_metadata": metadata,
            "tensors": if full_tensor_list {
                serde_json::to_value(file.tensors()).map_err(|e| MoefluxError::InvalidInput(e.to_string()))?
            } else {
                serde_json::Value::Null
            },
        }));
    }
    let total_expert_bytes = expert_spans
        .iter()
        .map(|span| {
            span.bytes_per_expert
                .saturating_mul(u64::from(span.expert_count))
        })
        .sum::<u64>();
    let report = serde_json::json!({
        "schema_version": 1,
        "result_type": "gguf_inspection",
        "files": files,
        "expert_index": {
            "span_count": expert_spans.len(),
            "total_indexed_bytes": total_expert_bytes,
            "spans_preview": expert_spans.iter().take(12).collect::<Vec<_>>(),
        },
        "validation_notes": [
            "parser validates metadata, shapes, quant block boundaries, offsets and file bounds",
            "expert indexing assumes GPT-OSS gate/up/down tensors store the expert axis as the outer GGUF dimension"
        ]
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("JSON serialization")
    );
    Ok(())
}

fn kernel_selftest() -> Result<()> {
    let len = MXFP4_BLOCK_VALUES * 128;
    let input = (0..len)
        .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) / 17.0)
        .collect::<Vec<_>>();
    let rhs = (0..len)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 5.0)
        .collect::<Vec<_>>();
    let mut packed = vec![0_u8; len / MXFP4_BLOCK_VALUES * 17];
    quantize_row_mxfp4_ref(&input, &mut packed)?;
    let mut dequantized = vec![0.0; len];
    dequantize_row_mxfp4(&packed, &mut dequantized)?;
    let oracle = dot_f32_scalar(&dequantized, &rhs);
    let scalar = dot_mxfp4_f32_scalar(&packed, &rhs)?;
    let dispatch = dot_mxfp4_f32(&packed, &rhs)?;
    let dense_dispatch = dot_f32(&dequantized, &rhs)?;

    let iterations = 200;
    let start = Instant::now();
    let mut acc = 0.0;
    for _ in 0..iterations {
        acc += dot_mxfp4_f32_scalar(&packed, &rhs)?;
    }
    let scalar_ns = start.elapsed().as_nanos() as f64 / iterations as f64;
    let start = Instant::now();
    for _ in 0..iterations {
        acc += dot_mxfp4_f32(&packed, &rhs)?;
    }
    let dispatch_ns = start.elapsed().as_nanos() as f64 / iterations as f64;
    std::hint::black_box(acc);

    let report = serde_json::json!({
        "schema_version": 1,
        "result_type": "synthetic_kernel_selftest",
        "oracle": oracle,
        "scalar": scalar,
        "dispatch": dispatch,
        "dense_dispatch": dense_dispatch,
        "max_abs_error_vs_oracle": (dispatch - oracle).abs(),
        "synthetic_timing": {
            "elements_per_dot": len,
            "scalar_ns_per_dot": scalar_ns,
            "dispatch_ns_per_dot": dispatch_ns,
            "note": "small in-cache synthetic probe; not model inference and not a throughput result"
        },
        "passed": (scalar - oracle).abs() / oracle.abs().max(1.0) < 1e-5
            && (dispatch - oracle).abs() / oracle.abs().max(1.0) < 1e-5
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("JSON serialization")
    );
    if report["passed"].as_bool() == Some(true) {
        Ok(())
    } else {
        Err(MoefluxError::InvalidInput("kernel selftest failed".into()))
    }
}

fn bench_io(
    file: &PathBuf,
    block_bytes: usize,
    reads: usize,
    workers: usize,
    queue_depth: usize,
    sequential: bool,
) -> Result<()> {
    let len = std::fs::metadata(file)?.len();
    if block_bytes == 0 || len < block_bytes as u64 {
        return Err(MoefluxError::InvalidInput(format!(
            "file {} is too small for block size {block_bytes}",
            file.display()
        )));
    }
    let executor = IoExecutor::open(file, workers, queue_depth)?;
    let max_blocks = len / block_bytes as u64;
    let mut state = 0x9e3779b97f4a7c15_u64;
    let mut tickets = Vec::with_capacity(queue_depth);
    let started = Instant::now();
    let mut completed = 0_usize;
    while completed < reads {
        while tickets.len() < queue_depth && completed + tickets.len() < reads {
            let index = completed + tickets.len();
            let block = if sequential {
                (index as u64) % max_blocks
            } else {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % max_blocks
            };
            tickets.push(executor.submit(block * block_bytes as u64, block_bytes)?);
        }
        let ticket = tickets.remove(0);
        let bytes = ticket.wait()?;
        std::hint::black_box(bytes.first().copied().unwrap_or_default());
        completed += 1;
    }
    let elapsed = started.elapsed();
    let total_bytes = reads as u64 * block_bytes as u64;
    let report = serde_json::json!({
        "schema_version": 1,
        "result_type": "synthetic_io_probe",
        "file": file,
        "file_bytes": len,
        "block_bytes": block_bytes,
        "reads": reads,
        "workers": workers,
        "queue_depth": queue_depth,
        "pattern": if sequential { "sequential-blocks-mod-file" } else { "deterministic-random-blocks" },
        "elapsed_ns": elapsed.as_nanos(),
        "effective_bytes_per_second": total_bytes as f64 / elapsed.as_secs_f64(),
        "note": "non-destructive buffered positional-read probe; page-cache state unknown unless separately controlled"
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("JSON serialization")
    );
    Ok(())
}
