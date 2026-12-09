use memmap2::Mmap;
use moeflux_core::{MoefluxError, QuantType, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian bytes.
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_STRING_BYTES: usize = 64 * 1024 * 1024;
const MAX_ARRAY_ELEMENTS: usize = 16 * 1024 * 1024;
const MAX_METADATA_PAIRS: u64 = 1_000_000;
const MAX_TENSORS: u64 = 2_000_000;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value")]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some((*v).into()),
            Self::U16(v) => Some((*v).into()),
            Self::U32(v) => Some((*v).into()),
            Self::U64(v) => Some(*v),
            Self::I8(v) if *v >= 0 => Some(*v as u64),
            Self::I16(v) if *v >= 0 => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in GGUF order (`ne[0]` is the innermost/fastest dimension).
    pub dimensions: Vec<u64>,
    pub quant_type: QuantType,
    /// Offset relative to the file's aligned tensor-data region.
    pub relative_offset: u64,
    /// Absolute byte offset in this GGUF shard.
    pub data_offset: u64,
    pub element_count: u64,
    pub byte_len: u64,
}

#[derive(Debug)]
pub struct GgufFile {
    path: PathBuf,
    mmap: Mmap,
    header: GgufHeader,
    metadata: BTreeMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    data_start: u64,
    alignment: u64,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len < 24 {
            return Err(MoefluxError::InvalidFormat(format!(
                "{} is too short to be a GGUF file",
                path.display()
            )));
        }
        let mmap = unsafe { Mmap::map(&file)? };
        let parsed = parse_gguf_bytes(&mmap, file_len)?;
        Ok(Self {
            path,
            mmap,
            header: parsed.header,
            metadata: parsed.metadata,
            tensors: parsed.tensors,
            data_start: parsed.data_start,
            alignment: parsed.alignment,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &GgufHeader {
        &self.header
    }

    pub fn metadata(&self) -> &BTreeMap<String, GgufValue> {
        &self.metadata
    }

    pub fn metadata_value(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn tensor_bytes(&self, tensor: &TensorInfo) -> Result<&[u8]> {
        let start = usize::try_from(tensor.data_offset).map_err(|_| {
            MoefluxError::InvalidFormat("tensor offset does not fit host usize".into())
        })?;
        let len = usize::try_from(tensor.byte_len).map_err(|_| {
            MoefluxError::InvalidFormat("tensor length does not fit host usize".into())
        })?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| MoefluxError::InvalidFormat("tensor byte range overflow".into()))?;
        self.mmap.get(start..end).ok_or_else(|| {
            MoefluxError::InvalidFormat(format!("tensor {} range outside file", tensor.name))
        })
    }

    pub fn tensor_sha256(&self, tensor: &TensorInfo) -> Result<String> {
        let mut hasher = Sha256::new();
        hasher.update(self.tensor_bytes(tensor)?);
        Ok(hex_lower(&hasher.finalize()))
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata_value("general.architecture")
            .and_then(GgufValue::as_str)
    }
}

pub struct GgufShardSet {
    files: Vec<GgufFile>,
}

impl GgufShardSet {
    pub fn open(paths: &[impl AsRef<Path>]) -> Result<Self> {
        if paths.is_empty() {
            return Err(MoefluxError::InvalidInput("no GGUF shards supplied".into()));
        }
        let mut files = paths
            .iter()
            .map(GgufFile::open)
            .collect::<Result<Vec<_>>>()?;

        if files.len() > 1 {
            for file in &files {
                let count = file
                    .metadata_value("split.count")
                    .and_then(GgufValue::as_u64)
                    .ok_or_else(|| {
                        MoefluxError::InvalidFormat(format!(
                            "{} lacks split.count in a multi-shard open",
                            file.path().display()
                        ))
                    })?;
                if count != files.len() as u64 {
                    return Err(MoefluxError::InvalidFormat(format!(
                        "{} split.count {count} does not match {} supplied shards",
                        file.path().display(),
                        files.len()
                    )));
                }
            }
            files.sort_by_key(|file| {
                file.metadata_value("split.no")
                    .and_then(GgufValue::as_u64)
                    .unwrap_or(u64::MAX)
            });
            for (expected, file) in files.iter().enumerate() {
                let number = file
                    .metadata_value("split.no")
                    .and_then(GgufValue::as_u64)
                    .ok_or_else(|| {
                        MoefluxError::InvalidFormat(format!(
                            "{} lacks split.no in a multi-shard open",
                            file.path().display()
                        ))
                    })?;
                if number != expected as u64 {
                    return Err(MoefluxError::InvalidFormat(format!(
                        "{} split.no {number}; expected {expected}",
                        file.path().display()
                    )));
                }
            }
        }

        let mut names = BTreeSet::new();
        let mut total = 0_u64;
        for file in &files {
            for tensor in file.tensors() {
                if !names.insert(tensor.name.clone()) {
                    return Err(MoefluxError::InvalidFormat(format!(
                        "duplicate tensor {} across shard set",
                        tensor.name
                    )));
                }
                total = total
                    .checked_add(1)
                    .ok_or_else(|| MoefluxError::InvalidFormat("tensor count overflow".into()))?;
            }
        }
        if files.len() > 1 {
            if let Some(expected) = files[0]
                .metadata_value("split.tensors.count")
                .and_then(GgufValue::as_u64)
            {
                if expected != total {
                    return Err(MoefluxError::InvalidFormat(format!(
                        "split.tensors.count {expected} does not match {total} parsed tensors"
                    )));
                }
            }
        }

        Ok(Self { files })
    }

    pub fn files(&self) -> &[GgufFile] {
        &self.files
    }

    pub fn find_tensor(&self, name: &str) -> Option<(usize, &TensorInfo)> {
        self.files
            .iter()
            .enumerate()
            .find_map(|(index, file)| file.tensor(name).map(|tensor| (index, tensor)))
    }
}

struct ParsedGguf {
    header: GgufHeader,
    metadata: BTreeMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    data_start: u64,
    alignment: u64,
}

fn parse_gguf_bytes(bytes: &[u8], file_len: u64) -> Result<ParsedGguf> {
    let mut reader = Cursor::new(bytes);
    let magic = reader.u32()?;
    if magic != GGUF_MAGIC {
        return Err(MoefluxError::InvalidFormat(format!(
            "bad GGUF magic 0x{magic:08x}"
        )));
    }
    let version = reader.u32()?;
    if !(2..=3).contains(&version) {
        return Err(MoefluxError::Unsupported(format!(
            "GGUF version {version}; supported versions are 2 and 3"
        )));
    }
    let tensor_count = reader.u64()?;
    let metadata_kv_count = reader.u64()?;
    if tensor_count > MAX_TENSORS || metadata_kv_count > MAX_METADATA_PAIRS {
        return Err(MoefluxError::InvalidFormat(format!(
            "unreasonable counts: tensors={tensor_count}, metadata={metadata_kv_count}"
        )));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_kv_count {
        let key = reader.string()?;
        if key.is_empty() || metadata.contains_key(&key) {
            return Err(MoefluxError::InvalidFormat(format!(
                "empty or duplicate metadata key {key:?}"
            )));
        }
        let value_type = reader.u32()?;
        let value = reader.value(value_type, 0)?;
        metadata.insert(key, value);
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(GgufValue::as_u64)
        .unwrap_or(DEFAULT_ALIGNMENT);
    if alignment == 0 || alignment > (1 << 20) || !alignment.is_power_of_two() {
        return Err(MoefluxError::InvalidFormat(format!(
            "invalid general.alignment {alignment}"
        )));
    }

    let mut raw_tensors =
        Vec::with_capacity(usize::try_from(tensor_count).map_err(|_| {
            MoefluxError::InvalidFormat("tensor count does not fit host usize".into())
        })?);
    let mut names = BTreeSet::new();
    for _ in 0..tensor_count {
        let name = reader.string()?;
        if name.is_empty() || !names.insert(name.clone()) {
            return Err(MoefluxError::InvalidFormat(format!(
                "empty or duplicate tensor name {name:?}"
            )));
        }
        let dimension_count = reader.u32()?;
        if dimension_count == 0 || dimension_count > 8 {
            return Err(MoefluxError::InvalidFormat(format!(
                "tensor {name} has unsupported dimension count {dimension_count}"
            )));
        }
        let mut dimensions = Vec::with_capacity(dimension_count as usize);
        let mut element_count = 1_u64;
        for _ in 0..dimension_count {
            let dim = reader.u64()?;
            if dim == 0 {
                return Err(MoefluxError::InvalidFormat(format!(
                    "tensor {name} has zero dimension"
                )));
            }
            element_count = element_count.checked_mul(dim).ok_or_else(|| {
                MoefluxError::InvalidFormat(format!("tensor {name} element count overflow"))
            })?;
            dimensions.push(dim);
        }
        let quant_type = QuantType::from_u32(reader.u32()?)?;
        let relative_offset = reader.u64()?;
        let byte_len = quant_type.byte_len(element_count)?;
        raw_tensors.push((
            name,
            dimensions,
            quant_type,
            relative_offset,
            element_count,
            byte_len,
        ));
    }

    let unaligned = u64::try_from(reader.position())
        .map_err(|_| MoefluxError::InvalidFormat("header position does not fit u64".into()))?;
    let data_start = align_up(unaligned, alignment)?;

    let mut tensors = Vec::with_capacity(raw_tensors.len());
    for (name, dimensions, quant_type, relative_offset, element_count, byte_len) in raw_tensors {
        let data_offset = data_start.checked_add(relative_offset).ok_or_else(|| {
            MoefluxError::InvalidFormat(format!("tensor {name} data offset overflow"))
        })?;
        let end = data_offset.checked_add(byte_len).ok_or_else(|| {
            MoefluxError::InvalidFormat(format!("tensor {name} end offset overflow"))
        })?;
        if end > file_len {
            return Err(MoefluxError::InvalidFormat(format!(
                "tensor {name} ends at {end}, beyond file length {file_len}"
            )));
        }
        tensors.push(TensorInfo {
            name,
            dimensions,
            quant_type,
            relative_offset,
            data_offset,
            element_count,
            byte_len,
        });
    }

    let mut intervals = tensors
        .iter()
        .map(|tensor| (tensor.data_offset, tensor.byte_len, tensor.name.clone()))
        .collect::<Vec<_>>();
    intervals.sort_unstable();
    for pair in intervals.windows(2) {
        let (start, len, name) = &pair[0];
        let next_start = pair[1].0;
        let end = start
            .checked_add(*len)
            .ok_or_else(|| MoefluxError::InvalidFormat(format!("tensor {name} range overflow")))?;
        if end > next_start {
            return Err(MoefluxError::InvalidFormat(format!(
                "tensor ranges overlap: {} and {}",
                name, pair[1].2
            )));
        }
    }

    Ok(ParsedGguf {
        header: GgufHeader {
            version,
            tensor_count,
            metadata_kv_count,
        },
        metadata,
        tensors,
        data_start,
        alignment,
    })
}

fn align_up(value: u64, alignment: u64) -> Result<u64> {
    let mask = alignment - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| MoefluxError::InvalidFormat("alignment overflow".into()))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 15) as usize] as char);
    }
    out
}

struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn position(&self) -> usize {
        self.position
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(len)
            .ok_or_else(|| MoefluxError::InvalidFormat("cursor overflow".into()))?;
        let slice = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| MoefluxError::InvalidFormat("unexpected end of GGUF metadata".into()))?;
        self.position = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("length checked"),
        ))
    }

    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(
            self.take(2)?.try_into().expect("length checked"),
        ))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("length checked"),
        ))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(
            self.take(4)?.try_into().expect("length checked"),
        ))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("length checked"),
        ))
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(
            self.take(8)?.try_into().expect("length checked"),
        ))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(
            self.take(4)?.try_into().expect("length checked"),
        ))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(
            self.take(8)?.try_into().expect("length checked"),
        ))
    }

    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?).map_err(|_| {
            MoefluxError::InvalidFormat("string length does not fit host usize".into())
        })?;
        if len > MAX_STRING_BYTES {
            return Err(MoefluxError::InvalidFormat(format!(
                "GGUF string length {len} exceeds safety limit"
            )));
        }
        let raw = self.take(len)?;
        String::from_utf8(raw.to_vec())
            .map_err(|_| MoefluxError::InvalidFormat("GGUF string is not valid UTF-8".into()))
    }

    fn value(&mut self, value_type: u32, depth: usize) -> Result<GgufValue> {
        if depth > 1 {
            return Err(MoefluxError::InvalidFormat(
                "nested GGUF arrays are not supported".into(),
            ));
        }
        Ok(match value_type {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.i8()?),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.i16()?),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.i32()?),
            6 => GgufValue::F32(self.f32()?),
            7 => match self.u8()? {
                0 => GgufValue::Bool(false),
                1 => GgufValue::Bool(true),
                other => {
                    return Err(MoefluxError::InvalidFormat(format!(
                        "invalid GGUF bool value {other}"
                    )))
                }
            },
            8 => GgufValue::String(self.string()?),
            9 => {
                let element_type = self.u32()?;
                if element_type == 9 {
                    return Err(MoefluxError::InvalidFormat(
                        "nested GGUF arrays are invalid".into(),
                    ));
                }
                let count = usize::try_from(self.u64()?).map_err(|_| {
                    MoefluxError::InvalidFormat("array length does not fit host usize".into())
                })?;
                if count > MAX_ARRAY_ELEMENTS {
                    return Err(MoefluxError::InvalidFormat(format!(
                        "GGUF array length {count} exceeds safety limit"
                    )));
                }
                let mut values = Vec::with_capacity(count.min(1024));
                for _ in 0..count {
                    values.push(self.value(element_type, depth + 1)?);
                }
                GgufValue::Array(values)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.i64()?),
            12 => GgufValue::F64(self.f64()?),
            other => {
                return Err(MoefluxError::Unsupported(format!(
                    "GGUF metadata value type {other}"
                )))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn fixture_bytes(corrupt_len: Option<usize>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&1_u64.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());

        push_string(&mut out, "general.alignment");
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&32_u32.to_le_bytes());
        push_string(&mut out, "general.architecture");
        out.extend_from_slice(&8_u32.to_le_bytes());
        push_string(&mut out, "gptoss");

        push_string(&mut out, "test.mxfp4");
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&32_u64.to_le_bytes());
        out.extend_from_slice(&39_u32.to_le_bytes());
        out.extend_from_slice(&0_u64.to_le_bytes());

        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.push(127);
        out.extend_from_slice(&[0x10; 16]);
        if let Some(len) = corrupt_len {
            out.truncate(len);
        }
        out
    }

    fn write_temp_fixture(bytes: &[u8], name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "moeflux-{name}-{}-{}.gguf",
            std::process::id(),
            bytes.len()
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        path
    }

    #[test]
    fn parses_valid_minimal_mxfp4_gguf() {
        let bytes = fixture_bytes(None);
        let path = write_temp_fixture(&bytes, "valid");
        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(gguf.header().version, 3);
        assert_eq!(gguf.architecture(), Some("gptoss"));
        assert_eq!(gguf.tensors().len(), 1);
        let tensor = &gguf.tensors()[0];
        assert_eq!(tensor.name, "test.mxfp4");
        assert_eq!(tensor.quant_type, QuantType::Mxfp4);
        assert_eq!(tensor.element_count, 32);
        assert_eq!(tensor.byte_len, 17);
        assert_eq!(gguf.tensor_bytes(tensor).unwrap().len(), 17);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn rejects_truncated_tensor_data() {
        let bytes = fixture_bytes(Some(40));
        let path = write_temp_fixture(&bytes, "truncated");
        let err = GgufFile::open(&path).unwrap_err().to_string();
        assert!(
            err.contains("beyond file length") || err.contains("unexpected end"),
            "{err}"
        );
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = fixture_bytes(None);
        bytes[0] = b'X';
        let path = write_temp_fixture(&bytes, "badmagic");
        let err = GgufFile::open(&path).unwrap_err().to_string();
        assert!(err.contains("bad GGUF magic"), "{err}");
        std::fs::remove_file(path).ok();
    }
}
