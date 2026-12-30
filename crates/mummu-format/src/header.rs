//! Fixed 80-byte binary header for single-file `.mummu` v2 artifacts.

use thiserror::Error;

/// Eight-byte magic prefix identifying a `.mummu` binary container.
pub const MAGIC: [u8; 8] = *b"MUMMU\0\0\0";

/// Current binary format version (v2: single-file, kind-less `MoE^2`, zero `header.gguf`).
pub const FORMAT_VERSION: u32 = 2;

/// Fixed size of the binary header in bytes.
pub const HEADER_SIZE: usize = 80;

/// Page alignment (4 KiB) for the zero-copy `mmap` payload region.
pub const PAGE_ALIGN: u64 = 4096;

/// Cache-line / SIMD alignment (64 bytes) for individual slices inside the payload.
pub const CACHE_ALIGN: u64 = 64;

/// Errors returned while decoding or validating a `.mummu` header.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum HeaderError {
    #[error("file too short for .mummu header: expected at least {HEADER_SIZE} bytes, got {0}")]
    TooShort(usize),
    #[error("invalid .mummu magic bytes")]
    BadMagic,
    #[error("unsupported .mummu format version {0} (expected {FORMAT_VERSION})")]
    UnsupportedVersion(u32),
    #[error("payload offset {0} is not aligned to {PAGE_ALIGN} bytes")]
    UnalignedPayload(u64),
    #[error("manifest region [{offset}..{end}) overlaps payload starting at {payload_offset}")]
    ManifestOverlapsPayload { offset: u64, end: u64, payload_offset: u64 },
}

/// Fixed-layout little-endian header at byte 0 of every `.mummu` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub version: u32,
    pub flags: u32,
    pub manifest_offset: u64,
    pub manifest_len: u64,
    pub payload_offset: u64,
    pub payload_len: u64,
    /// SHA-256 content ID over `(manifest_bytes || payload_bytes)`.
    pub content_id: [u8; 32],
}

impl Header {
    /// Encode this header into its fixed 80-byte little-endian representation.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut out = [0u8; HEADER_SIZE];
        out[0..8].copy_from_slice(&MAGIC);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..24].copy_from_slice(&self.manifest_offset.to_le_bytes());
        out[24..32].copy_from_slice(&self.manifest_len.to_le_bytes());
        out[32..40].copy_from_slice(&self.payload_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.payload_len.to_le_bytes());
        out[48..HEADER_SIZE].copy_from_slice(&self.content_id);
        out
    }

    /// Decode and validate a header from the leading bytes of a `.mummu` file.
    ///
    /// # Errors
    /// Returns [`HeaderError`] if the slice is truncated, magic/version do not match,
    /// or alignment/bounds invariants are violated.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HeaderError> {
        if bytes.len() < HEADER_SIZE {
            return Err(HeaderError::TooShort(bytes.len()));
        }
        if bytes[0..8] != MAGIC {
            return Err(HeaderError::BadMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != FORMAT_VERSION {
            return Err(HeaderError::UnsupportedVersion(version));
        }
        let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let manifest_offset = u64::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23]]);
        let manifest_len = u64::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31]]);
        let payload_offset = u64::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39]]);
        let payload_len = u64::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47]]);
        let mut content_id = [0u8; 32];
        content_id.copy_from_slice(&bytes[48..HEADER_SIZE]);

        if !payload_offset.is_multiple_of(PAGE_ALIGN) {
            return Err(HeaderError::UnalignedPayload(payload_offset));
        }
        let manifest_end = manifest_offset.saturating_add(manifest_len);
        if manifest_offset < HEADER_SIZE as u64 || manifest_end > payload_offset {
            return Err(HeaderError::ManifestOverlapsPayload {
                offset: manifest_offset,
                end: manifest_end,
                payload_offset,
            });
        }

        Ok(Self {
            version,
            flags,
            manifest_offset,
            manifest_len,
            payload_offset,
            payload_len,
            content_id,
        })
    }
}

/// Round `value` up to the next multiple of `align` (must be a non-zero power of two).
#[must_use]
pub const fn align_up(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (value + (align - 1)) & !(align - 1)
}
