//! Thin Fiat-Shamir transcript helper backed by `sha2::Sha256` (RustCrypto)
//! for deterministic intake challenges and standalone algebraic tests.
//! Cryptographic polynomial commitments and NARG proofs use `provekit-whir`
//! and `provekit-spongefish` directly rather than bespoke hash or PCS code.

use ark_ff::PrimeField;
use sha2::{Digest, Sha256};

/// SHA-256 with a count of the compression-function calls it makes.
struct Hasher {
    inner: Sha256,
    len: u64,
}
impl Hasher {
    fn new() -> Self {
        Self {
            inner: Sha256::new(),
            len: 0,
        }
    }
    fn update(&mut self, data: impl AsRef<[u8]>) {
        self.len += data.as_ref().len() as u64;
        self.inner.update(data);
    }
    // Padding appends one byte and the 64-bit length before the last block boundary.
    fn finalize(self, compressions: &mut u64) -> [u8; 32] {
        *compressions += (self.len + 9).div_ceil(64);
        self.inner.finalize().into()
    }
}

#[derive(Clone)]
pub struct Transcript {
    state: [u8; 32],
    counter: u64,
    compressions: u64,
}

impl Transcript {
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Hasher::new();
        h.update(b"femtosecond.transcript.v2:");
        h.update((domain.len() as u64).to_le_bytes());
        h.update(domain);
        let mut compressions = 0;
        Self {
            state: h.finalize(&mut compressions),
            counter: 0,
            compressions,
        }
    }

    /// SHA-256 compression-function calls made by this transcript so far.
    /// This is what a circuit that re-runs the transcript would have to pay for.
    pub fn sha256_compressions(&self) -> u64 {
        self.compressions
    }

    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        let mut h = Hasher::new();
        h.update([0x10]);
        h.update(self.state);
        h.update((label.len() as u64).to_le_bytes());
        h.update(label);
        h.update((data.len() as u64).to_le_bytes());
        h.update(data);
        self.state = h.finalize(&mut self.compressions);
        self.counter = 0;
    }

    pub fn absorb_u64(&mut self, label: &[u8], v: u64) {
        self.absorb_bytes(label, &v.to_le_bytes());
    }

    pub fn absorb_field<F: PrimeField>(&mut self, label: &[u8], v: &F) {
        let mut buf = Vec::new();
        v.serialize_compressed(&mut buf)
            .expect("in-memory CanonicalSerialize cannot fail");
        self.absorb_bytes(label, &buf);
    }

    pub fn absorb_field_slice<F: PrimeField>(&mut self, label: &[u8], vals: &[F]) {
        let mut h = Hasher::new();
        h.update([0x11]);
        h.update(self.state);
        h.update((label.len() as u64).to_le_bytes());
        h.update(label);
        h.update((vals.len() as u64).to_le_bytes());
        let mut buf = Vec::new();
        for v in vals {
            buf.clear();
            v.serialize_compressed(&mut buf)
                .expect("in-memory CanonicalSerialize cannot fail");
            h.update((buf.len() as u64).to_le_bytes());
            h.update(&buf);
        }
        self.state = h.finalize(&mut self.compressions);
        self.counter = 0;
    }

    pub fn squeeze_raw(&mut self, label: &[u8]) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update([0x20]);
        h.update(self.state);
        h.update(self.counter.to_le_bytes());
        h.update((label.len() as u64).to_le_bytes());
        h.update(label);
        self.counter += 1;
        let out = h.finalize(&mut self.compressions);

        let mut next = Hasher::new();
        next.update([0x21]);
        next.update(self.state);
        next.update(out);
        self.state = next.finalize(&mut self.compressions);
        out
    }

    pub fn squeeze_field<F: PrimeField>(&mut self, label: &[u8]) -> F {
        let b0 = self.squeeze_raw(label);
        let b1 = self.squeeze_raw(label);
        let mut wide = [0u8; 64];
        wide[..32].copy_from_slice(&b0);
        wide[32..].copy_from_slice(&b1);
        F::from_le_bytes_mod_order(&wide)
    }

    pub fn squeeze_pow2_index(&mut self, label: &[u8], bound: usize) -> usize {
        assert!(bound.is_power_of_two());
        let bytes = self.squeeze_raw(label);
        let raw = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        raw & (bound - 1)
    }

    pub fn squeeze_u64_nonzero(&mut self, label: &[u8]) -> u64 {
        loop {
            let bytes = self.squeeze_raw(label);
            let v = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            if v != 0 {
                return v;
            }
        }
    }
}
