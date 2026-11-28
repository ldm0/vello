// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use alloc::vec::Vec;
use alloc::{collections::BTreeMap, sync::Arc};
use vello_common::{geometry::RectU16, pixmap::Pixmap};

/// Effect pixels retained across recordings under a caller-supplied byte limit.
/// Reuse an identity only when all its raster inputs are identical.
#[derive(Debug, Default)]
pub struct RetainedFilterOutputs {
    layers: BTreeMap<u64, (RectU16, Arc<Pixmap>)>,
    byte_limit: usize,
    retained_bytes: usize,
    mode: Option<crate::RenderMode>,
    reused: usize,
}

impl RetainedFilterOutputs {
    /// Set the limit on pixels that persist after rendering. The default
    /// limit of zero disables retention. Shrinking the limit releases old
    /// pixels if their total exceeds the new limit.
    pub fn set_byte_limit(&mut self, byte_limit: usize) {
        self.byte_limit = byte_limit;
        if self.retained_bytes > byte_limit {
            self.clear_layers();
        }
    }

    /// Number of filter layers reused during the last recording.
    pub fn reused(&self) -> usize {
        self.reused
    }

    /// Bytes of filter output pixels retained from the last recording.
    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    pub(crate) fn begin_recording(&mut self, mode: crate::RenderMode) {
        self.reused = 0;
        if self.mode != Some(mode) {
            self.clear_layers();
            self.mode = Some(mode);
        }
    }

    pub(crate) fn take_previous_layers(&mut self) -> BTreeMap<u64, (RectU16, Arc<Pixmap>)> {
        self.retained_bytes = 0;
        core::mem::take(&mut self.layers)
    }

    pub(crate) fn clear_layers(&mut self) {
        self.layers.clear();
        self.retained_bytes = 0;
    }

    pub(crate) fn store(&mut self, identity: u64, bounds: RectU16, pixels: Arc<Pixmap>) {
        fn pixel_bytes(pixmap: &Pixmap) -> usize {
            usize::from(pixmap.width())
                .saturating_mul(usize::from(pixmap.height()))
                .saturating_mul(4)
        }

        if let Some((_, old)) = self.layers.remove(&identity) {
            self.retained_bytes -= pixel_bytes(&old);
        }
        let bytes = pixel_bytes(&pixels);
        if bytes <= self.byte_limit - self.retained_bytes {
            self.retained_bytes += bytes;
            self.layers.insert(identity, (bounds, pixels));
        }
    }

    pub(crate) fn reused_layer(&mut self) {
        self.reused += 1;
    }
}

#[derive(Debug, Default)]
pub(crate) struct FilterContext {
    /// The rendered pixmaps for each filter layer.
    layers: Vec<Option<Arc<Pixmap>>>,
    scratch: ScratchBuffer,
}

impl FilterContext {
    pub(crate) fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| None).collect(),
            scratch: ScratchBuffer::new(),
        }
    }

    pub(crate) fn release_scratch(&mut self) {
        self.scratch = ScratchBuffer::new();
    }

    pub(crate) fn scratch(&mut self) -> &mut ScratchBuffer {
        &mut self.scratch
    }

    pub(crate) fn set_layer(&mut self, id: usize, pixmap: Pixmap) {
        if id >= self.layers.len() {
            self.layers.resize_with(id + 1, || None);
        }
        self.layers[id] = Some(Arc::new(pixmap));
    }

    pub(crate) fn set_shared_layer(&mut self, id: usize, pixmap: Arc<Pixmap>) {
        self.layers[id] = Some(pixmap);
    }

    pub(crate) fn filter_layer(&self, id: usize) -> Option<Arc<Pixmap>> {
        self.layers.get(id).and_then(Option::as_ref).cloned()
    }
}

#[derive(Debug, Default)]
pub(crate) struct ScratchBuffer {
    scratch_buffer: Option<Pixmap>,
}

impl ScratchBuffer {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn get_scratch_buffer(&mut self, width: u16, height: u16) -> &mut Pixmap {
        match &mut self.scratch_buffer {
            None => {
                self.scratch_buffer = Some(Pixmap::new(width, height));
            }
            Some(buf) if buf.width() < width || buf.height() < height => {
                buf.resize(width, height);
            }
            Some(_) => {}
        }

        self.scratch_buffer.as_mut().unwrap()
    }
}
