// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use alloc::vec::Vec;
use alloc::{collections::BTreeMap, sync::Arc};
use vello_common::{geometry::RectU16, pixmap::Pixmap};

/// Retained effect pixels from one completed recording. The scene owner
/// assigns the same ID only to effects with identical raster inputs.
#[derive(Debug, Default)]
pub struct RetainedFilterOutputs {
    pub(crate) layers: BTreeMap<u64, (RectU16, Arc<Pixmap>)>,
    mode: Option<crate::RenderMode>,
    reused: usize,
}

impl RetainedFilterOutputs {
    /// Number of filter layers reused during the last recording.
    pub fn reused(&self) -> usize {
        self.reused
    }

    /// Bytes of filter output pixels retained from the last recording.
    pub fn retained_bytes(&self) -> usize {
        self.layers
            .values()
            .map(|(_, layer)| usize::from(layer.width()) * usize::from(layer.height()) * 4)
            .sum()
    }

    pub(crate) fn begin_recording(&mut self, mode: crate::RenderMode) {
        self.reused = 0;
        if self.mode != Some(mode) {
            self.layers.clear();
            self.mode = Some(mode);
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
