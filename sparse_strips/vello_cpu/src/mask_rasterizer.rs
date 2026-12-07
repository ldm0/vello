// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::Level;
use crate::kurbo::{Affine, BezPath};
use crate::peniko::Fill;
use vello_common::geometry::RectU16;
use vello_common::strip::{StripFillSegment, visit_strip_fill_segments};
use vello_common::strip_generator::{StripGenerator, StripStorage};
use vello_common::tile::Tile;

/// Rasterizes a filled path to row-major 8-bit coverage. The strip buffers
/// are reused across calls.
#[derive(Debug)]
pub struct MaskRasterizer {
    level: Level,
    generator: Option<StripGenerator>,
    strips: StripStorage,
}

impl Default for MaskRasterizer {
    fn default() -> Self {
        Self {
            level: Level::try_detect().unwrap_or(Level::baseline()),
            generator: None,
            strips: StripStorage::default(),
        }
    }
}

impl MaskRasterizer {
    /// Overwrite `pixels` with the antialiased coverage of `path`.
    ///
    /// # Panics
    ///
    /// Panics if `pixels` does not contain `width * height` bytes.
    pub fn rasterize(
        &mut self,
        path: &BezPath,
        fill: Fill,
        transform: Affine,
        width: u16,
        height: u16,
        pixels: &mut [u8],
    ) {
        assert_eq!(
            pixels.len(),
            usize::from(width) * usize::from(height),
            "coverage buffer must contain width * height bytes"
        );
        if pixels.is_empty() {
            return;
        }

        let generator = self
            .generator
            .get_or_insert_with(|| StripGenerator::new(width, height, self.level));
        if generator.width() != width || generator.height() != height {
            *generator = StripGenerator::new(width, height, self.level);
        }
        generator.generate_filled_path(path.iter(), fill, transform, None, &mut self.strips, None);

        pixels.fill(0);
        let tile_width = usize::from(Tile::WIDTH);
        let tile_height = usize::from(Tile::HEIGHT);
        let (width_px, height_px) = (usize::from(width), usize::from(height));
        let rows = |segment: StripFillSegment| {
            let x0 = usize::from(segment.tile_x0) * tile_width;
            let x1 = (usize::from(segment.tile_x1) * tile_width).min(width_px);
            let y0 = usize::from(segment.tile_y) * tile_height;
            let y1 = (y0 + tile_height).min(height_px);
            (x0, x1, y0..y1)
        };
        visit_strip_fill_segments(
            &self.strips.strips,
            RectU16::new(
                0,
                0,
                width.div_ceil(Tile::WIDTH),
                height.div_ceil(Tile::HEIGHT),
            ),
            &mut &mut *pixels,
            |pixels, segment| {
                let (x0, x1, ys) = rows(segment.fill);
                let alpha = &self.strips.alphas[segment.alpha_idx as usize..];
                for (column_row, y) in ys.enumerate() {
                    let start = y * width_px;
                    for (column, pixel) in pixels[start + x0..start + x1].iter_mut().enumerate() {
                        *pixel = alpha[column * tile_height + column_row];
                    }
                }
            },
            |pixels, segment| {
                let (x0, x1, ys) = rows(segment);
                for y in ys {
                    let start = y * width_px;
                    pixels[start + x0..start + x1].fill(255);
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kurbo::{RoundedRect, Shape};
    use crate::{Pixmap, RenderContext, Resources};

    #[test]
    fn coverage_matches_a_white_fill() {
        let path = RoundedRect::new(-2.2, 1.7, 25.8, 24.9, 6.4).to_path(0.1);
        let mut rasterizer = MaskRasterizer::default();
        for (width, height) in [(23, 21), (33, 25), (33, 25)] {
            let mut context = RenderContext::new(width, height);
            let transform = Affine::translate((0.3, -0.5));
            context.set_transform(transform);
            context.set_paint(crate::peniko::Color::WHITE);
            context.fill_path(&path);
            context.flush();
            let mut rgba = Pixmap::new(width, height);
            context.render(&mut rgba, &mut Resources::new());

            let mut coverage = alloc::vec![0xff; usize::from(width) * usize::from(height)];
            rasterizer.rasterize(
                &path,
                Fill::NonZero,
                transform,
                width,
                height,
                &mut coverage,
            );
            assert!(
                rgba.data()
                    .iter()
                    .zip(coverage)
                    .all(|(pixel, alpha)| pixel.a == alpha)
            );
        }
    }
}
