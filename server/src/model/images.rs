//! Scales images in a provider request down to sizes every provider accepts.
//!
//! Anthropic rejects a whole request when any image edge exceeds 8000 px, and
//! lowers that to 2000 px once a request carries more than 20 images. Images in
//! history are resent on every call, so one oversized screenshot would otherwise
//! break the conversation for good.
use std::io::Cursor;

use image::{
    codecs::jpeg::JpegEncoder, imageops::FilterType, DynamicImage, ImageFormat, ImageReader,
};

use super::{ContentPart, ProjectedContent, ProjectedMessage};

const MAX_EDGE: u32 = 8000;
const MANY_IMAGES: usize = 20;
const MAX_EDGE_MANY: u32 = 2000;
const JPEG_QUALITY: u8 = 85;

pub(crate) fn fit_images(history: &mut [ProjectedMessage]) {
    let count = history
        .iter()
        .map(|m| image_parts(&m.content).count())
        .sum::<usize>();
    let limit = if count > MANY_IMAGES {
        MAX_EDGE_MANY
    } else {
        MAX_EDGE
    };
    for message in history {
        let parts = match &mut message.content {
            ProjectedContent::Parts(parts) => parts,
            ProjectedContent::ToolResult(result) => &mut result.provider_parts,
            ProjectedContent::Assistant { .. } => continue,
        };
        for part in parts {
            if let ContentPart::Image { mime_type, data } = part {
                if let Some((mime, scaled)) = scale_down(data, limit) {
                    *mime_type = mime;
                    *data = scaled;
                }
            }
        }
    }
}

fn image_parts(content: &ProjectedContent) -> impl Iterator<Item = &ContentPart> {
    let parts: &[ContentPart] = match content {
        ProjectedContent::Parts(parts) => parts,
        ProjectedContent::ToolResult(result) => &result.provider_parts,
        ProjectedContent::Assistant { .. } => &[],
    };
    parts
        .iter()
        .filter(|p| matches!(p, ContentPart::Image { .. }))
}

/// Returns the re-encoded image when it is larger than `limit`; `None` when it
/// already fits or cannot be decoded (the provider then reports it as before).
fn scale_down(data: &[u8], limit: u32) -> Option<(String, Vec<u8>)> {
    let reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .ok()?;
    let format = reader.format()?;
    let (width, height) = reader.into_dimensions().ok()?;
    if width.max(height) <= limit {
        return None;
    }
    let (w, h) = fit(width, height, limit);
    let img = image::load_from_memory_with_format(data, format).ok()?;
    let scaled = img.resize_exact(w, h, FilterType::CatmullRom);
    let mut out = Cursor::new(Vec::new());
    if format == ImageFormat::Jpeg {
        let encoder = JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY);
        DynamicImage::ImageRgb8(scaled.to_rgb8())
            .write_with_encoder(encoder)
            .ok()?;
        Some(("image/jpeg".into(), out.into_inner()))
    } else {
        scaled.write_to(&mut out, ImageFormat::Png).ok()?;
        Some(("image/png".into(), out.into_inner()))
    }
}

/// Keeps the aspect ratio with the longest edge at `limit`.
fn fit(width: u32, height: u32, limit: u32) -> (u32, u32) {
    let scale = |edge: u32, longest: u32| {
        ((edge as f64 * limit as f64 / longest as f64).round() as u32).max(1)
    };
    if width >= height {
        (limit, scale(height, width))
    } else {
        (scale(width, height), limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ProjectedContent, ProjectedMessage, Role, ToolResultContent};
    use std::io::Cursor;

    fn encode(width: u32, height: u32, format: image::ImageFormat) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(width, height, image::Rgb([200, 120, 40]));
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, format)
            .unwrap();
        out.into_inner()
    }

    fn png(width: u32, height: u32) -> ContentPart {
        ContentPart::Image {
            mime_type: "image/png".into(),
            data: encode(width, height, image::ImageFormat::Png),
        }
    }

    fn user(parts: Vec<ContentPart>) -> ProjectedMessage {
        ProjectedMessage {
            message_id: "m".into(),
            role: Role::User,
            content: ProjectedContent::Parts(parts),
        }
    }

    fn images(history: &[ProjectedMessage]) -> Vec<(String, u32, u32)> {
        let mut out = Vec::new();
        for message in history {
            let parts = match &message.content {
                ProjectedContent::Parts(parts) => parts,
                ProjectedContent::ToolResult(result) => &result.provider_parts,
                ProjectedContent::Assistant { .. } => continue,
            };
            for part in parts {
                if let ContentPart::Image { mime_type, data } = part {
                    let img = image::load_from_memory(data).unwrap();
                    out.push((mime_type.clone(), img.width(), img.height()));
                }
            }
        }
        out
    }

    #[test]
    fn oversized_image_is_scaled_to_the_provider_limit() {
        let mut history = vec![user(vec![
            ContentPart::Text {
                text: "look".into(),
            },
            png(9000, 300),
        ])];
        fit_images(&mut history);
        assert_eq!(images(&history), vec![("image/png".into(), 8000, 267)]);
    }

    #[test]
    fn more_than_twenty_images_use_the_smaller_limit() {
        let mut history = vec![user((0..21).map(|_| png(2500, 100)).collect())];
        fit_images(&mut history);
        assert!(images(&history)
            .iter()
            .all(|(_, w, h)| *w == 2000 && *h == 80));
    }

    #[test]
    fn images_within_limits_are_left_byte_for_byte() {
        let original = png(1200, 800);
        let mut history = vec![user(vec![original.clone()])];
        fit_images(&mut history);
        assert_eq!(history[0].content, ProjectedContent::Parts(vec![original]));
    }

    #[test]
    fn tool_result_images_are_scaled_too() {
        let result = ToolResultContent {
            call_id: "c".into(),
            name: "read_file".into(),
            content: "shot.png".into(),
            is_error: false,
            image: None,
            provider_parts: vec![
                ContentPart::Text {
                    text: "shot.png".into(),
                },
                png(300, 12000),
            ],
        };
        let mut history = vec![ProjectedMessage {
            message_id: "t".into(),
            role: Role::Tool,
            content: ProjectedContent::ToolResult(result),
        }];
        fit_images(&mut history);
        assert_eq!(images(&history), vec![("image/png".into(), 200, 8000)]);
    }

    #[test]
    fn jpeg_stays_jpeg_and_other_formats_become_png() {
        let jpeg = ContentPart::Image {
            mime_type: "image/jpeg".into(),
            data: encode(8500, 100, image::ImageFormat::Jpeg),
        };
        let gif = ContentPart::Image {
            mime_type: "image/gif".into(),
            data: encode(8500, 100, image::ImageFormat::Gif),
        };
        let mut history = vec![user(vec![jpeg, gif])];
        fit_images(&mut history);
        let found = images(&history);
        assert_eq!(found[0].0, "image/jpeg");
        assert_eq!(found[1].0, "image/png");
        assert!(found.iter().all(|(_, w, _)| *w == 8000));
    }

    #[test]
    fn undecodable_images_pass_through_unchanged() {
        let broken = ContentPart::Image {
            mime_type: "image/png".into(),
            data: vec![1, 2, 3],
        };
        let mut history = vec![user(vec![broken.clone()])];
        fit_images(&mut history);
        assert_eq!(history[0].content, ProjectedContent::Parts(vec![broken]));
    }
}
