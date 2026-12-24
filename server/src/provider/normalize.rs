//! Normalizes every provider request: tool call ids and image sizes.
use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use crate::model::{fit_images, normalize_provider_tool_call_ids, ModelInvocation};

use super::{Provider, ProviderStream};

pub(super) struct NormalizedProvider {
    inner: Arc<dyn Provider>,
}

impl NormalizedProvider {
    pub(super) fn new(inner: Arc<dyn Provider>) -> Self {
        Self { inner }
    }
}

impl Provider for NormalizedProvider {
    fn stream(
        &self,
        mut invocation: ModelInvocation,
        cancellation: CancellationToken,
    ) -> ProviderStream {
        normalize_provider_tool_call_ids(&mut invocation.request.history);
        fit_images(&mut invocation.request.history);
        self.inner.stream(invocation, cancellation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        ContentPart, ModelRequest, ModelSpec, ProjectedContent, ProjectedMessage, PromptSpec, Role,
    };
    use std::sync::Mutex;

    #[derive(Default)]
    struct Capture(Mutex<Option<ModelInvocation>>);

    impl Provider for Capture {
        fn stream(&self, invocation: ModelInvocation, _: CancellationToken) -> ProviderStream {
            *self.0.lock().unwrap() = Some(invocation);
            Box::pin(futures_util::stream::empty())
        }
    }

    #[test]
    fn oversized_history_images_are_scaled_before_the_provider_sees_them() {
        let img = image::RgbImage::new(9000, 10);
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let invocation = ModelInvocation {
            call_id: "call".into(),
            run_id: "run".into(),
            conversation_id: "conversation".into(),
            provider_call_index: 0,
            request: ModelRequest {
                prompt: PromptSpec {
                    instructions: String::new(),
                    tools: Vec::new(),
                },
                model: ModelSpec::new("model"),
                history: vec![ProjectedMessage {
                    message_id: "m".into(),
                    role: Role::User,
                    content: ProjectedContent::Parts(vec![ContentPart::Image {
                        mime_type: "image/png".into(),
                        data: png.into_inner(),
                    }]),
                }],
            },
        };
        let inner = Arc::new(Capture::default());
        let _ = NormalizedProvider::new(inner.clone()).stream(invocation, CancellationToken::new());
        let seen = inner.0.lock().unwrap().take().unwrap();
        let ProjectedContent::Parts(parts) = &seen.request.history[0].content else {
            panic!("expected parts");
        };
        let ContentPart::Image { data, .. } = &parts[0] else {
            panic!("expected image");
        };
        assert_eq!(image::load_from_memory(data).unwrap().width(), 8000);
    }
}
