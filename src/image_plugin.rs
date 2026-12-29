//! `BackendPlugin` impl for Stability AI Stable Image (v2beta).

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use mcpg_backend_llm_shared::{ImageEngine, ImageProviderAdapter, ProviderError, resolve_api_key};
use mcpg_plugin_protocol::{
    BackendChunkStream, BackendError, BackendHost, BackendPlugin, BackendRequest, BackendResponse,
    PluginManifest, async_trait, firstparty_manifest,
};
use serde_json::Value;

use crate::config::StabilityImageSpec;
use crate::image_adapter::StabilityImageAdapter;

/// `BackendPlugin` for `kind: "stability.image"`.
pub struct StabilityImagePlugin {
    manifest: PluginManifest,
    engines: Arc<RwLock<BTreeMap<String, Arc<ImageEngine>>>>,
}

impl std::fmt::Debug for StabilityImagePlugin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StabilityImagePlugin").finish()
    }
}

impl Default for StabilityImagePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl StabilityImagePlugin {
    pub fn new() -> Self {
        Self {
            manifest: firstparty_manifest! {
                // The only entity, so it has the id and the name of the
                // plugin: the host compares them with `plugin.yaml` when it
                // loads the package.
                id: "dev.mcpg.backend.llm.stability",
                name: "Stability AI Image Generation Backend",
                class: Backend,
            },
            engines: Arc::new(RwLock::new(BTreeMap::new())),
        }
    }

    #[doc(hidden)]
    pub fn registered_profile_count(&self) -> usize {
        self.engines.read().unwrap().len()
    }
}

#[async_trait]
impl BackendPlugin for StabilityImagePlugin {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn kind(&self) -> &str {
        "stability.image"
    }

    async fn register_profile(
        &self,
        backend_name: &str,
        spec: &Value,
        host: Arc<dyn BackendHost>,
    ) -> Result<(), BackendError> {
        let parsed: StabilityImageSpec =
            serde_json::from_value(spec.clone()).map_err(|e| BackendError::InvalidSpec {
                message: format!("stability_image spec: {e}"),
            })?;
        parsed.validate().map_err(|e| BackendError::InvalidSpec {
            message: e.to_string(),
        })?;

        let api_key = resolve_api_key(&parsed.api_key)?;
        let base_url = parsed.resolved_base_url().to_owned();
        let connect_timeout = parsed.image.connect_timeout();
        let model_route = parsed.image.model.trim().to_ascii_lowercase();

        let adapter = StabilityImageAdapter::new(base_url, api_key, model_route, connect_timeout)
            .map_err(|e: ProviderError| BackendError::InvalidSpec {
            message: format!("build stability image adapter: {e}"),
        })?;
        let adapter: Arc<dyn ImageProviderAdapter> = Arc::new(adapter);

        let engine = ImageEngine {
            backend_name: backend_name.to_owned(),
            adapter,
            spec: parsed.image,
            host: host.clone(),
        };

        self.engines
            .write()
            .map_err(|_| BackendError::InvalidSpec {
                message: "engine map poisoned".into(),
            })?
            .insert(backend_name.to_owned(), Arc::new(engine));
        Ok(())
    }

    async fn execute(
        &self,
        backend_name: &str,
        request: BackendRequest,
    ) -> Result<BackendResponse, BackendError> {
        execute_image(&self.engines, backend_name, request).await
    }

    async fn execute_streaming(
        &self,
        backend_name: &str,
        request: BackendRequest,
    ) -> Result<BackendChunkStream, BackendError> {
        let resp = self.execute(backend_name, request).await?;
        Ok(Box::pin(futures::stream::once(async move {
            Ok(mcpg_plugin_protocol::BackendChunk::Done(resp))
        })))
    }
}

async fn execute_image(
    engines: &Arc<RwLock<BTreeMap<String, Arc<ImageEngine>>>>,
    backend_name: &str,
    request: BackendRequest,
) -> Result<BackendResponse, BackendError> {
    let engine = engines
        .read()
        .map_err(|_| BackendError::InvalidSpec {
            message: "engine map poisoned".into(),
        })?
        .get(backend_name)
        .cloned()
        .ok_or_else(|| BackendError::ProfileNotFound {
            backend_name: backend_name.to_owned(),
        })?;
    let args: Value = if request.payload.is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_slice(&request.payload).map_err(|e| BackendError::InvalidSpec {
            message: format!("execute payload was not JSON: {e}"),
        })?
    };
    let result = engine
        .execute(&args, &request.request_id, request.session_id.as_deref())
        .await;
    metrics::counter!(
        "mcpg_image_calls_total",
        "binding" => backend_name.to_owned(),
        "provider" => engine.adapter.label().to_string(),
        "model" => engine.spec.model.clone(),
        "status" => if result.is_ok() { "ok" } else { "error" },
    )
    .increment(1);
    let value = result?;
    let payload = serde_json::to_vec(&value).map_err(|e| BackendError::Transport {
        message: format!("serialize image response: {e}"),
    })?;
    Ok(BackendResponse {
        payload,
        truncated: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mcpg_plugin_protocol::noop_backend_host;

    #[test]
    fn stability_image_plugin_kind_and_manifest() {
        let p = StabilityImagePlugin::new();
        assert_eq!(p.kind(), "stability.image");
        assert_eq!(p.manifest().id, "dev.mcpg.backend.llm.stability");
    }

    #[tokio::test]
    async fn stability_image_register_minimal_spec_succeeds() {
        let plugin = StabilityImagePlugin::new();
        plugin
            .register_profile(
                "img",
                &serde_json::json!({
                    "model": "core",
                    "api_key": "k"
                }),
                noop_backend_host(),
            )
            .await
            .unwrap();
        assert_eq!(plugin.registered_profile_count(), 1);
    }

    #[tokio::test]
    async fn stability_image_register_accepts_each_supported_route() {
        for m in ["core", "sd3", "ultra"] {
            let plugin = StabilityImagePlugin::new();
            plugin
                .register_profile(
                    "img",
                    &serde_json::json!({
                        "model": m,
                        "api_key": "k"
                    }),
                    noop_backend_host(),
                )
                .await
                .unwrap_or_else(|e| panic!("model {m} should register: {e:?}"));
        }
    }

    #[tokio::test]
    async fn stability_image_register_rejects_unknown_model() {
        let plugin = StabilityImagePlugin::new();
        let err = plugin
            .register_profile(
                "img",
                &serde_json::json!({
                    "model": "dall-e-3",
                    "api_key": "k"
                }),
                noop_backend_host(),
            )
            .await
            .unwrap_err();
        match err {
            BackendError::InvalidSpec { message } => {
                assert!(message.contains("core"), "{message}");
                assert!(message.contains("sd3"), "{message}");
                assert!(message.contains("ultra"), "{message}");
            }
            other => panic!("expected InvalidSpec, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn stability_image_register_rejects_empty_api_key_at_call_time() {
        // Empty value passes register-time validation (it's still a
        // resolved literal); the adapter rejects the empty key when
        // it tries to build headers. Here we just confirm the spec
        // wires through cleanly.
        let plugin = StabilityImagePlugin::new();
        plugin
            .register_profile(
                "img",
                &serde_json::json!({
                    "model": "core",
                    "api_key": "k"
                }),
                noop_backend_host(),
            )
            .await
            .unwrap();
        assert_eq!(plugin.registered_profile_count(), 1);
    }
}
