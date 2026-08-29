//! The embedding model — `TaylorAI/bge-micro-v2`, run locally through candle.
//!
//! Local rather than through a provider for one structural reason: a store
//! configured for `Provider::Anthropic` has nowhere to send an embed request,
//! because Anthropic doesn't offer an embeddings endpoint. Routing this
//! through `knowledge-agent` would mean `ProviderConfig` growing a second
//! provider that disagrees with the first about who you're paying. A local
//! model sidesteps that entirely — no key, no rate limit, and none of
//! `send_with_retry`'s 429 machinery applies.
//!
//! Not `lancedb`'s own `sentence-transformers` feature, which does almost
//! exactly this, because its builder hardcodes
//! `format!("sentence-transformers/{model}")` and bge-micro-v2 lives under
//! `TaylorAI/`. The model is unreachable through it.

use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config, DTYPE};
use hf_hub::HFClient;
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

use crate::EmbedError;

pub const REPO_OWNER: &str = "TaylorAI";
pub const REPO_NAME: &str = "bge-micro-v2";

/// Output width, from the model's `config.json` (`hidden_size: 384`).
///
/// A constant rather than a probe at load time because the Arrow schema
/// needs it before any text has been embedded — a `FixedSizeList` has to
/// declare its width when the table is created. If the model is ever
/// swapped, this and the stored vectors move together or not at all.
pub const DIMS: usize = 384;

/// The model's `max_position_embeddings`. Claims are one or two sentences
/// and come nowhere near it, but a pathological one truncates rather than
/// failing the whole batch.
const MAX_TOKENS: usize = 512;

/// A loaded bge-micro-v2. Cheap to call, expensive to build — `load` fetches
/// weights over the network on a cold cache, so callers hold one for the
/// life of an ingestion rather than making one per cue.
pub struct Embedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
}

impl Embedder {
    /// Fetches weights (cached by `hf-hub` under `HF_HOME`, so this is a
    /// no-op after the first run) and loads the model onto the CPU.
    ///
    /// Async because `hf-hub` 1.0's download API is, and because everything
    /// that calls into this crate is already inside the CLI's tokio runtime.
    /// A sync facade here would have to `block_on` from inside a runtime
    /// thread, which panics rather than blocking.
    pub async fn load() -> Result<Self, EmbedError> {
        let client = HFClient::new()?;
        let repo = client.model(REPO_OWNER, REPO_NAME);

        let config_path = repo.download_file().filename("config.json").send().await?;
        let tokenizer_path = repo.download_file().filename("tokenizer.json").send().await?;
        // safetensors, not pytorch_model.bin: candle mmaps the former and
        // can't read the latter. Both are present in this repo.
        let weights_path = repo.download_file().filename("model.safetensors").send().await?;

        let config: Config = serde_json::from_str(&std::fs::read_to_string(config_path)?)?;

        let mut tokenizer =
            Tokenizer::from_file(tokenizer_path).map_err(|e| EmbedError::Tokenizer(e.to_string()))?;
        // Pad to the longest item in the batch so a batch is one tensor.
        // The padding is then masked back out in `embed` — see there.
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        }));
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: MAX_TOKENS,
                ..Default::default()
            }))
            .map_err(|e| EmbedError::Tokenizer(e.to_string()))?;

        let device = Device::Cpu;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DTYPE, &device)? };
        let model = BertModel::load(vb, &config)?;

        Ok(Self { model, tokenizer, device })
    }

    /// Embeds a batch, returning one `DIMS`-long unit vector per input in
    /// the order given.
    ///
    /// Pooling is **mean over real tokens**, which is what this model wants:
    /// its `1_Pooling/config.json` sets `pooling_mode_mean_tokens: true` and
    /// `pooling_mode_cls_token: false`. That is worth stating because the
    /// BGE family it's distilled from documents CLS pooling — following the
    /// parent's convention here would silently degrade every vector rather
    /// than fail.
    ///
    /// The mean is weighted by the attention mask, so padding contributes
    /// nothing. Dividing by the padded sequence length instead — which is
    /// what a naive `sum(1) / n_tokens` does — makes a short claim's vector
    /// depend on the longest claim that happened to share its batch, so the
    /// same cue embeds differently depending on who it was ingested with.
    pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| EmbedError::Tokenizer(e.to_string()))?;

        let ids: Vec<u32> = encodings.iter().flat_map(|e| e.get_ids().to_vec()).collect();
        let mask: Vec<u32> =
            encodings.iter().flat_map(|e| e.get_attention_mask().to_vec()).collect();
        let (rows, cols) = (encodings.len(), encodings[0].get_ids().len());

        let input_ids = Tensor::from_vec(ids, (rows, cols), &self.device)?;
        let attention_mask = Tensor::from_vec(mask, (rows, cols), &self.device)?;
        let token_type_ids = input_ids.zeros_like()?;

        // (rows, cols, DIMS)
        let hidden = self.model.forward(&input_ids, &token_type_ids, Some(&attention_mask))?;

        // Mask out the padding before summing, then divide by the count of
        // real tokens rather than by `cols`.
        let mask_f = attention_mask.to_dtype(DTYPE)?.unsqueeze(2)?;
        let summed = hidden.broadcast_mul(&mask_f)?.sum(1)?;
        let counts = mask_f.sum(1)?;
        let pooled = summed.broadcast_div(&counts)?;

        // L2 normalize, so a dot product is a cosine and LanceDB's cosine
        // metric agrees with whatever a caller computes by hand.
        let norms = pooled.sqr()?.sum_keepdim(1)?.sqrt()?;
        let normalized = pooled.broadcast_div(&norms)?;

        Ok(normalized.to_vec2::<f32>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// Ignored by default: downloads ~70MB of weights on a cold cache and
    /// needs a network, neither of which belongs in the default suite. Run
    /// with `cargo test -- --ignored` when touching anything in this file.
    #[tokio::test]
    #[ignore = "downloads model weights"]
    async fn the_model_embeds_and_puts_related_claims_closer_than_unrelated_ones() {
        let embedder = Embedder::load().await.expect("model loads");

        let vectors = embedder
            .embed(&[
                "the connection pool was hardcoded to 20",
                "we capped the database connection pool at twenty",
                "the marketing site uses a serif typeface",
            ])
            .expect("embeds");

        assert_eq!(vectors.len(), 3);
        for v in &vectors {
            assert_eq!(v.len(), DIMS);
            let norm = cosine(v, v).sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "vectors must be unit length, got {norm}");
        }

        // The actual claim being made: pooling and normalization produce a
        // space where paraphrase beats topic change. A wrong pooling mode
        // still yields unit vectors, so the norm check above would pass
        // while this one wouldn't.
        let paraphrase = cosine(&vectors[0], &vectors[1]);
        let unrelated = cosine(&vectors[0], &vectors[2]);
        assert!(
            paraphrase > unrelated,
            "paraphrase similarity {paraphrase} should beat unrelated {unrelated}"
        );
    }
}
