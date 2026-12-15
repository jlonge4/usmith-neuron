//! Tokenizers: HuggingFace `tokenizer.json` for real models, bytes for toys.

use anyhow::{Result, anyhow};

pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<i32>>;
    fn decode(&self, ids: &[i32]) -> Result<String>;
    /// Encode user data: special-token strings in `text` are ordinary text, not control tokens (the chat
    /// renderer's anti-injection rule). Default: `encode`.
    fn encode_data(&self, text: &str) -> Result<Vec<i32>> {
        self.encode(text)
    }
    /// The id of a special token such as `<|im_start|>`, if the vocabulary has it.
    fn token_id(&self, _token: &str) -> Option<i32> {
        None
    }
}

/// Same mapping as `usmith.runtime.server.ByteTokenizer`.
pub struct ByteTokenizer {
    pub vocab: usize,
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let v: Vec<i32> = text.bytes().map(|b| (b as usize % self.vocab) as i32).collect();
        Ok(if v.is_empty() { vec![0] } else { v })
    }
    fn decode(&self, ids: &[i32]) -> Result<String> {
        Ok(ids.iter().map(|&i| char::from(32 + (i.rem_euclid(95)) as u8)).collect())
    }
}

/// The tokenizer, and a copy that encodes special-token strings as plain text (`encode_data`).
pub struct HfTokenizer(tokenizers::Tokenizer, tokenizers::Tokenizer);

impl HfTokenizer {
    pub fn from_file(path: &str) -> Result<Self> {
        let t = tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow!("loading {path}: {e}"))?;
        let mut data = t.clone();
        data.set_encode_special_tokens(true);
        Ok(HfTokenizer(t, data))
    }
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?;
        Ok(enc.get_ids().iter().map(|&i| i as i32).collect())
    }
    fn decode(&self, ids: &[i32]) -> Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.0.decode(&ids, true).map_err(|e| anyhow!("decode: {e}"))
    }
    fn encode_data(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self.1.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?;
        Ok(enc.get_ids().iter().map(|&i| i as i32).collect())
    }
    fn token_id(&self, token: &str) -> Option<i32> {
        self.0.token_to_id(token).map(|i| i as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_matches_python() {
        let t = ByteTokenizer { vocab: 512 };
        assert_eq!(t.encode("hi").unwrap(), vec![104, 105]);
        assert_eq!(t.encode("").unwrap(), vec![0]);
        // python: "".join(chr(32 + (i % 95)) for i in [0, 94, 95, 200]) == " ~ *"
        assert_eq!(t.decode(&[0, 94, 95, 200]).unwrap(), " ~ *");
    }
}
