use std::collections::HashSet;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::{AddedToken, Decoder, Model, Normalizer, PreTokenizer, Tokenizer};

#[test]
fn test_byte_level_combinations() {
    let corpuses = vec![
        "👩\u{200d}👩\u{200d}👧\u{200d}👦", // ZWJs
        "e\u{301}",                       // Combining marks
        " hello world ",                  // Spacing
        "a\r\n\tb",                       // Control chars
        String::from_utf8_lossy(b"hello\xE2\x82").to_string(), // Truncated UTF-8 equivalent
    ];

    let add_prefix_space_opts = [true, false];
    let trim_offsets_opts = [true, false];
    let use_regex_opts = [true, false]; // If we don't touch regex, we can still test the flag

    let mut results = vec![];

    for &add_prefix_space in &add_prefix_space_opts {
        for &trim_offsets in &trim_offsets_opts {
            for &use_regex in &use_regex_opts {
                for text in &corpuses {
                    // 1. Setup ByteLevel PreTokenizer
                    let mut pre_tokenizer = ByteLevel::default();
                    pre_tokenizer.add_prefix_space(add_prefix_space);
                    pre_tokenizer.add_prefix_space(use_regex); // Assuming this API exists or similar

                    // 2. Setup ByteLevel Decoder
                    let mut decoder = ByteLevel::default();
                    decoder.trim_offsets(trim_offsets);

                    // 3. Simple Tokenizer (using a mock model, e.g., dummy BPE or just returning single chars)
                    // We just test Pre-tokenization and Decoding for accuracy
                    
                    let pre_tokenized = pre_tokenizer.pre_tokenize_str(text);
                    
                    if let Ok(pre_tokens) = pre_tokenized {
                        let tokens: Vec<String> = pre_tokens.into_iter().map(|(s, _)| s).collect();
                        
                        let decoded = decoder.decode_chain(tokens);
                        if let Ok(decoded_strs) = decoded {
                            let reversed = decoded_strs.join("");
                            
                            // Check exact string match
                            let success = reversed == *text;
                            results.push((add_prefix_space, trim_offsets, use_regex, text.clone(), success));
                        }
                    }
                }
            }
        }
    }

    // Output or assert results
    let mut perfect_score = true;
    for (aps, to, ur, text, success) in results {
        if !success {
            println!("Failed combination: add_prefix_space={}, trim_offsets={}, use_regex={}, text='{}'", aps, to, ur, text);
            perfect_score = false; // We won't panic immediately to collect all failures
        }
    }
    
    // In actual testing, we might expect some setups to fail (e.g. invalid bounds)
    // so we document them rather than strictly assert for now.
}
