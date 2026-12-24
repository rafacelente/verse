#[derive(Default)]
pub struct SseParser {
    buffer: Vec<u8>,
}

impl SseParser {
    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buffer.extend_from_slice(chunk);
        let mut payloads = Vec::new();
        while let Some(end) = self.buffer.windows(2).position(|pair| pair == b"\n\n") {
            let frame: Vec<u8> = self.buffer.drain(..end + 2).collect();
            let frame = String::from_utf8_lossy(&frame);
            let data: Vec<&str> = frame
                .lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(|data| data.trim_start())
                .collect();
            if !data.is_empty() {
                payloads.push(data.join("\n"));
            }
        }
        payloads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_nothing_until_the_frame_is_completed() {
        let mut parser = SseParser::default();
        assert!(parser.push(b"event: a\ndata: {\"x\"").is_empty());
    }

    #[test]
    fn keeps_a_multibyte_character_split_across_chunks() {
        let bytes = "data: caf\u{e9}\n\n".as_bytes();
        let (first, second) = bytes.split_at(10);
        let mut parser = SseParser::default();
        assert!(parser.push(first).is_empty());
        assert_eq!(parser.push(second), vec!["caf\u{e9}"]);
    }
}
