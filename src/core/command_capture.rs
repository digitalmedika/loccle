//! Bounded command output, measured in UTF-16 code units as in Cline.
use std::collections::VecDeque;

const LIMIT: usize = 48_000;
const HALF: usize = LIMIT / 2;

#[derive(Default)]
struct Stream {
    head: Vec<u16>,
    tail: VecDeque<u16>,
    total: u64,
    pending: Vec<u8>,
}

impl Stream {
    fn text(&mut self, s: &str) {
        for unit in s.encode_utf16() {
            self.total += 1;
            if self.head.len() < HALF {
                self.head.push(unit);
            } else {
                if self.tail.len() == HALF {
                    self.tail.pop_front();
                }
                self.tail.push_back(unit);
            }
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        // Bound temporary storage even if a caller supplies an enormous chunk.
        for chunk in bytes.chunks(4096) {
            let mut buf = std::mem::take(&mut self.pending);
            buf.extend_from_slice(chunk);
            let mut rest = buf.as_slice();
            while !rest.is_empty() {
                match std::str::from_utf8(rest) {
                    Ok(text) => {
                        self.text(text);
                        rest = &[];
                    }
                    Err(e) => {
                        let (valid, invalid) = rest.split_at(e.valid_up_to());
                        self.text(std::str::from_utf8(valid).unwrap());
                        if let Some(n) = e.error_len() {
                            self.text("�");
                            rest = &invalid[n..];
                        } else {
                            rest = invalid;
                            break;
                        }
                    }
                }
            }
            let keep = rest.len();
            let start = buf.len() - keep;
            buf.copy_within(start.., 0);
            buf.truncate(keep);
            self.pending = buf;
        }
    }

    fn finish(mut self) -> (Vec<u16>, u64) {
        if !self.pending.is_empty() {
            self.text("�");
        }
        self.head.extend(self.tail);
        (self.head, self.total)
    }
}

#[derive(Default)]
pub(super) struct CommandCapture {
    stdout: Stream,
    stderr: Stream,
}

impl CommandCapture {
    pub(super) fn push_stdout(&mut self, bytes: &[u8]) {
        self.stdout.push(bytes);
    }
    pub(super) fn push_stderr(&mut self, bytes: &[u8]) {
        self.stderr.push(bytes);
    }
    pub(super) fn finish(self) -> String {
        let (mut units, out) = self.stdout.finish();
        let (err_units, err) = self.stderr.finish();
        if err != 0 {
            units.extend("\n[stderr]\n".encode_utf16());
            units.extend(err_units);
        }
        let total = out + err;
        if units.len() <= LIMIT && total <= LIMIT as u64 {
            return String::from_utf16_lossy(&units);
        }
        format!(
            "{}\n[... output truncated: {total} chars total. Refine the command (grep, head, tail) to view the elided middle ...]\n{}",
            String::from_utf16_lossy(&units[..HALF]),
            String::from_utf16_lossy(&units[units.len() - HALF..])
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_utf8_and_incomplete_eof() {
        let mut c = CommandCapture::default();
        for b in "A🌻".bytes() {
            c.push_stdout(&[b]);
        }
        c.push_stderr(&[0xff, 0xe2, 0x82]);
        assert_eq!(c.finish(), "A🌻\n[stderr]\n��");
    }

    #[test]
    fn exact_limit_and_utf16_count() {
        let text = "😀".repeat(HALF);
        let mut c = CommandCapture::default();
        c.push_stdout(text.as_bytes());
        assert_eq!(c.finish(), text);
        let mut c = CommandCapture::default();
        c.push_stdout(text.as_bytes());
        c.push_stderr(b"END");
        let result = c.finish();
        assert!(result.starts_with(&"😀".repeat(HALF / 2)));
        assert!(result.contains("48003 chars total"));
        assert!(result.ends_with("\n[stderr]\nEND"));
    }

    #[test]
    fn oversized_streams_keep_outer_edges() {
        let mut c = CommandCapture::default();
        c.push_stdout(&vec![b'a'; LIMIT * 4]);
        c.push_stderr(&vec![b'z'; LIMIT * 3]);
        assert_eq!(c.stderr.head.len() + c.stderr.tail.len(), LIMIT);
        let s = c.finish();
        assert!(s.starts_with(&"a".repeat(HALF)) && s.ends_with(&"z".repeat(HALF)));
        assert!(s.contains("336000 chars total"));
    }
}
