//! Stateful services that are independent of the model provider.

use crate::{Agent, AgentMessage};
use serde::{Deserialize, Serialize};
use std::{fs, io, path::Path};

#[derive(Serialize, Deserialize)]
struct Transcript {
    version: u32,
    messages: Vec<AgentMessage>,
}

/// Save only the conversation, not credentials, tools, or runtime configuration.
/// The parent directory must exist. Replace the previous file only after writing succeeds.
pub fn save_transcript(path: &Path, messages: &[AgentMessage]) -> io::Result<()> {
    let tmp = path.with_file_name(crate::types::create_uid(".transcript"));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let file = opts.open(&tmp)?;
    let result = (|| {
        let mut writer = io::BufWriter::new(file);
        serde_json::to_writer(
            &mut writer,
            &serde_json::json!({"version":1,"messages":messages}),
        )?;
        io::Write::flush(&mut writer)?;
        drop(writer);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

/// Read a local transcript. Malformed or unsupported files are not treated as empty sessions.
pub fn load_transcript(path: &Path) -> io::Result<Vec<AgentMessage>> {
    let transcript: Transcript =
        serde_json::from_reader(io::BufReader::new(fs::File::open(path)?))?;
    if transcript.version != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported transcript version",
        ));
    }
    Ok(transcript.messages)
}

/// Replace the agent's conversation only after loading succeeds.
pub fn restore_transcript(agent: &mut Agent, path: &Path) -> io::Result<()> {
    agent.restore(load_transcript(path)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transcript_round_trip_and_version_check() {
        let path = std::env::temp_dir().join(crate::types::create_uid("session-test"));
        let message = AgentMessage::user("halo");
        save_transcript(&path, &[]).unwrap();
        save_transcript(&path, std::slice::from_ref(&message)).unwrap();
        let loaded = load_transcript(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, message.id);
        assert_eq!(loaded[0].text(), "halo");
        fs::write(&path, r#"{"version":2,"messages":[]}"#).unwrap();
        assert_eq!(
            load_transcript(&path).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        fs::remove_file(path).unwrap();
    }
}
